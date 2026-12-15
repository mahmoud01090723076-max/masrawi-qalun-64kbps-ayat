import os
"""Per-ayah cutting pipeline for a page-based Quran recitation master.

page mp3 -> ASR word timings -> DP alignment to the mushaf text -> ayah unit
boundaries at pause centres -> wav slice -> loudnorm -19 LUFS -> 64 kbps mp3
-> verify by re-transcribing the cut file.

Cut rule (agreed across all lines):
  b0 = start of the next ayah's first word - 25 ms
  window = [b0 - 0.15 s, b0 + 0.45 s]
  quiet  = energy below (page median - 9 dB)
  cut    = centre of the quiet run NEAREST to b0 (runs must be >= 80 ms)
  no such run -> continuous madd: cut at b0 and flag it

Hop: the envelope hop is 220 samples = 220/22050 = 0.0099773 s. NEVER use 0.01:
the 0.227 % error walks the cut ~0.9 s late by second 400.
"""
import json, os, re, subprocess, sys, wave, difflib, bisect
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qdata import Quran, norm_ar, is_basmalah

SR = 22050
HOP = 220  # samples = 9.977 ms
HOP_S = HOP / SR
MODEL_DIR = "/tmp/models"
_ASR = None


def asr_model():
    global _ASR
    if _ASR is None:
        from faster_whisper import WhisperModel
        _ASR = WhisperModel(os.environ.get("ASR_MODEL","small"), device="cpu", compute_type="int8",
                            cpu_threads=1, download_root=MODEL_DIR)
    return _ASR


def asr_words(path, cache=None):
    if cache and os.path.exists(cache):
        return json.load(open(cache))
    m = asr_model()
    segs, info = m.transcribe(path, language="ar", word_timestamps=True,
                              beam_size=5, vad_filter=False,
                              condition_on_previous_text=False)
    out = []
    for s in segs:
        for w in (s.words or []):
            t = w.word.strip()
            n = norm_ar(t)
            if not n:
                continue
            out.append({"start": round(w.start, 3), "end": round(w.end, 3),
                        "text": t, "norm": n})
    res = {"path": path, "duration": info.duration, "words": out}
    if cache:
        json.dump(res, open(cache, "w"), ensure_ascii=False)
    return res


def decode(path, sr=SR):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "2",
                          "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).copy()


def envelope(x, sr=SR):
    """10 ms RMS envelope. Returns (env_db, hop_seconds) with the TRUE hop."""
    mono = x.mean(axis=1)
    n = len(mono) // HOP
    rms = np.sqrt((mono[:n * HOP].reshape(n, HOP) ** 2).mean(axis=1)) / 32768.0
    return 20 * np.log10(np.maximum(rms, 1e-9)), HOP / sr


def gap_cut(env, hop, t_a, t_b, page_median, pre=0.15, post=0.45, min_run=0.08):
    """Cut between two ayahs. Returns (time, continuous_madd_flag).

    t_a = end of the previous ayah's last word, t_b = start of the next ayah's
    first word. whisper word starts can be 0.1-0.3 s late, so the anchor is the
    middle of the ASR gap (identical to t_b - 25 ms when the timestamps are
    contiguous) and the window reaches back over the whole gap:
        lo = t_a - 0.15 s,  hi = t_b + 0.45 s
    quiet = below (page median - 9 dB); the cut is the centre of the quiet run
    NEAREST the anchor (runs >= 80 ms). No run -> continuous madd: t_b - 25 ms.
    """
    if t_b - t_a > 0.10:
        anchor = (t_a + t_b) / 2.0
        lo, hi = t_a - pre, t_b + post
    else:
        anchor = t_b - 0.025
        lo, hi = anchor - pre, anchor + post
    thr = page_median - 9.0
    i0 = max(0, int(lo / hop))
    i1 = min(len(env), int(hi / hop))
    seg = env[i0:i1]
    if len(seg) < 2:
        return t_b - 0.025, True
    quiet = seg < thr
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    runs = [r for r in runs if (r[1] - r[0]) * hop >= min_run]
    if not runs:
        return t_b - 0.025, True
    best = min(runs, key=lambda r: abs((i0 + (r[0] + r[1]) / 2.0) * hop - anchor))
    return (i0 + (best[0] + best[1]) / 2.0) * hop, False


def sim(a, b):
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def align(exp, got, gap=-0.9, thresh=0.55):
    """Global alignment. Returns list of (exp_idx, asr_idx) for matched pairs."""
    n, m = len(exp), len(got)
    NEG = -1e9
    dp = np.full((n + 1, m + 1), NEG, dtype=np.float32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + gap
        ptr[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + gap
        ptr[0, j] = 2
    for i in range(1, n + 1):
        a = exp[i - 1]
        for j in range(1, m + 1):
            r = sim(a, got[j - 1])
            s = 1.2 * r if r >= thresh else -0.6
            best = dp[i - 1, j - 1] + s
            p = 0
            if dp[i - 1, j] + gap > best:
                best = dp[i - 1, j] + gap
                p = 1
            if dp[i, j - 1] + gap > best:
                best = dp[i, j - 1] + gap
                p = 2
            dp[i, j] = best
            ptr[i, j] = p
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        p = ptr[i, j]
        if i > 0 and j > 0 and p == 0:
            if sim(exp[i - 1], got[j - 1]) >= thresh:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (p == 1 or j == 0):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def build_units(q, ayah_indices, asr, pairs):
    """Group ASR words into units: one per ayah, plus a basmalah unit for every
    surah except 001 and 009 (surah 1's basmalah is unnumbered in the Qalun text,
    so its words stay inside 001001 together with the istiaadha)."""
    got = [w["norm"] for w in asr["words"]]
    n_asr = len(got)
    exp_words, exp_owner = [], []
    for ai in ayah_indices:
        for w in q.ayah_words(ai):
            exp_words.append(norm_ar(w))
            exp_owner.append(ai)
    e2a = {e: a for e, a in pairs}
    # 1) assign every ASR word to an ayah
    ayah_of_asr = [None] * n_asr
    for e, a in pairs:
        if 0 <= e < len(exp_owner):
            ayah_of_asr[a] = exp_owner[e]
    last = None
    for k in range(n_asr):
        if ayah_of_asr[k] is not None:
            last = ayah_of_asr[k]
        elif last is not None:
            ayah_of_asr[k] = last
    first = next((v for v in ayah_of_asr if v is not None), None)
    for k in range(n_asr):
        if ayah_of_asr[k] is None:
            ayah_of_asr[k] = first
        else:
            break
    # 2) basmalah runs that are not in the text (all surahs except 001/009)
    matched_at = {}
    for e, a in pairs:
        if 0 <= e < len(exp_owner):
            matched_at[a] = exp_owner[e]
    basm_at = []
    i = 0
    while i < n_asr:
        if is_basmalah(got, i):
            matched = any(e2a.get(e) in range(i, i + 4) for e in range(len(exp_words)))
            if not matched:
                # the surah of the basmalah is the surah of the next MATCHED word
                nxt = None
                for k in range(i + 4, n_asr):
                    if k in matched_at:
                        nxt = matched_at[k]
                        break
                if nxt is None or int(q.ayah_key(nxt)[:3]) != 1:
                    basm_at.append((i, nxt))
            i += 4
        else:
            i += 1
    run_idx = {b: set(range(b, b + 4)) for b, _ in basm_at}
    # words actually matched to each ayah: unmatched words between two ayahs are
    # left to the pause search, otherwise a stray ASR word would stretch the unit
    # into the next ayah and the cut would land inside its first word
    matched_of = {}
    for e, a in pairs:
        if 0 <= e < len(exp_owner):
            matched_of.setdefault(exp_owner[e], []).append(a)
    units = []
    for b, nxt in basm_at:
        units.append({"kind": "basmalah", "ayah": nxt, "i0": b, "i1": b + 3,
                      "key": "%03d000" % int(q.ayah_key(nxt)[:3]) if nxt is not None else None})
    for ai in ayah_indices:
        m = sorted(k for k in matched_of.get(ai, []) if not any(k in s for s in run_idx.values()))
        if m:
            units.append({"kind": "ayah", "ayah": ai, "i0": m[0], "i1": m[-1],
                          "key": q.ayah_key(ai)})
            continue
        idx = [k for k in range(n_asr) if ayah_of_asr[k] == ai
               and not any(k in s for s in run_idx.values())]
        if idx:
            units.append({"kind": "ayah", "ayah": ai, "i0": idx[0], "i1": idx[-1],
                          "key": q.ayah_key(ai)})
    units.sort(key=lambda u: u["i0"])
    return units
