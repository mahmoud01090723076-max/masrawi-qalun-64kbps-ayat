"""Build per-ayah mp3 files for a Qalun surah from the page-based master.

  python3 build.py --pages 1 --surahs 1 --out ./out            # Fatiha
  python3 build.py --pages 2-49 --surahs 2 --out ./out         # Baqarah

Two stages, both resumable and both safe on a 2 GB box (pages are decoded
lazily, only one at a time):
  plan   : ASR per page (cached), per-page DP alignment to the Qalun text,
           units and cuts -> <work>/plan.json
  encode : slice -> 2-pass loudnorm -> 64 kbps mp3 -> measure on the mp3 ->
           nudge to -19.0 LUFS -> <out>/manifest.json

The first file of the run starts at the first cut and the last ends at the end
of the last page, so a surah's files tile the master with no gap and no overlap.
"""
import argparse, csv, json, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qdata import Quran, norm_ar
from pipe import asr_words, align, build_units, gap_cut, decode, envelope, SR, HOP

TARGET_I = -19.0
TARGET_TP = -1.5
BITRATE = "64k"


def _json_block(txt):
    i = txt.rindex("{")
    depth = 0
    for k in range(i, len(txt)):
        if txt[k] == "{":
            depth += 1
        elif txt[k] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(txt[i:k + 1])
    raise ValueError("no json")


def write_wav(path, x, sr=SR):
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.astype(np.int16).tobytes())


def measure(mp3):
    p = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", mp3, "-af",
                        "loudnorm=I=-19:TP=-1.5:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = _json_block(p.stderr)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", mp3], capture_output=True, text=True).stdout.strip())
    return {"lufs": float(m["input_i"]), "tp": float(m["input_tp"]), "lra": float(m["input_lra"]),
            "duration": round(dur, 3), "thresh": float(m["input_thresh"])}


def clipped_samples(mp3):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp3, "-f", "s16le", "-ac", "2",
                          "-ar", str(SR), "-"], capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16)
    return int((np.abs(x.astype(np.int32)) >= 32767).sum())


def normalize_wav(wav_in, wav_out):
    p1 = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", wav_in, "-af",
                         "loudnorm=I=%g:TP=%g:LRA=11:print_format=json" % (TARGET_I, TARGET_TP),
                         "-f", "null", "-"], capture_output=True, text=True)
    m = _json_block(p1.stderr)
    flt = ("loudnorm=I=%g:TP=%g:LRA=11:measured_I=%s:measured_TP=%s:measured_LRA=%s:"
           "measured_thresh=%s:offset=%s:linear=true" % (
               TARGET_I, TARGET_TP, m["input_i"], m["input_tp"], m["input_lra"],
               m["input_thresh"], m["target_offset"]))
    p2 = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-y", "-i", wav_in, "-af", flt,
                         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", wav_out],
                        capture_output=True, text=True)
    if p2.returncode:
        raise RuntimeError(p2.stderr[-800:])
    try:
        return _json_block(p2.stderr).get("normalization_type")
    except Exception:
        return None


def scale_wav(wav_in, wav_out, gain_db):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav_in, "-af",
                        "volume=%.3fdB" % gain_db, "-c:a", "pcm_s16le", wav_out],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])


def encode_mp3(wav_in, mp3_out, bitrate=BITRATE):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav_in, "-ar", str(SR), "-ac", "2",
                        "-c:a", "libmp3lame", "-b:a", bitrate, mp3_out],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])


def encode_target(wav_norm, mp3_out, bitrate=BITRATE, tol=0.08, iters=4):
    """Encode, measure the mp3, nudge the level until it measures TARGET_I."""
    cur = wav_norm
    m = None
    for it in range(iters):
        encode_mp3(cur, mp3_out, bitrate)
        m = measure(mp3_out)
        d = TARGET_I - m["lufs"]
        if abs(d) <= tol or it == iters - 1:
            break
        tmp = wav_norm.replace(".wav", "_g%d.wav" % it)
        scale_wav(cur, tmp, d)
        cur = tmp
    for f in os.listdir(os.path.dirname(wav_norm) or "."):
        if "_g" in f and f.endswith(".wav") and f.startswith(os.path.basename(wav_norm)[:8]):
            os.remove(os.path.join(os.path.dirname(wav_norm) or ".", f))
    return m


def rng(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="pages the surah touches, e.g. 4 or 2-49")
    ap.add_argument("--surahs", required=True, help="surah numbers, e.g. 3 or 40,41")
    ap.add_argument("--page-dir", default="/downloads/dawri/pages")
    ap.add_argument("--prefix", default="Page")
    ap.add_argument("--work", default="/downloads/dawri/work/build")
    ap.add_argument("--out", default="/downloads/dawri/out")
    ap.add_argument("--stage", default="all", choices=["plan", "encode", "all"])
    ap.add_argument("--budget", type=float, default=0, help="stop after N seconds (0 = no limit)")
    ap.add_argument("--skip-head", default="", help="drop the first N s of a page from the timeline, e.g. 2:21.58")
    args = ap.parse_args()
    pages, surahs = rng(args.pages), rng(args.surahs)
    skip = {}
    for tok in [t for t in args.skip_head.split(",") if t.strip()]:
        pg_s, sec = tok.split(":")
        skip[int(pg_s)] = float(sec)
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    q = Quran()
    planp = os.path.join(args.work, "plan.json")

    if args.stage in ("plan", "all") and not (args.stage == "all" and os.path.exists(planp)):
        nstart, total, envs, asrs, ns_kept = {}, 0, {}, {}, {}
        for p in pages:
            mp3 = "%s/%s_%03d.mp3" % (args.page_dir, args.prefix, p)
            ep = os.path.join(args.work, "env_%03d.npy" % p)
            if os.path.exists(ep):
                e = np.load(ep)
                ns = int(np.load(os.path.join(args.work, "ns_%03d.npy" % p))[0])
            else:
                x = decode(mp3)
                e = envelope(x)[0]
                ns = len(x)
                del x
                np.save(ep, e)
                np.save(os.path.join(args.work, "ns_%03d.npy" % p), np.array([ns]))
            m = int(skip.get(p, 0.0) * SR) // HOP
            if m:
                e = e[m:]
                ns = ns - m * HOP
                print("page %d: skipped first %.3fs" % (p, m * HOP / SR), flush=True)
            envs[p] = e
            nstart[p] = total
            total += ns
            ns_kept[p] = ns
            print("page %d %.2fs" % (p, ns / SR), flush=True)
        for p in pages:
            mp3 = "%s/%s_%03d.mp3" % (args.page_dir, args.prefix, p)
            asrs[p] = asr_words(mp3, cache=os.path.join(args.work, "asr_%03d.json" % p))
            m = int(skip.get(p, 0.0) * SR) // HOP
            if m:
                off = m * HOP / SR
                asrs[p]["words"] = [dict(w, start=w["start"] - off, end=w["end"] - off)
                                    for w in asrs[p]["words"] if w["start"] >= off]
            print("asr page %d: %d words" % (p, len(asrs[p]["words"])), flush=True)
            if args.budget and time.time() - t0 > args.budget:
                print("budget reached during ASR; re-run to continue")
                return
        pg = {int(r["page"]): r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages.csv")))}
        ayahs = []
        for p in pages:
            for ai in q.ayahs_on_page(p):
                if ai not in ayahs:
                    ayahs.append(ai)
        W0 = q.A[ayahs[0]]
        owner_of_word = {}
        for ai in ayahs:
            for k in range(q.A[ai], q.ayah_end(ai)):
                owner_of_word[k - W0] = ai
        pairs, matched, aoff, acc = [], {}, {}, 0
        for p in pages:
            aoff[p] = acc
            acc += len(asrs[p]["words"])
        from qdata import is_basmalah
        for p in pages:
            ws, we = int(pg[p]["word_start"]), int(pg[p]["word_end"])
            exp = [norm_ar(w) for w in q.W[ws:we]]
            got_all = [w["norm"] for w in asrs[p]["words"]]
            # the basmalah between surahs is in the audio but not in the text:
            # drop those ASR words before aligning, or the DP forces a bogus match
            skip, i = set(), 0
            while i < len(got_all):
                if is_basmalah(got_all, i):
                    skip |= {i, i + 1, i + 2, i + 3}
                    i += 4
                else:
                    i += 1
            keep = [k for k in range(len(got_all)) if k not in skip]
            got = [got_all[k] for k in keep]
            for e, a_i in align(exp, got):
                ge = ws - W0 + e
                if ge < 0:          # unnumbered basmalah of surah 1 (words before the first ayah)
                    continue
                pairs.append((ge, aoff[p] + keep[a_i]))
                ai = owner_of_word.get(ge)
                if ai is not None:
                    matched[ai] = matched.get(ai, 0) + 1
        gwords = []
        for p in pages:
            off = nstart[p] / SR
            for w in asrs[p]["words"]:
                gwords.append({"start": w["start"] + off, "end": w["end"] + off,
                               "text": w["text"], "norm": w["norm"]})
        units = build_units(q, ayahs, {"path": "pages", "duration": total / SR, "words": gwords}, pairs)
        env = np.full(total // HOP + 2, -100.0, dtype=np.float32)
        med = {}
        for p in pages:
            e = envs[p]
            env[(nstart[p] + np.arange(len(e)) * HOP) // HOP] = e
            med[p] = float(np.median(e))
        hop = HOP / SR

        def page_of(t):
            s = int(t * SR)
            for p in pages:
                if nstart[p] <= s < nstart[p] + ns_kept[p]:
                    return p
            return pages[-1]
        cuts, cont = [0.0], []
        for k in range(1, len(units)):
            b0 = gwords[units[k]["i0"]]["start"]
            ta = gwords[units[k - 1]["i1"]]["end"]
            c, is_c = gap_cut(env, hop, ta, b0, med[page_of(b0)])
            cuts.append(c)
            if is_c:
                cont.append({"after": units[k - 1].get("key"), "before": units[k].get("key"), "t": round(c, 3)})
        cuts.append(total / SR)
        for k in range(1, len(cuts)):
            if cuts[k] <= cuts[k - 1]:
                cuts[k] = cuts[k - 1] + 0.05
        plan = {"pages": pages, "surahs": surahs, "total_dur": round(total / SR, 3),
                "page_offsets": {str(p): round(nstart[p] / SR, 4) for p in pages},
                "continuous_cuts": cont, "units": []}
        for k, u in enumerate(units):
            rec = {"i": k, "kind": u["kind"], "key": u.get("key"),
                   "start": round(cuts[k], 4), "end": round(cuts[k + 1], 4)}
            if u["kind"] == "ayah":
                rec["ayah"] = q.ayah_key(u["ayah"])
                rec["expected"] = q.ayah_text(u["ayah"])
                rec["cov"] = [matched.get(u["ayah"], 0), len(q.ayah_words(u["ayah"]))]
            plan["units"].append(rec)
        json.dump(plan, open(planp, "w"), ensure_ascii=False, indent=1)
        print("plan: %d units, %.2fs, %d continuous-madd cuts" % (len(units), total / SR, len(cont)))
        for rec in plan["units"]:
            print("%-8s %-8s %9.3f-%9.3f cov=%s" % (rec["key"] or "-", rec["kind"], rec["start"],
                  rec["end"], rec.get("cov")))
        if args.stage == "plan":
            return

    plan = json.load(open(planp))
    pages = plan["pages"]
    keys = set()
    for s in surahs:
        for ai in q.ayahs_of_surah(s):
            keys.add(q.ayah_key(ai))
        if s not in (1, 9):
            keys.add("%03d000" % s)
    poff = {int(p): int(round(v * SR)) for p, v in plan["page_offsets"].items()}
    pskip = {int(p): (int(skip.get(p, 0.0) * SR) // HOP) * HOP for p in pages}
    nsz = {int(p): int(np.load(os.path.join(args.work, "ns_%03d.npy" % p))[0]) - pskip[int(p)]
           for p in pages}
    manp = os.path.join(args.out, "manifest.json")
    man = json.load(open(manp)) if os.path.exists(manp) else {"pages": pages, "surahs": surahs, "files": []}
    done = {f["key"] for f in man["files"] if os.path.exists(os.path.join(args.out, f["key"] + ".mp3"))}
    cache = {}

    def page_audio(p):
        if p not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[p] = decode("%s/%s_%03d.mp3" % (args.page_dir, args.prefix, p))
        return cache[p][pskip[p]:]

    def slice_audio(s0, s1):
        out = []
        for p in pages:
            ps = poff[p]
            a, b = max(s0, ps), min(s1, ps + nsz[p])
            if b > a:
                out.append(page_audio(p)[a - ps:b - ps])
        return np.concatenate(out, axis=0) if out else np.zeros((0, 2), np.int16)

    for rec in plan["units"]:
        key = rec["key"]
        if key not in keys or key in done:
            continue
        s0 = int(round(rec["start"] * SR)); s1 = int(round(rec["end"] * SR))
        seg = slice_audio(s0, s1)
        if len(seg) < SR // 5:
            raise RuntimeError("short segment %s" % key)
        wav = os.path.join(args.out, key + ".wav"); wav_n = os.path.join(args.out, key + "_n.wav")
        write_wav(wav, seg)
        del seg
        ntype = normalize_wav(wav, wav_n)
        mp3 = os.path.join(args.out, key + ".mp3")
        m = encode_target(wav_n, mp3)
        rec2 = {"key": key, "kind": rec["kind"], "start": rec["start"], "end": rec["end"],
                "dur": round(rec["end"] - rec["start"], 3), "lufs": m["lufs"], "tp": m["tp"],
                "lra": m["lra"], "mp3_dur": m["duration"], "clip": clipped_samples(mp3),
                "size": os.path.getsize(mp3), "norm_type": ntype, "cov": rec.get("cov"),
                "expected": rec.get("expected")}
        os.remove(wav); os.remove(wav_n)
        man["files"].append(rec2)
        json.dump(man, open(manp, "w"), ensure_ascii=False, indent=1)
        print("%-8s %8.2f-%-8.2f %6.2fs I=%6.2f TP=%5.1f clip=%d %s" % (
            key, rec["start"], rec["end"], rec2["dur"], m["lufs"], m["tp"], rec2["clip"], ntype or ""), flush=True)
        if args.budget and time.time() - t0 > args.budget:
            print("budget reached; re-run to continue")
            return
    print("wrote %d files to %s" % (len(man["files"]), args.out))


if __name__ == "__main__":
    main()
