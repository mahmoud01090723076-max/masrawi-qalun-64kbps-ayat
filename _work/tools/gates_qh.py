"""Gates for the Qalun-on-Hafs-boundaries build (surahs 1-30).

Usage: python3 gates_qh.py --surahs 2,3,4 [--sim] [--verbose]
Reads /downloads/qh/out/manifest.jsonl, /tmp/diag_qh.json, /downloads/qh/pipe/hafs.json
Span tolerance: +-(0.026 * n_files + 0.02) s  (mp3 frame padding per file)
"""
import json, os, sys, subprocess, argparse
import numpy as np

sys.path.insert(0, "/downloads/qh/pipe")
from qdata import Quran

OUT = "/downloads/qh/out"
DIAG = "/tmp/diag_qh.json"
SR = 22050

ap = argparse.ArgumentParser()
ap.add_argument("--surahs", required=True)
ap.add_argument("--sim", action="store_true")
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
surahs = [int(x) for x in a.surahs.split(",")]

q = Quran()
d = json.load(open(DIAG))
pg = {r["page"]: r for r in d["pages"]}

offs = {}
acc = 0.0
for p in sorted(pg):
    offs[p] = acc
    acc += pg[p]["dur"]

units = {}
for p, r in pg.items():
    for u in r["units"]:
        k = u.get("key")
        if k:
            units[k] = (offs[p] + u["t0"], offs[p] + u["t1"], p)

rows = {}
for line in open(os.path.join(OUT, "manifest.jsonl")):
    r = json.loads(line)
    rows[r["key"]] = r


def first_key(s):
    k = "%03d000" % s
    return k if k in units else "%03d001" % s


def last_key(s):
    ay = q.ayahs_of_surah(s)
    return q.ayah_key(ay[-1])


def decode(path, start=None, dur=None):
    cmd = ["ffmpeg", "-v", "quiet"]
    if start is not None:
        cmd += ["-ss", "%.3f" % start]
    if dur is not None:
        cmd += ["-t", "%.3f" % dur]
    cmd += ["-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def sim(path_a, path_b, win=2.0):
    xa = decode(path_a, start=None, dur=None)
    xb = decode(path_b, start=None, dur=None)
    # tail of a, head of b
    n = int(win * SR)
    ta = xa[-n:]
    hb = xb[:n]
    m = min(len(ta), len(hb))
    if m < SR // 4:
        return None
    ta, hb = ta[-m:], hb[:m]
    ta = ta - ta.mean()
    hb = hb - hb.mean()
    den = np.linalg.norm(ta) * np.linalg.norm(hb)
    return float(np.dot(ta, hb) / den) if den else None


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


fails = []
for s in surahs:
    ay = q.ayahs_of_surah(s)
    keys = [q.ayah_key(x) for x in ay]
    if s not in (1, 9):
        keys = ["%03d000" % s] + keys
    have = [k for k in keys if k in rows]
    missing = [k for k in keys if k not in rows]
    n = len(have)
    tag = "%03d" % s
    line = {"surah": s, "want": len(keys), "have": n, "missing": missing[:6]}

    if missing:
        print("surah %s: MISSING %d files %s" % (tag, len(missing), missing[:6]))
        fails.append((tag, "count"))
        continue

    # span in master
    s_start = units[first_key(s)][0]
    nxt = s + 1
    if nxt <= 114 and first_key(nxt) in units:
        s_end = units[first_key(nxt)][0]
        end_src = "start of %03d" % nxt
    else:
        s_end = units[last_key(s)][1]
        end_src = "end of last unit (next surah not downloaded)"
    span = s_end - s_start
    tot_mp3 = sum(rows[k]["dur_mp3"] for k in keys)
    tot_pcm = sum(rows[k]["dur_pcm"] for k in keys)
    tol = 0.026 * n + 0.02
    diff = tot_mp3 - span
    span_ok = abs(diff) <= tol

    # contiguity in the master timeline
    holes = []
    for k1, k2 in zip(keys, keys[1:]):
        e1 = units[k1][1]
        s2 = units[k2][0]
        if abs(e1 - s2) > 0.005:
            holes.append((k1, k2, round(s2 - e1, 3)))

    # loudness / size
    bad_lv = [k for k in keys if abs(rows[k]["lufs"] + 19) > 0.1]
    bad_tp = [k for k in keys if rows[k]["tp"] > -1.1]
    bad_cl = [k for k in keys if rows[k]["clip"] > 0]
    bad_sz = [k for k in keys if rows[k]["size"] == 0]
    lv = [rows[k]["lufs"] for k in keys]
    tp = [rows[k]["tp"] for k in keys]

    # boundary similarity vs next surah
    sm = None
    if a.sim and nxt <= 114 and first_key(nxt) in rows:
        sm = sim(os.path.join(OUT, keys[-1] + ".mp3"),
                 os.path.join(OUT, first_key(nxt) + ".mp3"))

    ok = span_ok and not holes and not (bad_lv or bad_tp or bad_cl or bad_sz)
    if sm is not None and sm >= 0.90:
        ok = False
    if not ok:
        fails.append((tag, "gate"))
    print("surah %s: files %d/%d | sum %.3f vs span %.3f (%s) diff %+.3f tol %.3f %s | "
          "LUFS %.2f..%.2f TPmax %.2f clip %d zero %d | holes %d%s%s"
          % (tag, n, len(keys), tot_mp3, span, end_src, diff, tol,
             "OK" if span_ok else "FAIL",
             min(lv), max(lv), max(tp), sum(rows[k]["clip"] for k in keys),
             len(bad_sz), len(holes),
             "" if sm is None else " | sim_next %.3f" % sm,
             "" if ok else "  <<< FAIL"))
    if a.verbose and holes:
        for h in holes[:6]:
            print("    hole", h)
    if a.verbose and (bad_lv or bad_tp):
        print("    lv", bad_lv[:4], "tp", bad_tp[:4])

print("---")
print("gated %d surahs, %d failing" % (len(surahs), len(fails)))
if fails:
    print("failing:", fails)
