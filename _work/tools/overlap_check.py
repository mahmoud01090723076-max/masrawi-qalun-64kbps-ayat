"""Objective neighbour-overlap check for verify3 leak flags.

verify3 flags leak_prev / leak_next from the transcript. This measures the audio
itself: does the file's head actually repeat the previous file's tail (leak_prev),
or its tail repeat the next file's head (leak_next)?

Correlation is computed on the overlapping window with a small lag search; a real
duplication gives a high peak, an ASR artefact does not.

Usage: python3 overlap_check.py --dir /downloads/qh/out --keys 003130,003131
       python3 overlap_check.py --dir /downloads/qh/out --surahs 3
"""
import json, os, sys, argparse, subprocess
import numpy as np

sys.path.insert(0, "/downloads/qh/pipe")
from qdata import Quran

SR = 22050
q = Quran()
VER = "/downloads/qh/work/verify.jsonl"


def dec(path):
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-f", "s16le",
                          "-ac", "1", "-ar", str(SR), "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def best_corr(a, b, maxlag=2000):
    n = min(len(a), len(b))
    if n < 2000:
        return 0.0
    a = a[:n] - a[:n].mean()
    b = b[:n] - b[:n].mean()
    best = -1.0
    for lag in range(-maxlag, maxlag + 1, 50):
        if lag >= 0:
            x, y = a[lag:], b[:len(a) - lag]
        else:
            x, y = a[:len(a) + lag], b[-lag:]
        m = min(len(x), len(y))
        if m < 1500:
            continue
        x, y = x[:m], y[:m]
        d = np.linalg.norm(x) * np.linalg.norm(y)
        if d:
            best = max(best, float(np.dot(x, y) / d))
    return best


ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/downloads/qh/out")
ap.add_argument("--keys", default=None)
ap.add_argument("--surahs", default=None)
ap.add_argument("--win", type=float, default=1.5)
a = ap.parse_args()

keys = []
if a.keys:
    keys = a.keys.split(",")
elif a.surahs:
    for s in [int(x) for x in a.surahs.split(",")]:
        keys += [q.ayah_key(x) for x in q.ayahs_of_surah(s)]
        if s not in (1, 9):
            keys = ["%03d000" % s] + keys
else:
    for line in open(VER):
        r = json.loads(line)
        if not r.get("ok"):
            keys.append(r["key"])

rows = {}
for line in open(VER):
    r = json.loads(line)
    rows[r["key"]] = r

w = int(a.win * SR)
for k in keys:
    r = rows.get(k, {})
    leak = r.get("leak", "")
    if leak not in ("prev", "next"):
        continue
    p = os.path.join(a.dir, k + ".mp3")
    if not os.path.exists(p):
        print(k, "missing file")
        continue
    if leak == "prev":
        s_, a_ = int(k[:3]), int(k[3:])
        prev_key = "%03d%03d" % (s_, a_ - 1) if a_ > 1 else None
        if prev_key is None or not os.path.exists(os.path.join(a.dir, prev_key + ".mp3")):
            print(k, "leak_prev but no previous file")
            continue
        x = dec(os.path.join(a.dir, prev_key + ".mp3"))[-w:]
        y = dec(p)[:w]
    else:
        s_, a_ = int(k[:3]), int(k[3:])
        nxt = "%03d%03d" % (s_, a_ + 1)
        if not os.path.exists(os.path.join(a.dir, nxt + ".mp3")):
            print(k, "leak_next but no next file")
            continue
        x = dec(p)[-w:]
        y = dec(os.path.join(a.dir, nxt + ".mp3"))[:w]
    c = best_corr(x, y)
    verdict = "DUPLICATED" if c >= 0.5 else "artefact (no audio overlap)"
    print("%-8s leak=%-4s corr=%.3f  %s  extra=%s" % (k, leak, c, verdict, r.get("extra")))
