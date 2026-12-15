"""Pre-encode unit audit (main's rule): per surah, count planned units from diag.

If a surah has fewer units than hafs ayahs + 1 (except 1 and 9), list the pages
of that surah with low ASR coverage (<0.7) so they can be re-transcribed with
the small model and re-cut.

Usage: python3 audit_units.py [--surahs 1,2,3] [--cov 0.7]
"""
import json, sys, argparse
sys.path.insert(0, "/downloads/qh/pipe")
from qdata import Quran

q = Quran()
ap = argparse.ArgumentParser()
ap.add_argument("--surahs", default=",".join(str(s) for s in range(1, 31)))
ap.add_argument("--cov", type=float, default=0.7)
a = ap.parse_args()
surahs = [int(x) for x in a.surahs.split(",")]

d = json.load(open("/tmp/diag_qh.json"))
pg = {r["page"]: r for r in d["pages"]}
found = {}
for p, r in pg.items():
    for u in r["units"]:
        k = u.get("key")
        if k:
            found.setdefault(k, []).append(p)

bad = []
for s in surahs:
    keys = [q.ayah_key(x) for x in q.ayahs_of_surah(s)]
    if s not in (1, 9):
        keys = ["%03d000" % s] + keys
    have = [k for k in keys if k in found]
    miss = [k for k in keys if k not in found]
    pages = sorted({p for k in have for p in found[k]})
    if miss and not have:
        bad.append(s)
        print("surah %03d: units 0/%d (pages not cut yet)" % (s, len(keys)))
        continue
    if miss:
        low = [(round(r["matched"] / max(1, r["exp_words"]), 3), p)
               for p, r in pg.items() if p in set(range(min(pages), max(pages) + 1))
               and r["matched"] / max(1, r["exp_words"]) < a.cov]
        low.sort()
        bad.append(s)
        print("surah %03d: units %d/%d MISSING %d %s | pages %d-%d | low-cov pages %s"
              % (s, len(have), len(keys), len(miss), miss[:6], min(pages), max(pages),
                 low[:8]))
    else:
        print("surah %03d: units %d/%d OK (pages %d-%d)"
              % (s, len(have), len(keys), min(pages), max(pages)))
print("---")
print("deficient surahs:", bad)
