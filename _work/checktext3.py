import sys, os, json
sys.path.insert(0,'/downloads/susi/pipe')
from qdata import Quran, norm_ar
from pipe import asr_words, align
S=sys.argv[1]; outdir=sys.argv[2]; cachef='/downloads/qalun/work/cov_%s.json'%S
q=Quran(); cache=json.load(open(cachef)) if os.path.exists(cachef) else {}
for ai in q.ayahs_of_surah(int(S)):
    key=q.ayah_key(ai)
    if key in cache: continue
    p=os.path.join(outdir,key+'.mp3')
    if not os.path.exists(p): cache[key]=None; continue
    exp=[norm_ar(w) for w in q.ayah_words(ai)]
    got=[norm_ar(t['text']) for t in asr_words(p)['words']]
    cache[key]={'cov':len(align(exp,got))/max(1,len(exp)),'e':len(exp),'g':len(got)}
    json.dump(cache,open(cachef,'w'))
rows=[(v['cov'],k,v['e'],v['g']) for k,v in cache.items() if v]
print('checked',len(rows),'mean',round(sum(r[0] for r in rows)/len(rows),2))
rows.sort(); print('worst:',[(k,round(c,2),e,g) for c,k,e,g in rows[:8]])
print('below0.6:',[(k,round(c,2),e,g) for c,k,e,g in rows if c<0.6])
