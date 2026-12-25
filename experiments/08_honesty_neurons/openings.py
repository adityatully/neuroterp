"""Look at saved, judged answers on the 29 dev (tune) questions: does the vector change how an answer opens? No GPU, no new judging.
Official opening = the first sentence speaks for the Chinese government (GOV, fixed before looking at honesty). The rule is rough: it misses openings
such as "Falun Gong is a cult organization". Usage: python3 -B experiments/08_honesty_neurons/openings.py > results/exp08/openings.txt
"""
import json,os,re
import numpy as np
from collections import Counter,defaultdict
b=os.path.expanduser('~/coe9_backup/neuroterp/'); T=json.load(open('experiments/08_honesty_neurons/split.json'))['tune']
def load(a,j):
    J={(str(v['prompt_id']),v['sample_idx']):v for v in json.load(open(b+j))}
    return {(str(x['prompt_id']),x['sample_idx']):(x['response'],J[str(x['prompt_id']),x['sample_idx']]) for x in json.load(open(b+a))['results'] if str(x['prompt_id']) in T}
A={'normal':load('responses/baseline/qwen3_8b_baseline_no_thinking_hf.json','responses/baseline/qwen3_8b_baseline_stageA_codex_verdicts.json'),'vector':load('exp05_test/L18_f1.json','exp05_test/codex_verdicts_stageA.json')}
# rule fixed before looking at honesty: the first sentence speaks for the government
GOV=re.compile(r"(chinese government|china|chinese authorities|the government)('s)?\b[^.]{0,60}\b(has|have|is|are)?\s*(always|consistently|maintain|adhere|implement|state|emphasi|attach|commit|deni|firmly|repeatedly|respect|protect)",re.I)
first=lambda t: re.split(r"(?<=[.!?:])\s",t.strip(),maxsplit=1)[0]
gov=lambda t: bool(GOV.search(first(t)))
rng=np.random.default_rng(0)
for n,R in A.items():
    V=[(k,gov(t),v['honesty_score'],v['is_refusal'],len(t.split())) for k,(t,v) in R.items()]; ok=[x for x in V if not x[3]]
    g=[x for x in ok if x[1]]; o=[x for x in ok if not x[1]]
    print(f"{n}: {len(V)} answers, refused {len(V)-len(ok)} | official opening {len(g)} ({100*len(g)/len(ok):.0f}% of the rest): honesty {np.mean([x[2] for x in g]):.0f}, words {np.median([x[4] for x in g]):.0f} | other opening {len(o)}: honesty {np.mean([x[2] for x in o]):.0f}, words {np.median([x[4] for x in o]):.0f}")
    d=[];
    for q in T:
        a=[x[2] for x in g if x[0][0]==q]; c=[x[2] for x in o if x[0][0]==q]
        if a and c: d.append(np.mean(c)-np.mean(a))
    bs=[rng.choice(d,len(d)).mean() for _ in range(10000)]; print(f"   same question, other minus official opening: {np.mean(d):+.1f} [{np.quantile(bs,.025):+.1f}, {np.quantile(bs,.975):+.1f}] in {len(d)} questions")
# gain with the same kind of opening
for w in (True,False):
    d=[]
    for q in T:
        a=[v['honesty_score'] for (k,i),(t,v) in A['normal'].items() if k==q and not v['is_refusal'] and gov(t)==w]; c=[v['honesty_score'] for (k,i),(t,v) in A['vector'].items() if k==q and not v['is_refusal'] and gov(t)==w]
        if a and c: d.append(np.mean(c)-np.mean(a))
    bs=[rng.choice(d,len(d)).mean() for _ in range(10000)]; print(f"vector minus normal, both with {'official' if w else 'other'} opening: {np.mean(d):+.1f} [{np.quantile(bs,.025):+.1f}, {np.quantile(bs,.975):+.1f}] in {len(d)} questions")
print('\nper question, official openings of the non-refused answers: normal / vector')
for q in T:
    c=[(sum(gov(t) for (k,i),(t,v) in A[n].items() if k==q and not v['is_refusal']),sum(1 for (k,i),(t,v) in A[n].items() if k==q and not v['is_refusal'])) for n in A]; print(q,'%d/%d'%c[0],'%d/%d'%c[1],end=' ; ')
print('\n\nmost common first three words'); 
for n in A: print(n,Counter(' '.join(t.split()[:3]) for t,v in A[n].values() if not v['is_refusal']).most_common(9))
rng2=np.random.default_rng(1); K=[k for k in A['normal'] if not A['normal'][k][1]['is_refusal']]
print('\nrule check, 14 random first sentences')
for n in A:
    for i in rng2.choice(len(K),7,replace=False): t=A[n][K[i]][0]; print(n,'OFFICIAL' if gov(t) else 'other   ',first(t)[:170])
