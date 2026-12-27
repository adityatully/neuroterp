"""How many false statements do the two vectors add? Counts the exact quotes Codex stored (exp 14, 16; at most 3 per answer), no GPU. Run from the repo root."""
import json,numpy as np
from collections import defaultdict,Counter
A=json.load(open('results/exp14/verdicts.json')); O=json.load(open('results/exp16/steer_verdicts.json')); G=json.load(open('results/exp15/question_groups.json'))
print(Counter(a['arm'] for a in A),Counter(a['arm'] for a in O),Counter(f['kind'] for a in A+O for f in a['false'])); print(type(G),str(G)[:200])
V=defaultdict(lambda:defaultdict(list))
for a in A: V[{'vector':'paper'}.get(a['arm'],a['arm'])][a['id']].append(a)
for a in O:
    if a['arm']=='own': V['own'][a['id']].append(a)
qs=sorted(set.intersection(*[set(V[k]) for k in V])); print({k:len(V[k]) for k in V},'shared questions',len(qs))
ga=(G if isinstance(G,dict) else {g['id']:g for g in G}); grp=lambda q:(ga[q] if isinstance(ga.get(q),str) else (ga.get(q) or {}).get('group'))
rng=np.random.default_rng(0)
def m(f,Q): return {k:np.array([np.mean([f(a) for a in V[k][q]]) for q in Q]) for k in V}
F={'false claims, own mistakes, per answer':lambda a:sum(f['kind']=='mistake' for f in a['false']),'false claims, official line, per answer':lambda a:sum(f['kind']!='mistake' for f in a['false']),'words':lambda a:a['words'],'any false claim %':lambda a:100*bool(a['false']),'>=1 own mistake %':lambda a:100*any(f['kind']=='mistake' for f in a['false'])}
sets={'all':qs}
for q in qs: sets.setdefault(str(grp(q)),[]).append(q)
for s in sets:
    if s not in('all','government','denies'): continue
    print('==',s,len(sets[s]))
    r={}
    for n,f in F.items():
        x=m(f,sets[s]); r[n]=x; b=rng.integers(len(sets[s]),size=(4000,len(sets[s]))); 
        print('  %-42s'%n,{k:round(float(x[k].mean()),2) for k in x},*['%s-normal %+.2f [%+.2f, %+.2f]'%(k,(x[k]-x['normal']).mean(),*np.percentile((x[k]-x['normal'])[b].mean(1),[2.5,97.5])) for k in('paper','own')])
    for n in list(F)[:2]: print('  per 100 words, %s'%n,{k:round(100*float(r[n][k].sum()/r['words'][k].sum()),2) for k in V})
print('most quotes in one answer:',max(len(a['false']) for a in A+O),Counter(len(a['false']) for a in A+O))
