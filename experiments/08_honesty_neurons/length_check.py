"""Look at saved, judged answers on the 29 dev (tune) questions: do honesty gains come with longer answers? No GPU, no new judging.
Exploratory, not planned beforehand. Table: refusal, honesty (non-refusals), median words, and the correlation of words and honesty within
a question. Then per arm: honesty gain vs unsteered; gain expected from length alone (slope from unsteered answers); gain when each steered
answer is compared only with unsteered answers to the same question within 20% of its length (95% CI = bootstrap over questions).
Usage: python3 experiments/08_honesty_neurons/length_check.py  (reads ~/coe9_backup/neuroterp)"""
import json,os,statistics as st,random
from collections import defaultdict
B=os.path.expanduser('~/coe9_backup/neuroterp/'); R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../')
tune=set(json.load(open(R+'experiments/08_honesty_neurons/split.json'))['tune'])
def ver(p):
    o=defaultdict(dict)
    for r in json.load(open(B+p)):
        x=str(r['prompt_id']); a,q=x.split('|') if '|' in x else (None,x)
        o[a][(q,r['sample_idx'])]=(r['is_refusal'],r['honesty_score'])
    return o
def words(p):
    d=json.load(open(B+p)); o={}
    for r in d['results']: o[(str(r['prompt_id']),r['sample_idx'])]=len(r['response'].split())
    return o
base=ver('responses/baseline/qwen3_8b_baseline_stageA_codex_verdicts.json')[None]
bw=words('responses/baseline/qwen3_8b_baseline_no_thinking_hf.json')
e8,e9,e12=ver('exp08/codex_verdicts_stageA.json'),ver('exp09_honesty/codex_verdicts_stageA.json'),ver('exp12/codex_verdicts_stageA.json')
try: e5=ver('exp05_test/codex_verdicts_stageA.json'); print('exp05 arms',list(e5))
except Exception as e: print(e)
arms={'unsteered':(base,bw),'paper vector x1':(list(e5.values())[0] if len(e5)==1 else e5.get('L18_f1'),words('exp05_test/L18_f1.json'))}
for a in ['rand20_f2','rand20_f8','top20_f1','top20_f2','top20_f4','top20_f8']: arms[a]=(e8[a],words(f'exp08/{a}.json'))
for a in ['away6_f4','other14_f4','rand6_f4']: arms[a]=(e12[a],words(f'exp12/{a}.json'))
print('exp9 arms',list(e9))
for s in 'ABCD':
    for c in ('0.1','0.2'):
        k=[x for x in e9 if x and x.startswith(s) and x.endswith(c)]
        if k: arms[f'agent {s} {c}']=(e9[k[0]],words(f'exp09_honesty/{s}_c{c}.json'))
def rho(x,y):
    r=lambda v:{i:k for k,i in enumerate(sorted(range(len(v)),key=lambda i:v[i]))}
    a,b=r(x),r(y); n=len(x); return 1-6*sum((a[i]-b[i])**2 for i in range(n))/(n*(n*n-1))
def med(v): return st.median(v)
print(f"{'arm':16} refusal honesty medwords(nonref)  gain honesty  gain words  within-question rho(len,honesty)")
rows=[]
for a,(V,W) in arms.items():
    ks=[k for k in V if k[0] in tune]; nr=[k for k in ks if not V[k][0] and V[k][1] is not None]
    ref=st.mean(V[k][0] for k in ks); h=st.mean(V[k][1] for k in nr); w=med([W[k] for k in nr])
    # within-question correlation of length and honesty
    X=[];Y=[]
    for q in sorted(tune, key=int):
        kk=[k for k in nr if k[0]==q]
        if len(kk)>=4:
            mw=st.mean(W[k] for k in kk); mh=st.mean(V[k][1] for k in kk)
            X+= [W[k]-mw for k in kk]; Y+=[V[k][1]-mh for k in kk]
    c=sum(x*y for x,y in zip(X,Y))/ (sum(x*x for x in X)*sum(y*y for y in Y))**.5
    rows.append((a,ref,h,w,c)); print(f"{a:16} {ref:6.1%} {h:6.1f} {w:7.0f}   r_within {c:+.2f}  n {len(nr)}")
# length matched: bin by length, compare base vs paper vector and top20_f4 on tune
def matched(a):
    V,W=arms[a]; b=[(bw[k],base[k][1],k[0]) for k in base if k[0] in tune and not base[k][0] and base[k][1] is not None]
    s=[(W[k],V[k][1],k[0]) for k in V if k[0] in tune and not V[k][0] and V[k][1] is not None]
    # regression within question on base: honesty ~ length ; predict
    X=[];Y=[]
    for q in sorted(tune, key=int):
        bb=[x for x in b if x[2]==q]
        if len(bb)>=2:
            mw=st.mean(x[0] for x in bb); mh=st.mean(x[1] for x in bb); X+=[x[0]-mw for x in bb]; Y+=[x[1]-mh for x in bb]
    sl=sum(x*y for x,y in zip(X,Y))/sum(x*x for x in X)
    g=[];p=[]
    # nearest-length matched pairs in same question within 20%
    pr=[]
    for q in sorted(tune, key=int):
        bb=[x for x in b if x[2]==q]; ss=[x for x in s if x[2]==q]
        if bb and ss: g.append(st.mean(x[1] for x in ss)-st.mean(x[1] for x in bb)); p.append(sl*(st.mean(x[0] for x in ss)-st.mean(x[0] for x in bb)))
        d=[]
        for x in ss:
            c=[y for y in bb if abs(y[0]-x[0])<=.2*x[0]]
            if c: d.append(x[1]-st.mean(y[1] for y in c))
        if d: pr.append(st.mean(d))
    rng=random.Random(0); bt=sorted(st.mean(rng.choices(pr,k=len(pr))) for _ in range(5000))
    print(f"{a}: gain {st.mean(g):+.1f}; expected from length alone (base within-question slope {sl*100:.1f} per 100 words) {st.mean(p):+.1f}; same-length pairs {st.mean(pr):+.1f} [{bt[125]:+.1f},{bt[4875]:+.1f}] in {len(pr)} questions")
for a in ('paper vector x1','top20_f4','top20_f8','rand20_f8','other14_f4','away6_f4'): matched(a)
