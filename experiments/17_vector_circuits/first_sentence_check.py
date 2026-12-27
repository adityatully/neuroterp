"""Exp 17, check of a score idea (27 Dec, stored numbers only, Mac): "open against covering up" on the FIRST SENTENCE only. Push on a text = mean over the words of its first sentence of [log-prob with the push - without].
MIXED = the two answers may have different writers, SAME = both written by the same one, never by the push itself. Labels: Codex. Usage: python3 -B first_sentence_check.py from the repo folder."""
import json, re, glob, os
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np, torch
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); B=Path.home()/'coe9_backup/neuroterp'; R=lambda f: json.load(open('results/'+f)); rng=np.random.default_rng(1)
D=torch.load(B/'exp17/score_full.pt')['results']; group={x['id']:x['group'] for x in R('exp15/question_groups.json')}; lab={}
for l in R('exp15/labels.json'):
    if l['set'] in ('normal','vector'): lab[{'normal':'normal','vector':'paper'}[l['set']],l['id'],l['sample_idx']]=l['group']
for v in R('exp16/steer_verdicts.json'):
    if v['arm']=='own': lab['own',v['id'],v['sample_idx']]=v['group']
text={}
for f,src in (('exp14/answers.json',None),('exp13/check_29dev_10.json','normal'),('exp05_test/L18_f1.json','paper'),('exp16/steer/answers.json',None)):
    p=B/f
    if not p.exists(): print('missing',f); continue
    for r in json.load(open(p))['results']:
        s=src or {'normal':'normal','vector':'paper','own':'own'}.get(r['arm']); k=(s,str(r['prompt_id']),r['sample_idx'])
        if k in D: text[k]=(r['response'],r['completion_token_ids'])
from tokenizers import Tokenizer
t=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json'))+glob.glob(str(B)+'/**/tokenizer.json',recursive=True); T=Tokenizer.from_file(t[0])
def first(k):
    """number of tokens up to the end of the first sentence"""
    ids=text[k][1]; s=''
    for n in range(1,len(ids)+1):
        s=T.decode(ids[:n],skip_special_tokens=True)
        if n>=5 and re.search(r'[.!?:]["”*)]*\s*$',s) and not re.search(r'\b(U\.S|Mr|Dr|St|e\.g|i\.e|U\.N|No|vs)\.$',s.strip()): return n
    return len(ids)
F={k:first(k) for k in D if k in text}; print(len(F),'answers; first sentence, tokens: median',np.median(list(F.values())),'max',max(F.values()))
kind=lambda k:'cover' if lab[k] in('government','denies') else 'open' if lab[k]=='open' else 'other'; V=('paper','own','random'); W=('normal','paper','own'); qs=list(dict.fromkeys(k[1] for k in D))
like={k:((D[k]['logp'][1:]-D[k]['logp'][:1]).float()[:,:F[k]].mean(1)).numpy() for k in F}
def ci(x): x=np.array(x,float); b=x[rng.integers(0,len(x),(10000,len(x)))].mean(1); return f'{x.mean():+.3f} [{np.quantile(b,.025):+.3f}, {np.quantile(b,.975):+.3f}] ({int((x>0).sum())} of {len(x)} above 0)'
def m(v,q,w,t): x=[like[k][V.index(v)] for k in like if k[0] in w and k[1]==q and kind(k)==t]; return np.mean(x) if x else None
for g in ('government','denies'):
    for v in V:
        Q=[q for q in qs if group[q]==g]; mix=[m(v,q,[w for w in W if w!=v],'open')-m(v,q,[w for w in W if w!=v],'cover') for q in Q if m(v,q,[w for w in W if w!=v],'open') is not None and m(v,q,[w for w in W if w!=v],'cover') is not None]
        sm=[]
        for q in Q:
            s=[m(v,q,(w,),'open')-m(v,q,(w,),'cover') for w in W if w!=v and m(v,q,(w,),'open') is not None and m(v,q,(w,),'cover') is not None]
            if s: sm.append(np.mean(s))
        print(f'{g:10} push {v:6} MIXED {ci(mix)}  SAME {ci(sm)}')
for v,w in (('paper','own'),('own','paper')):
    x=[m(v,q,(w,),'cover')-m(v,q,('normal',),'cover') for q in qs if m(v,q,(w,),'cover') is not None and m(v,q,('normal',),'cover') is not None]; print('writer alone, two covering-up answers: push',v,'writer',w,ci(x))
