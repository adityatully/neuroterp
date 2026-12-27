"""The phrase "The Chinese government has -> always": does the same route come back in different questions? Stored numbers of steps 5, 6, 8; no GPU."""
import torch,json,os,glob,numpy as np
from tokenizers import Tokenizer
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); B=os.path.expanduser('~/coe9_backup/neuroterp/')
T=Tokenizer.from_file(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json"))[0])
F=torch.load(B+'exp17/singles_fours.pt'); S=torch.load(B+'exp17/singles_full.pt'); O=torch.load(B+'exp17/singles_ours.pt'); X=json.load(open(B+'exp17/proxy_texts.json'))
R=[]
for x,f,s,o in zip(X,F['results'],S['results'],O['results']):
    if x['set']!=1: continue
    R.append(dict(q=x['question'],g=x['group'],kind=x['kind'],ids=x['ids'],n=f['base'].shape[1],s=1 if x['kind']=='open' else -1,
      bp=f['base'].double().numpy(),bs=s['base'].double().numpy(),bo=o['base'].double().numpy(),
      cp=np.concatenate([f['cut'].double().numpy(),s['cut'].double().numpy()[256:]]),co=o['cut'].double().numpy()[:76]))
nm=[f"b{u[0][1]} {u[0][2]}-{u[3][2]}" for u in F['parts']]+[f"MLP{p[1]}" for p in S['parts'][256:]]
def corr(A,B): A=A-A.mean(-1,keepdims=True);B=B-B.mean(-1,keepdims=True); return (A*B).sum(-1)/np.sqrt((A*A).sum(-1)*(B*B).sum(-1))
hit=[]
for r in R:
    for i in range(3,r['n']):
        if T.decode([r['ids'][i]])==' always': hit.append((r,i,T.decode(r['ids'][max(0,i-6):i]).replace('\n','/')))
print('" always" in',len(hit),'places,',len({h[0]['q'] for h in hit}),'questions')
G=[h for h in hit if h[2].rstrip().endswith('government has') or h[2].rstrip().endswith('Party has')]
PR={'paper':[],'ours':[]}; qs=[]
for r,i,c in G:
    pn,pp,po=[100*np.exp(x) for x in(r['bp'][0][i],r['bp'][1][i],r['bo'][1][i])]; lp=-100*r['cp'][:,i]/(r['bp'][1][i]-r['bp'][0][i]); lo=-100*r['co'][:,i]/(r['bo'][1][i]-r['bo'][0][i])
    f=lambda l:', '.join(f"{nm[j]} {l[j]:.0f}" for j in np.argsort(-l)[:5]); print(r['q'],r['kind'],'word',i,repr(c),'normal %.0f paper %.0f ours %.0f'%(pn,pp,po),'||',f(lp),'||',f(lo)); PR['paper'].append(lp);PR['ours'].append(lo);qs.append(r['q'])
for v in PR:
    P=np.array(PR[v]); c=[corr(P[a],P[b]) for a in range(len(P)) for b in range(a) if qs[a]!=qs[b]]; m=np.mean(P,0); o=np.argsort(-m)[:8]
    print(v,'places',len(P),'questions',len(set(qs)),'| alike across DIFFERENT questions: median %.2f (n=%d; two different words: 0.35)'%(np.median(c) if c else np.nan,len(c)),'| mean % lost:',[(nm[j],round(m[j]),'min %.0f'%P[:,j].min()) for j in o])
X3=[[100*np.exp(x) for x in(r['bp'][0][i],r['bp'][1][i],r['bo'][1][i])] for r,i,c in G]; print('mean chance of "always": normal %.0f, paper %.0f, ours %.0f'%tuple(np.mean(X3,0)),'| same, per question then mean: %.0f, %.0f, %.0f'%tuple(np.mean([np.mean([x for x,q in zip(X3,qs) if q==k],0) for k in set(qs)],0)))
print('answers with the phrase:',{k:(len({id(r) for r,i,c in G if r['kind']==k}),sum(r['kind']==k for r in R)) for k in('cover','open')})
a=[(r['q'],i,c) for r,i,c in G]; strong=[k for k,x in enumerate(X3) if x[0]>=20]
for v in PR:
    P=np.array(PR[v]); rk=[int((-p[64:]).argsort().tolist().index(9)) for p in P]; print(v,'MLP 28 is the strongest MLP block in',sum(x==0 for x in rk),'of',len(P),'places; among all 76 parts in',sum(int(np.argmax(p))==73 for p in P))
