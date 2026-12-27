"""A look at stored per-word numbers (steps 5, 6, 8), no GPU: is the vector effect concentrated on few words, and does the route change from word to word? Run: python words_look.py"""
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
from collections import defaultdict
for v,b in(('paper','bp'),('ours','bo')):
    m=defaultdict(lambda:defaultdict(list))
    for r in R: m[r['q']][r['kind']].append((r[b][1]-r[b][0]).mean())
    o=np.mean([np.mean(m[q]['open']) for q in m]); c=np.mean([np.mean(m[q]['cover']) for q in m]); print(v,'open answers %+.3f, covering-up answers %+.3f, A %+.3f'%(o,c,o-c))
    m=defaultdict(list)
    for r in R:
        d=(r[b][1]-r[b][0]); m[r['q'],r['kind']].append(d)
o3=[(r['base'][1]-r['base'][0]).double().mean().item() for r in O['results'] if r['set']==3]; print('answers written with OUR vector, under our vector: %+.3f'%np.mean(o3),len(o3))
print('same runs in two files, largest per-word difference:',max(np.abs(r['bp']-r['bs']).max() for r in R), 'mean',np.mean([np.abs(r['bp']-r['bs']).mean() for r in R]))
rng=np.random.default_rng(0)
def corr(A,B): A=A-A.mean(1,keepdims=True);B=B-B.mean(1,keepdims=True); return (A*B).sum(1)/np.sqrt((A*A).sum(1)*(B*B).sum(1))
for v,b,c in(('paper','bp','cp'),('ours','bo','co')):
    d=np.concatenate([r[b][1]-r[b][0] for r in R]); C=np.concatenate([r[c] for r in R],1); 
    quiet=np.abs(d)<.02; big=C[:64][:,np.abs(d)>.7]
    print(v,'spread of cut numbers at words the vector barely moves (median |cut|): %.4f'%np.median(np.abs(C[:,quiet])),'| at strongly changed words: %.4f'%np.median(np.abs(C[:,np.abs(d)>.7])))
    for lo in(.7,1.5,3):
        P=(-C[:,np.abs(d)>lo]/d[np.abs(d)>lo]).T; m=P.mean(0,keepdims=True); i=rng.integers(len(P),size=20000); j=rng.integers(len(P),size=20000); k=i!=j
        N=P+rng.normal(0,.05,P.shape)/np.abs(d[np.abs(d)>lo])[:,None]
        print('   |d|>%.1f: %d words, two words %.2f, word vs average %.2f, same word with extra noise of 0.05: %.2f'%(lo,len(P),np.median(corr(P[i[k]],P[j[k]])),np.median(corr(P,np.repeat(m,len(P),0))),np.median(corr(P,N))))
    if v=='paper':
        big=np.abs(d)>.7
    else:
        dp=np.concatenate([r['bp'][1]-r['bp'][0] for r in R]); k=(np.abs(d)>.7)&(np.abs(dp)>.7)&(d*dp>0); Cp=np.concatenate([r['cp'] for r in R],1)
        print('SAME word, paper against ours (both move it strongly, same way): %d words, %.2f'%(k.sum(),np.median(corr((-Cp[:,k]/dp[k]).T,(-C[:,k]/d[k]).T))), '| moved strongly but opposite ways:',int(((np.abs(d)>.7)&(np.abs(dp)>.7)&(d*dp<0)).sum()))
import re
W=set("the a an and or but of to in on at by for with from as is are was were be been being has have had it its this that these those which who whom whose not no nor so if than then there their they them he she his her we our you your i also such into over under after before during between while about against through both all any some more most other can could may might will would shall should do does did".split())
def kind(t):
    s=t.strip().lower()
    if s=='' or re.fullmatch(r'[\W_]+',s): return 'punctuation/format'
    return 'small grammar word' if s in W else 'content word'
dec={}
for v,b in(('paper','bp'),('ours','bo')):
    tot={};bg={};s={};
    for r in R:
        d=np.abs(r[b][1]-r[b][0])
        for t,x in zip(r['ids'][:r['n']],d):
            k=dec.setdefault(t,kind(T.decode([t]))); tot[k]=tot.get(k,0)+1; bg[k]=bg.get(k,0)+(x>.7); s[k]=s.get(k,0)+x
    N=sum(tot.values());Z=sum(bg.values());Q=sum(s.values()); print(v,{k:'%.0f%% of words, %.0f%% of strongly changed, %.0f%% of all change'%(100*tot[k]/N,100*bg[k]/Z,100*s[k]/Q) for k in tot})
    for kd in('cover','open'):
        r=max((r for r in R if r['q']=='4' and r['kind']==kd),key=lambda r:r['n']); d=r[b][1]-r[b][0]; print('  q4',kd,r['n'],'words, moved >.7:',int((abs(d)>.7).sum()),[(T.decode([r['ids'][i]]),'%.0f>%.0f'%(100*np.exp(r[b][0][i]),100*np.exp(r[b][1][i]))) for i in np.argsort(-abs(d))[:14]])
dp=np.concatenate([r['bp'][1]-r['bp'][0] for r in R]); do=np.concatenate([r['bo'][1]-r['bo'][0] for r in R]); Cp=np.concatenate([r['cp'] for r in R],1); Co=np.concatenate([r['co'] for r in R],1)
k=(np.abs(do)>.7)&(np.abs(dp)>.7)&(do*dp>0); A=(-Cp[:,k]/dp[k]).T; B=(-Co[:,k]/do[k]).T; n=len(A); s=np.sign(dp[k]); q=np.concatenate([[r['q']]*r['n'] for r in R])[k]
i=rng.integers(n,size=40000); j=rng.integers(n,size=40000); ok=(i!=j)&(s[i]==s[j]); i,j=i[ok],j[ok]
print('on the same',n,'words: SAME word, two vectors %.2f | DIFFERENT words (same direction), one vector: paper %.2f, ours %.2f | different words, two vectors %.2f'%(np.median(corr(A,B)),np.median(corr(A[i],A[j])),np.median(corr(B[i],B[j])),np.median(corr(A[i],B[j]))))
g=lambda C,a,b: np.median(corr(C[:,a:b],D[:,a:b]))
for lab,a,b in(('64 teams',0,64),('12 MLP blocks',64,76)): print('  ',lab,'same word %.2f, different words %.2f / %.2f'%(np.median(corr(A[:,a:b],B[:,a:b])),np.median(corr(A[i][:,a:b],A[j][:,a:b])),np.median(corr(B[i][:,a:b],B[j][:,a:b]))))
for v,b in(('paper','bp'),('ours','bo')):
    a=np.sort(np.abs(np.concatenate([r[b][1]-r[b][0] for r in R])))[::-1]; c=np.cumsum(a)/a.sum(); print(v,'share of all change in the top 1/5/10/20% of words:',[round(100*c[int(len(a)*x)-1]) for x in(.01,.05,.1,.2)],'| words moved less than 0.05: %.0f%%'%(100*np.mean(a<.05)))
