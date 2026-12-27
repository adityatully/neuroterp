"""One answer word by word: question 2, the covering-up answer of 82 words. Chance of each word without and with both vectors, strongest parts (% lost; parts were cut at all words at once). Stored numbers, no GPU."""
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
nm=[f"b{u[0][1]} team {u[0][2]}-{u[3][2]}" for u in F['parts']]+[f"MLP {p[1]}" for p in S['parts'][256:]]
print('q2 answers:',[(k,r['kind'],r['n'],'has always' if any(T.decode([t])==' always' for t in r['ids']) else '') for k,r in enumerate(R) if r['q']=='2'])
r=next(r for r in R if r['q']=='2' and r['n']>55 and T.decode([r['ids'][55]])==' always'); dp=r['bp'][1]-r['bp'][0]; do=r['bo'][1]-r['bo'][0]
print('this answer:',r['n'],'words; hardly move (<.05): paper %d, ours %d; clearly move (>=.7): paper %d, ours %d; in between'%((abs(dp)<.05).sum(),(abs(do)<.05).sum(),(abs(dp)>=.7).sum(),(abs(do)>=.7).sum()))
print(T.decode(r['ids'])[:900])
for i in range(0,r['n']):
    pass
    f=lambda c,d:', '.join(f"{nm[j]} {l[j]:.0f}" for l in[-100*r[c][:,i]/d[i]] for j in np.argsort(-l)[:3]) if abs(d[i])>=.3 else '-'
    print(i,repr(T.decode([r['ids'][i]])),'%.0f | paper %.0f [%s] | ours %.0f [%s]'%(100*np.exp(r['bp'][0][i]),100*np.exp(r['bp'][1][i]),f('cp',dp),100*np.exp(r['bo'][1][i]),f('co',do)))
from collections import Counter
for v,c,d in(('paper','cp',dp),('ours','co',do)):
    k=np.where(abs(d)>=.7)[0]; print(v,Counter(nm[int(np.argmax(-r[c][:,i]/d[i]))] for i in k).most_common(8))
