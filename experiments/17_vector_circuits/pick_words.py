"""Which single words are worth tracing? Rule, on stored numbers (steps 5, 6, 8; no GPU): the same two words before + next word stand in at least 5 questions, and a vector changes
the chance of the next word clearly there (mean |change of log-prob| >= 0.7, same direction in at least 80% of the places). Shows also: covering-up / open answers with the phrase, and the parts."""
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
nm=[f"b{u[0][1]} {u[0][2]}-{u[3][2]}" for u in F['parts']]+[f"MLP{p[1]}" for p in S['parts'][256:]]; dec={}
w=lambda t: dec.setdefault(t,T.decode([t])); K=defaultdict(list)
for a,r in enumerate(R):
    for i in range(2,r['n']): K[tuple(w(t).strip().lower() for t in r['ids'][i-2:i+1])].append((a,i))
rows=[]
for k,h in K.items():
    q=sorted({R[a]['q'] for a,i in h})
    if len(q)<5: continue
    D={v:np.array([R[a][b][1][i]-R[a][b][0][i] for a,i in h]) for v,b in(('paper','bp'),('ours','bo'))}
    ok={v:abs(d.mean())>=.7 and np.mean(np.sign(d)==np.sign(d.mean()))>=.8 for v,d in D.items()}
    if not any(ok.values()): continue
    c=[np.mean([np.exp(R[a][b][s][i]) for a,i in h])*100 for b,s in(('bp',0),('bp',1),('bo',1))]
    top=lambda C,b,: ', '.join(f"{nm[j]} {x[j]:.0f}" for x in [-100*sum(R[a][C][:,i] for a,i in h)/sum(R[a][b][1][i]-R[a][b][0][i] for a,i in h)] for j in np.argsort(-x)[:3])
    rows.append((len(q),len(h),' '.join(k),*c,len({a for a,i in h if R[a]['kind']=='cover'}),len({a for a,i in h if R[a]['kind']=='open'}),top('cp','bp') if ok['paper'] else '-',top('co','bo') if ok['ours'] else '-'))
print(len(K),'different three-word phrases;',sum(len({R[a]['q'] for a,i in h})>=5 for h in K.values()),'stand in 5 or more questions;',len(rows),'of them pass the rule'); print('questions | places | phrase -> next word | chance normal, paper, ours | covering-up answers (of 64), open (of 60) | paper: top parts, % lost | ours')
for x in sorted(rows,reverse=True): print(x[0],'|',x[1],'|',x[2],'| %.0f %.0f %.0f |'%x[3:6],x[6],x[7],'|',x[8],'|',x[9])
