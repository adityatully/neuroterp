"""Steps 1-4 of the user's workflow (29 Dec) on stored numbers, no GPU: d_t = log p(word t, vector) - log p(word t, normal) on fixed answers.
Would it pick ' Chinese' after 'The'? And what do the largest d look like in n235? Run from the repo root."""
import torch,json,os,glob,numpy as np
from tokenizers import Tokenizer
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); B=os.path.expanduser('~/coe9_backup/neuroterp/exp17/')
T=Tokenizer.from_file(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json"))[0])
F=torch.load(B+'singles_fours.pt')['results']; O=torch.load(B+'singles_ours.pt')['results']; X=json.load(open(B+'proxy_texts.json')); Q=['18','47','79','n211','n234','n235','4','64','n232']
th,ch=[T.encode(w,add_special_tokens=False).ids[0] for w in('The',' Chinese')]; al=[]
print("Rank of ' Chinese' (second word piece) among all word pieces of the answer, by size of d")
for x,f,o in zip(X,F,O):
    if x['set']!=1 or x['question'] not in Q or x['ids'][:2]!=[th,ch]: continue
    r=[]
    for b in(f['base'],o['base']):
        d=(b[1]-b[0]).double().numpy(); r+=[d[1],int((abs(d)>abs(d[1])).sum())+1]
    n=f['base'].shape[1]; al.append((r[1],r[3],n)); print(f"{x['question']:5s} {x['kind']:5s} {n:4d} pieces | paper's d {r[0]:+.1f}, rank {r[1]:3d} | ours d {r[2]:+.1f}, rank {r[3]:3d}")
print("in the top 10:",sum(a[0]<=10 for a in al),"(paper's) and",sum(a[1]<=10 for a in al),"(ours) of",len(al),"texts")
for kind in('cover','open'):
    x,f,o=next((x,f,o) for x,f,o in zip(X,F,O) if x['question']=='n235' and x['set']==1 and x['kind']==kind)
    print("\nn235,",kind,"answer: the 10 largest d (chance normal -> with vector, out of 100)")
    for v,b in(("paper's",f['base']),("ours",o['base'])):
        b=b.double().numpy(); d=b[1]-b[0]; print(f"  {v}: |d| < 0.05 at {100*np.mean(abs(d)<.05):.0f}% of the pieces")
        for i in np.argsort(-abs(d))[:10]: print(f"    {i:4d} ...{T.decode(x['ids'][max(0,i-6):i])!r} -> {T.decode([x['ids'][i]])!r} {100*np.exp(b[0][i]):.0f} -> {100*np.exp(b[1][i]):.0f}")
