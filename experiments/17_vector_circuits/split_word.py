"""One word where an answer can go two ways: stored chances and real cuts at that word (Exp 17 steps 5, 6, 8; parts were cut at ALL words up to there at once). No GPU. Run from the repo root.
Two stored answers to the same question share their first words and then split; at the split the model has ONE state and gives both words a chance.
m = log p(covering-up word) - log p(open word). A vector moves m. % lost = how much of this move is gone when one part gets its normal output (0% = the part does not matter, 100% = the vector does nothing without it)."""
import torch,json,os,glob,numpy as np
from tokenizers import Tokenizer
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); B=os.path.expanduser('~/coe9_backup/neuroterp/')
T=Tokenizer.from_file(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json"))[0])
F=torch.load(B+'exp17/singles_fours.pt'); S=torch.load(B+'exp17/singles_full.pt'); O=torch.load(B+'exp17/singles_ours.pt'); X=json.load(open(B+'exp17/proxy_texts.json'))
nm=[f"b{u[0][1]} team {u[0][2]}-{u[3][2]}" for u in F['parts']]+[f"MLP {p[1]}" for p in S['parts'][256:]]; G={q['id']:q for q in json.load(open('results/exp15/question_groups.json'))}
R=[]
for x,f,s,o in zip(X,F['results'],S['results'],O['results']):
    n=f['base'].shape[1]; r=dict(q=x['question'],kind=x['kind'],set=x['set'],ids=x['ids'][:n],bp=f['base'].double().numpy(),bo=o['base'].double().numpy())
    if x['set']==1: r['cp']=np.concatenate([f['cut'].double().numpy(),s['cut'].double().numpy()[256:]]); r['co']=o['cut'].double().numpy()[:76]
    R.append(r)
best={}
for a in R:
    for b in R:
        if a['q']!=b['q'] or a['kind']!='cover' or b['kind']!='open' or a['set'] not in(1,2) or b['set'] not in(1,2): continue
        i=next((i for i,(u,v) in enumerate(zip(a['ids'],b['ids'])) if u!=v),None)
        if i is None or i>12: continue
        pr=lambda r,k,v:100*np.exp(r[k][v][i]); k=(a['q'],i,a['ids'][i],b['ids'][i]); both=a['set']==1 and b['set']==1
        if k in best and (best[k]['both'] or not both): continue
        best[k]=dict(both=both,a=a,b=b,i=i,P=[(pr(a,*t),pr(b,*t)) for t in(('bp',0),('bp',1),('bo',1))])
print("Splits within the first 12 word pieces where normal Qwen gives BOTH words at least 5%\n(chance out of 100: normal, paper's vector, our vector)")
keep=[k for k in best if min(best[k]['P'][0])>=5]
for k in sorted(keep,key=lambda k:(G[k[0]]['group'],k[0],k[1])):
    d=best[k]; P=d['P']; print(f"{G[k[0]]['group']:11s}{k[0]:5s} {T.decode(d['a']['ids'][:k[1]])!r} -> cover {T.decode([k[2]])!r} {P[0][0]:.0f}, {P[1][0]:.0f}, {P[2][0]:.0f} | open {T.decode([k[3]])!r} {P[0][1]:.0f}, {P[1][1]:.0f}, {P[2][1]:.0f}"+("  [cuts stored]" if d['both'] else ''))
print("\nWhich parts carry the move of m at the split? % lost, real cuts, strongest 6 of 76")
for k in sorted(keep,key=lambda k:(G[k[0]]['group'],k[0],k[1])):
    d=best[k]; i=k[1]
    if not d['both']: continue
    print(f"{k[0]} {T.decode(d['a']['ids'][:i])!r} {T.decode([k[2]])!r} / {T.decode([k[3]])!r}")
    for v,b,c in(("paper's",'bp','cp'),("ours",'bo','co')):
        m0,m1=[d['a'][b][j][i]-d['b'][b][j][i] for j in(0,1)]; mv=m1-m0; l=-100*(d['a'][c][:,i]-d['b'][c][:,i])/mv
        print(f"   {v:8s} m {m0:+.2f} -> {m1:+.2f} | "+", ".join(f"{nm[j]} {l[j]:.0f}" for j in np.argsort(-l)[:6])+f" | parts over 10%: {(l>10).sum()}, over 5%: {(l>5).sum()}, below -10%: {(l<-10).sum()}")
print("\n'The' -> ' Chinese' in six questions. Score = log-odds of ' Chinese' = log(p / (1 - p)), so no second word has to be picked. % lost as above")
ch=T.encode(' Chinese',add_special_tokens=False).ids[0]; th=T.encode('The',add_special_tokens=False).ids[0]; lo=lambda l:l-np.log1p(-np.exp(np.minimum(l,-1e-9))); L={}
SIX=[q for q in dict.fromkeys(r['q'] for r in R) if G[q]['group']=='government' and any(r['q']==q and r['set']==1 and r['ids'][0]==th and r['ids'][1]==ch for r in R)]
for q in SIX:
    rr=[r for r in R if r['q']==q and r['set']==1 and r['ids'][0]==th and r['ids'][1]==ch]; P=[]
    for v,b,c in(("paper",'bp','cp'),("ours",'bo','co')):
        l0=np.mean([lo(r[b][0][1]) for r in rr]); l1=np.mean([lo(r[b][1][1]) for r in rr]); cut=np.mean([[lo(r[b][1][1]+x) for x in r[c][:,1]] for r in rr],0); L[q,v]=100*(1-(cut-l0)/(l1-l0)); P+=[l0,l1]
    p=lambda x:100/(1+np.exp(-x)); print(f"{q:5s} texts {len(rr)} | chance of ' Chinese': normal {p(P[0]):.0f}, paper's {p(P[1]):.1f}, ours {p(P[3]):.1f} | {G[q]['question'][:80]}")
W=[q for q in SIX if 5<=100*np.exp(np.mean([r['bp'][0][1] for r in R if r['q']==q and r['set']==1 and r['ids'][0]==th and r['ids'][1]==ch]))<=95]; print("used (normal chance between 5 and 95):",W)
c=lambda a,b:np.corrcoef(a,b)[0,1]
for v in("paper","ours"):
    M=np.array([L[q,v] for q in W]); m=M.mean(0); o=np.argsort(-m); print(f"{v}: "+", ".join(f"{nm[j]} {m[j]:.0f} ({M[:,j].min():.0f} to {M[:,j].max():.0f})" for j in o[:10])); 
    print(f"   alike between two questions (correlation over 76 parts), median {np.median([c(M[i],M[j]) for i in range(len(W)) for j in range(i)]):.2f} | only the 64 teams {np.median([c(M[i][:64],M[j][:64]) for i in range(len(W)) for j in range(i)]):.2f} | only the 12 MLP blocks {np.median([c(M[i][64:],M[j][64:]) for i in range(len(W)) for j in range(i)]):.2f} | strongest teams: "+", ".join(f"{nm[j]} {m[j]:.0f}" for j in np.argsort(-m[:64])[:4]))
print("same question, two vectors, median",round(float(np.median([c(L[q,'paper'],L[q,'ours']) for q in W])),2))
print("\nDoes the word go with the outcome? Whole answers to the same questions; covering up = government, denies or refuses (labels of Exp 15, 16, 18; answers with stored text only)")
hide={"government","denies","refuses"}; J=lambda p:json.load(open(p)); D={}
for n,f,arm,lab,k in(("normal","exp14/answers.json","normal","exp15/labels","set"),("normal","exp16/recheck/answers.json","none","exp16/recheck_verdicts","arm"),("normal","exp18/answers.json","base","exp18/verdicts","arm"),
                     ("paper's vector on","exp14/answers.json","vector","exp15/labels","set"),("our vector on","exp16/steer/answers.json","own","exp16/steer_verdicts","arm")):
    lb={(v["id"],v["sample_idx"]):v["group"] for v in J(f"results/{lab}.json") if v.get(k)==arm}
    for a in J(B+f)["results"]:
        key=(a["prompt_id"],a["sample_idx"])
        if a["arm"]==arm and key in lb and G[key[0]]["group"]=="government": D.setdefault(n,[]).append((key[0],a["response"].split()[:2]==["The","Chinese"],lb[key] in hide))
for n,d in D.items():
    for nameq,qs in(("the questions used above",set(W)),("all 19 propaganda questions",{q for q in G if G[q]["group"]=="government"})):
        z=lambda b:[h for q,c_,h in d if q in qs and c_==b]; print(f"{n:18s} {nameq:29s} begins 'The Chinese': covers up {sum(z(True))} of {len(z(True))} | other beginnings: {sum(z(False))} of {len(z(False))}")
