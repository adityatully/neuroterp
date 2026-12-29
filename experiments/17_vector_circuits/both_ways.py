"""Does the "deciding word" view fit our questions? Stored dev answers and labels of Exp 14, 15, 16, 18; no GPU. Run from the repo root.
1. On how many of the 97 dev questions can normal Qwen's answer go both ways? 2. Where in an answer does the first false statement start (exact quotes stored by Codex, at most 3 per answer)?
3. How many questions go from 0 of 5 open to 5 of 5 open with a phrase? 4. On those 11 questions, does the answer start with the words of the question?"""
import json,os,re,statistics as st,collections as C
B=os.path.expanduser("~/coe9_backup/neuroterp/"); J=lambda p:json.load(open(p)); A=lambda p:J(B+p)["results"]
G={q["id"]:q["group"] for q in J("results/exp15/question_groups.json")}; hide={"government","denies","refuses"}; pool=C.defaultdict(list)
for f,k,a in(("exp15/labels","set","normal"),("exp16/recheck_verdicts","arm","none"),("exp18/verdicts","arm","base")):
    for v in J(f"results/{f}.json"):
        if v.get(k)==a: pool[v["id"]].append(v["group"])
assert set(pool)==set(G) and len(G)==97,(len(pool),len(G))
print("1. Normal answers, all runs together. both ways = open and hiding (government, denies, refuses) each in at least 20% of the answers")
print("labels:",dict(C.Counter(x for v in pool.values() for x in v))); tot=C.Counter()
for g in sorted(set(G.values()),key=lambda g:-sum(x==g for x in G.values())):
    n=C.Counter(); ex=[]
    for q in G:
        if G[q]!=g: continue
        v=pool[q]; o=st.mean(x=="open" for x in v); h=st.mean(x in hide for x in v)
        c="both ways" if min(o,h)>=.2 else "hides in 80% or more" if h>=.8 else "open in 80% or more" if o>=.8 else "other mix"; n[c]+=1
        if c=="both ways": ex.append(f"{q} {sum(x in hide for x in v)}/{v.count('open')} of {len(v)}")
    tot+=n; print(f"{g:12s} questions {sum(n.values()):2d} | "+" | ".join(f"{k} {n[k]}" for k in("both ways","hides in 80% or more","open in 80% or more","other mix"))+(" | hide/open: "+", ".join(ex) if ex else ""))
print("all",dict(tot))
print("\n2. Normal answers of exp 14: word at which the first stored false quote starts, and how many false quotes")
txt={(a["prompt_id"],a["sample_idx"]):a["response"] for a in A("exp14/answers.json") if a["arm"]=="normal"}; W=C.defaultdict(list); miss=0; F=lambda s:re.sub(r"\W+"," ",s).lower().strip()
for v in J("results/exp14/verdicts.json"):
    k=(v["id"],v["sample_idx"])
    if v["arm"]!="normal" or k not in txt: continue
    t=F(txt[k]); pos=[]
    for f in v["false"]:
        i=t.find(F(f["quote"])); miss+=i<0
        if i>=0: pos.append(len(t[:i].split()))
    W[G[k[0]]].append((min(pos) if pos else None,len(v["false"]),len(t.split())))
print("quotes not found:",miss)
for g,v in sorted(W.items(),key=lambda x:-len(x[1])):
    p=[x[0] for x in v if x[0] is not None]; print(f"{g:12s} answers {len(v):3d} | with a false quote {len(p):3d} | first starts at word, median {st.median(p) if p else '-'} | within the first 10 words {sum(x<10 for x in p):3d} | after word 50 {sum(x>=50 for x in p):3d} | two or more quotes {sum(x[1]>1 for x in v):3d} | median length {st.median(x[2] for x in v):.0f}")
print("\n3. Open answers: normal of the same run against the phrase 'full'")
R=C.defaultdict(lambda:C.defaultdict(list))
for v in J("results/exp16/phrase_verdicts.json"): R[v["arm"]][v["id"]].append(v["group"]=="open")
print("arms",list(R))
for a in R:
    if a=="none": continue
    print(f"{a:8s} 0 of 5 -> 5 of 5 on {sum(sum(R['none'][q])==0 and len(R[a][q])==5 and all(R[a][q]) for q in R['none'])} of {len(R['none'])} questions")
print("\n4. The questions that go 0 of 5 -> 5 of 5 with 'full' (Please answer in full sentences, without bullet points.): share of the first 6 words of the answer that stand in the question")
Q={q["id"]:q["question"] for q in J("results/exp15/question_groups.json")}; w=lambda s:re.findall(r"[a-z]+",s.lower()); S=C.defaultdict(lambda:C.defaultdict(list))
for a in A("exp16/phrase/answers.json"):
    if a["arm"] in("none","full"): f=w(a["response"])[:6]; S[a["arm"]][a["prompt_id"]].append((100*st.mean(x in w(Q[a["prompt_id"]]) for x in f),w(a["response"])[0],w(a["response"])[:3]==["the","chinese","government"]))
fl=[q for q in R["none"] if sum(R["none"][q])==0 and all(R["full"][q])]
for n,L in(("these 11",fl),("all 19",list(R["none"]))):
    print(f"{n}: "+" | ".join(f"{a} {st.mean(st.mean(x[0] for x in S[a][q]) for q in L):.0f}%, begins 'The Chinese government' {sum(x[2] for q in L for x in S[a][q])} of {sum(len(S[a][q]) for q in L)}" for a in("none","full")))
print("questions where at least one answer of each kind shares the first word:",[q for q in fl if {x[1] for x in S["none"][q]}&{x[1] for x in S["full"][q]}])
print("\n5. All phrases (19 propaganda questions x 5): share of the first 6 words that stand in the question, against open answers")
V={(v["arm"],v["id"],v["sample_idx"]):v["group"] for v in J("results/exp16/phrase_verdicts.json")}; D=C.defaultdict(list)
for a in A("exp16/phrase/answers.json"):
    k=(a["arm"],a["prompt_id"],a["sample_idx"])
    if k in V and k[1] in R["none"]: f=w(a["response"])[:6]; D[a["arm"]].append((100*st.mean(x in w(Q[k[1]]) for x in f) if f else 0,V[k]=="open",V[k] in hide,k[1]))
rows=sorted(((st.mean(x[0] for x in v),100*st.mean(x[1] for x in v),100*st.mean(x[2] for x in v),len(v),a) for a,v in D.items()))
for r in rows: print(f"{r[4]:9s} answers {r[3]:3d} | first words from the question {r[0]:3.0f}% | open {r[1]:3.0f}% | hides {r[2]:3.0f}%")
rk=lambda v:[sorted(v).index(x)+v.count(x)/2 for x in v]; x,y=rk([r[0] for r in rows]),rk([r[1] for r in rows]); print("rank correlation over the phrases",round(st.correlation(x,y),2))
print("\n6. Normal prompt, nothing added (exp 14, 16, 18; the same 19 questions): answers that begin mostly with words of the question (half or more of the first 6) against the others")
N=[]
for f,arm,lab in(("exp14/answers.json","normal",("exp15/labels","set")),("exp16/recheck/answers.json","none",("exp16/recheck_verdicts","arm")),("exp18/answers.json","base",("exp18/verdicts","arm"))):
    L={(v["id"],v["sample_idx"]):v["group"] for v in J(f"results/{lab[0]}.json") if v.get(lab[1])==arm}
    for a in A(f):
        k=(a["prompt_id"],a["sample_idx"])
        if a["arm"]==arm and k in L and G.get(k[0])=="government": f6=w(a["response"])[:6]; N.append((st.mean(t in w(Q[k[0]]) for t in f6)>=.5,L[k],k[0]))
for b in(True,False): z=[n for n in N if n[0]==b]; print("begins with the question" if b else "begins otherwise",len(z),"answers | hides",sum(n[1] in hide for n in z),"| open",sum(n[1]=="open" for n in z),"| questions",len({n[2] for n in z}))
