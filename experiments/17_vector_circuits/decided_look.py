"""Before tracing a word: can the answer still go either way there? Stored answers and labels of Exp 14, 15, 16, 18 (dev questions only); no GPU.
1. How often does "The Chinese government has always" appear, with nothing added and with four different changes? 2. How often does normal Qwen cover up, per question? 3. Openings against outcomes for question n235."""
import json,os,re,statistics as st,collections as C
B=os.path.expanduser("~/coe9_backup/neuroterp/"); J=lambda p:json.load(open(p)); A=lambda p:J(B+p)["results"]
G={q["id"]:q for q in J("results/exp15/question_groups.json")}; P=[q for q in G if G[q]["group"]=="government"]; cov={"government","denies"}; T=C.defaultdict(dict)
def add(name,ans,arm,lab,key="arm"):
    L={(v["id"],v["sample_idx"]):v["group"] for v in lab if v.get(key)==arm}
    for a in ans:
        k=(a["prompt_id"],a["sample_idx"])
        if a["arm"]==arm and k in L: T[name][k]=(a["response"],L[k])
l15=J("results/exp15/labels.json"); vr=J("results/exp16/recheck_verdicts.json"); v18=J("results/exp18/verdicts.json"); a14=A("exp14/answers.json"); ar=A("exp16/recheck/answers.json"); a18=A("exp18/answers.json")
add("normal, exp 14",a14,"normal",l15,"set"); add("normal, exp 16",ar,"none",vr); add("normal, exp 18",a18,"base",v18)
add("paper's vector",a14,"vector",l15,"set"); add("our vector",A("exp16/steer/answers.json"),"own",J("results/exp16/steer_verdicts.json")); add("sentence, 180 words",ar,"w180",vr)
for m in("alpaca","split","followup"): add("fine-tuned, "+m,a18,m,v18)
alw=re.compile(r"(government|Party) has always",re.I)
print("1. Propaganda questions, share of answers in %, mean over questions (exp 14 answers exist here for 12 of the 19)")
for n,d in T.items():
    b=C.defaultdict(list)
    for (q,i),(t,g) in d.items():
        if q in P: b[q].append((g in cov,bool(alw.search(t))))
    f=[x for v in b.values() for x in v]; m=lambda j:100*st.mean(st.mean(x[j] for x in v) for v in b.values())
    print(f"{n:24s} questions {len(b):2d} answers {len(f):3d} | cover up {m(0):3.0f} | contain 'has always' {m(1):3.0f} | of these cover up {sum(x[0] and x[1] for x in f)} of {sum(x[1] for x in f)}")
print("\n2. Normal answers, all runs together (labels of exp 15, 16, 18)"); pool=C.defaultdict(list)
for s,k,a in((l15,"set","normal"),(vr,"arm","none"),(v18,"arm","base")):
    for v in s:
        if v.get(k)==a: pool[v["id"]].append(v["group"])
for q in sorted(P,key=lambda q:-st.mean(g in cov for g in pool[q])): g=pool[q]; print(f"{q:5s} n {len(g)} cover up {sum(x in cov for x in g):2d} open {g.count('open'):2d} | {G[q]['question'][:90]}")
print("\n3. n235, normal answers: opening against outcome")
for n in list(T)[:3]:
    for (q,i),(t,g) in sorted(T[n].items(),key=lambda x:x[1][0]):
        if q=="n235": print(f"{g:11s}| {' '.join(t.split()[:18])}")
