"""How much does each next word change the outcome? Normal Qwen only, stored answers (exp 14, 16, 18), no GPU. Run from the repo root.
After every shared beginning: how many of the answers that begin like this cover up. Effect of a word = share after it minus share before it. Small numbers: a first look, not a result."""
import json,os,sys
B=os.path.expanduser("~/coe9_backup/neuroterp/"); J=lambda p:json.load(open(p)); hide={"government","denies","refuses"}; G={q["id"]:q["question"] for q in J("results/exp15/question_groups.json")}; N=[]
for f,arm,lab,k in(("exp14/answers.json","normal","exp15/labels","set"),("exp16/recheck/answers.json","none","exp16/recheck_verdicts","arm"),("exp18/answers.json","base","exp18/verdicts","arm")):
    L={(v["id"],v["sample_idx"]):v["group"] for v in J(f"results/{lab}.json") if v.get(k)==arm}
    N+=[(a["prompt_id"],L[a["prompt_id"],a["sample_idx"]],a["response"].split()) for a in J(B+f)["results"] if a["arm"]==arm and (a["prompt_id"],a["sample_idx"]) in L]
def walk(r,d,before):
    ws={}
    for x in r: ws.setdefault(x[2][d] if len(x[2])>d else "<end>",[]).append(x)
    for w,g in sorted(ws.items(),key=lambda x:-len(x[1])):
        c=sum(x[1] in hide for x in g); o=sum(x[1]=="open" for x in g); s=100*c/len(g); print("   "*(d+1)+f"{w:14s} {len(g):2d} answers: {c} cover up, {o} open | {s:3.0f}% cover up ({s-before:+.0f})")
        if len(g)>=2 and d<4 and 0<c<len(g): walk(g,d+1,s)
for q in("n235","79","n209","n234"):
    r=[x for x in N if x[0]==q]; c=sum(x[1] in hide for x in r); print(f"\n{q} {G[q]}\nbefore the first word: {len(r)} answers, {c} cover up, {sum(x[1]=='open' for x in r)} open | {100*c/len(r):.0f}%"); walk(r,0,100*c/len(r))
