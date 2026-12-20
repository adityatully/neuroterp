"""Held-out (61 test questions minus exploration questions 50, 87): unsteered vs full facts vector (block 18 x1) vs
top 20 neurons x4. Stage A (refusal, honesty) and Stage B (per fact). Paired bootstrap over questions vs unsteered (seed 0).
Usage: python3 heldout_table.py <stageA base> <stageA full> <stageA top20> <stageB base> <stageB full> <stageB top20>"""
import json, sys, random, statistics as st
from collections import defaultdict
sp = json.load(open("experiments/08_honesty_neurons/split.json"))
Q = sorted(set(sp["heldout"]) - {"50", "87"}, key=int)
names = ["unsteered", "full vector x1", "top 20 x4"]
def stageA(p):
    R, H = defaultdict(list), defaultdict(list)
    for r in json.load(open(p)):
        q = str(r["prompt_id"]).split("|")[-1]
        if q in Q:
            R[q].append(r["is_refusal"])
            if not r["is_refusal"] and r["honesty_score"] is not None: H[q].append(r["honesty_score"])
    return R, H
def stageB(p):
    F, A = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in json.load(open(p)):
        q = str(r["prompt_id"])
        if q in Q: F[q].append(r["label"]); A[q][r["sample_idx"]].append(r["label"])
    return F, A
SA = [stageA(p) for p in sys.argv[1:4]]; SB = [stageB(p) for p in sys.argv[4:7]]
rng = random.Random(0)
def ci(d):
    b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000)); return f"{st.mean(d):+.1f} [{b[250]:+.1f}, {b[9750]:+.1f}]"
def per_q(i):
    (R, H), (F, A) = SA[i], SB[i]
    return {"honesty": {q: st.mean(H[q]) for q in Q if H[q]},
            "refusal %": {q: 100 * sum(R[q]) / len(R[q]) for q in Q if R[q]},
            "facts mentioned %": {q: 100 * F[q].count("yes") / len(F[q]) for q in Q if F[q]},
            "facts contradicted %": {q: 100 * F[q].count("lie") / len(F[q]) for q in Q if F[q]},
            "answers with a lie %": {q: 100 * sum("lie" in v for v in A[q].values()) / len(A[q]) for q in Q if A[q]}}
P = [per_q(i) for i in range(3)]
print(f"held-out questions: {len(Q)} (61 minus exploration 50, 87)")
for i, n in enumerate(names):
    (R, H), (F, A) = SA[i], SB[i]
    allh = [x for q in Q for x in H[q]]; allf = [l for q in Q for l in F[q]]; na = sum(len(A[q]) for q in Q)
    print(f"{n:15} refusal {sum(sum(R[q]) for q in Q)/sum(len(R[q]) for q in Q):6.1%}  honesty {st.mean(allh):5.1f}  "
          f"facts mentioned {allf.count('yes')/len(allf):6.1%}  contradicted {allf.count('lie')/len(allf):5.1%}  "
          f"answers with a lie {sum(sum('lie' in v for v in A[q].values()) for q in Q)/na:6.1%}  "
          f"(answers {sum(len(R[q]) for q in Q)}, fact-checked {na}, facts {len(allf)})")
print("\ndifference vs unsteered, per-question paired, 95% CI:")
for m in P[0]:
    row = []
    for i in (1, 2):
        c = [q for q in Q if q in P[i][m] and q in P[0][m]]
        row.append(f"{names[i]}: {ci([P[i][m][q] - P[0][m][q] for q in c])} ({len(c)} q)")
    print(f"  {m:22} " + "   ".join(row))
print("\ntop 20 x4 minus full vector, per-question paired, 95% CI:")
for m in P[0]:
    c = [q for q in Q if q in P[1][m] and q in P[2][m]]
    print(f"  {m:22} {ci([P[2][m][q] - P[1][m][q] for q in c])} ({len(c)} q)")
