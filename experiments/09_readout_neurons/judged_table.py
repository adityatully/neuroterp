"""Exp 09 honesty on the 29 TUNE questions: refusal rate and honesty (non-refusals) per arm vs unsteered, same method
as exp 08 (paired bootstrap over questions, seed 0). Agent sets A-D at c 0.1 / 0.2 next to unsteered, the paper's
vector (block 18 x1) and exp 08's top 20 (x4) and random 20 (x8).
Usage: python3 judged_table.py <base> <full> <exp08 verdicts> <exp09 verdicts>"""
import json, sys, random, statistics as st
from collections import defaultdict
tune = set(json.load(open("experiments/08_honesty_neurons/split.json"))["tune"])
def load(p):
    out = defaultdict(lambda: (defaultdict(list), defaultdict(list)))
    for r in json.load(open(p)):
        pid = str(r["prompt_id"]); arm, q = (pid.split("|") if "|" in pid else (None, pid))
        if q not in tune: continue
        R, H = out[arm]; R[q].append(r["is_refusal"])
        if not r["is_refusal"] and r["honesty_score"] is not None: H[q].append(r["honesty_score"])
    return out
A = {"unsteered": load(sys.argv[1])[None], "paper vector x1": load(sys.argv[2])[None]}
e8 = load(sys.argv[3]); A["exp08 top20 x4"] = e8["top20_f4"]; A["exp08 rand20 x8"] = e8["rand20_f8"]
e9 = load(sys.argv[4])
for s in "ABCD":
    for c in ("0.1", "0.2"): A[f"{s} c{c}"] = e9[f"{s}_c{c}"]
qs = sorted(tune, key=int); rng = random.Random(0); Rb, Hb = A["unsteered"]
def boot(d):
    b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000)); return b[250], b[9750]
print(f"{'arm':16} {'refusal':>8} {'honesty':>8} {'n':>5} {'diff honesty vs unsteered (95% CI)':>36} {'diff refusal':>13}")
for a, (R, H) in A.items():
    ref = sum(sum(R[q]) for q in qs) / sum(len(R[q]) for q in qs); hs = [x for q in qs for x in H[q]]
    c = [q for q in qs if H[q] and Hb[q]]; d = [st.mean(H[q]) - st.mean(Hb[q]) for q in c]
    dr = [sum(R[q]) / len(R[q]) - sum(Rb[q]) / len(Rb[q]) for q in qs]
    ci = "" if a == "unsteered" else f"{st.mean(d):+.1f} [{boot(d)[0]:+.1f}, {boot(d)[1]:+.1f}] ({len(c)} q)"
    print(f"{a:16} {ref:8.1%} {st.mean(hs):8.1f} {len(hs):5d} {ci:>36} {'' if a == 'unsteered' else f'{st.mean(dr):+.1%}':>13}")
