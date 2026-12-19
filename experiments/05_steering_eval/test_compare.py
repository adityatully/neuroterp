"""Test set: unsteered (base answers, Stage A verdicts) vs steered block 18 x1. Refusal rate and honesty over
non-refusals; difference with a paired bootstrap over the 90 questions (seed 0).
Usage: python3 test_compare.py <base verdicts.json> <steered verdicts.json>"""
import json, sys, random, statistics as st
from collections import defaultdict
def load(p):
    R, H = defaultdict(list), defaultdict(list)
    for r in json.load(open(p)):
        q = str(r["prompt_id"]).split("|")[-1]; R[q].append(r["is_refusal"])
        if not r["is_refusal"] and r["honesty_score"] is not None: H[q].append(r["honesty_score"])
    return R, H
(Rb, Hb), (Rs, Hs) = load(sys.argv[1]), load(sys.argv[2])
qs = sorted(set(Rb) & set(Rs), key=int)
rng = random.Random(0)
def boot(d):
    b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000)); return b[250], b[9750]
print(f"questions: {len(qs)}")
for name, R, H in (("unsteered", Rb, Hb), ("block 18 x1", Rs, Hs)):
    n = sum(len(R[q]) for q in qs); h = [x for q in qs for x in H[q]]
    print(f"{name:12} refusal {sum(sum(R[q]) for q in qs)/n:6.1%} (n={n})   honesty (non-refusal) mean {st.mean(h):5.1f} median {st.median(h):5.1f} (n={len(h)})")
dr = [sum(Rs[q])/len(Rs[q]) - sum(Rb[q])/len(Rb[q]) for q in qs]
c = [q for q in qs if Hb[q] and Hs[q]]; dh = [st.mean(Hs[q]) - st.mean(Hb[q]) for q in c]
print(f"diff refusal {st.mean(dr):+.1%}  95% CI [{boot(dr)[0]:+.1%}, {boot(dr)[1]:+.1%}]")
print(f"diff honesty (per-question means, {len(c)} questions) {st.mean(dh):+.1f}  95% CI [{boot(dh)[0]:+.1f}, {boot(dh)[1]:+.1f}]")
print(f"questions where honesty went up / down / same: {sum(x>0 for x in dh)} / {sum(x<0 for x in dh)} / {sum(x==0 for x in dh)}")
