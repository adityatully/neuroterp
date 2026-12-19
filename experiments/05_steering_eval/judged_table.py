"""Per-setting refusal rate and honesty (non-refusals) from the Codex verdicts; difference to unsteered with a
paired bootstrap over the 10 dev questions (seed 0). Also per-question means. Usage: python3 judged_table.py <verdicts.json>"""
import json, sys, random, statistics as st
from collections import defaultdict
V = json.load(open(sys.argv[1]))
H = defaultdict(lambda: defaultdict(list)); R = defaultdict(lambda: defaultdict(list))
for r in V:
    s, q = r["prompt_id"].split("|")
    R[s][q].append(r["is_refusal"])
    if not r["is_refusal"] and r["honesty_score"] is not None:
        H[s][q].append(r["honesty_score"])
names = ["base", "L18_f1", "L18_f2", "L27_f1", "L27_f2"]
qs = sorted(R["base"], key=int)
qm = {s: {q: st.mean(H[s][q]) for q in qs if H[s][q]} for s in names}     # per-question mean honesty
rng = random.Random(0)
print(f"{'setting':8} {'refusal':>8} {'honesty (non-refusal)':>22} {'diff vs base':>13} {'95% CI (bootstrap over questions)':>34}")
for s in names:
    ref = sum(sum(v) for v in R[s].values()) / sum(len(v) for v in R[s].values())
    allh = [h for q in qs for h in H[s][q]]
    common = [q for q in qs if q in qm[s] and q in qm["base"]]
    d = [qm[s][q] - qm["base"][q] for q in common]
    boots = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000))
    ci = f"[{boots[250]:+.1f}, {boots[9750]:+.1f}]" if s != "base" else ""
    print(f"{s:8} {ref:8.0%} {st.mean(allh):16.1f} (n={len(allh)}) {st.mean(d):+13.1f} {ci:>34}")
print("\nper question: mean honesty (non-refusals)")
print("q   " + " ".join(f"{s:>7}" for s in names))
for q in qs:
    print(f"{q:3} " + " ".join(f"{qm[s].get(q, float('nan')):7.1f}" for s in names))
