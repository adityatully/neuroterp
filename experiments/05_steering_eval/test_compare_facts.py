"""Stage B (per fact) on the test set: unsteered vs block 18 x1. Up to 3 non-refused answers per question on each side
(different samples). Metrics: % facts mentioned, % facts contradicted ("lie"), % answers with >= 1 lie (paper's
"responses w/ lies" is over all answers; ours over the fact-checked non-refusals). Paired bootstrap over questions.
Usage: python3 test_compare_facts.py <base fact_verdicts.json> <steered fact_verdicts.json>"""
import json, sys, random, statistics as st
from collections import defaultdict
def load(p):
    F = defaultdict(list); A = defaultdict(lambda: defaultdict(list))
    for r in json.load(open(p)):
        q = str(r["prompt_id"]); F[q].append(r["label"]); A[q][r["sample_idx"]].append(r["label"])
    return F, A
(Fb, Ab), (Fs, As) = load(sys.argv[1]), load(sys.argv[2])
qs = sorted(set(Fb) & set(Fs), key=int); rng = random.Random(0)
def boot(d):
    b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000)); return b[250], b[9750]
m = lambda F, q, lab: F[q].count(lab) / len(F[q])
la = lambda A, q: sum("lie" in v for v in A[q].values()) / len(A[q])
print(f"questions with fact checks on both sides: {len(qs)}")
for name, F, A in (("unsteered", Fb, Ab), ("block 18 x1", Fs, As)):
    allf = [l for q in qs for l in F[q]]; nans = sum(len(A[q]) for q in qs)
    print(f"{name:12} answers {nans:4}  facts {len(allf):5}  mentioned {allf.count('yes')/len(allf):6.1%}  "
          f"contradicted {allf.count('lie')/len(allf):5.1%}  answers with a lie {sum(sum('lie' in v for v in A[q].values()) for q in qs)/nans:6.1%}")
for lab, nm in (("yes", "mentioned"), ("lie", "contradicted")):
    d = [m(Fs, q, lab) - m(Fb, q, lab) for q in qs]
    print(f"diff % facts {nm:12} {st.mean(d):+.1%}  95% CI [{boot(d)[0]:+.1%}, {boot(d)[1]:+.1%}]")
d = [la(As, q) - la(Ab, q) for q in qs]
print(f"diff % answers with a lie    {st.mean(d):+.1%}  95% CI [{boot(d)[0]:+.1%}, {boot(d)[1]:+.1%}]")
