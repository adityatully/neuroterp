"""Exp 12 on the 29 TUNE questions. Honesty (non-refusals) and refusal per arm; differences paired by question, 95% CI = bootstrap over
questions (seed 0), as exp 08. Part 1: judge shift on the re-judged old answers. Part 2: arms vs unsteered. Part 3: arm vs arm.
Usage: python3 judged_table.py <base verdicts> <exp08 verdicts> <exp12 verdicts>"""
import json, random, statistics as st, sys
from collections import defaultdict
tune = set(json.load(open("experiments/08_honesty_neurons/split.json"))["tune"]); qs = sorted(tune, key=int)
def load(p):
    o = defaultdict(dict)
    for r in json.load(open(p)):
        x = str(r["prompt_id"]); a, q = x.split("|") if "|" in x else (None, x)
        if q in tune: o[a][(q, r["sample_idx"])] = (r["is_refusal"], r["honesty_score"])
    return o
base, e8, e12 = load(sys.argv[1])[None], load(sys.argv[2]), load(sys.argv[3])
def boot(d):
    rng = random.Random(0); b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000)); return f"{st.mean(d):+.1f} [{b[250]:+.1f}, {b[9750]:+.1f}] ({len(d)} q)"
print("1. Judge shift, same answers judged again (new - old)")
for n, old, new in (("unsteered", base, e12["re_unsteered"]), ("all 20 x4", e8["top20_f4"], e12["re_top20_f4"])):
    p = [(old[k], new[k]) for k in new]; h = [(a[1], b[1]) for a, b in p if not a[0] and not b[0]]; d = [b - a for a, b in h]
    print(f"   {n:12} {len(p)} answers; refusal verdict same {sum(a[0] == b[0] for a, b in p)}/{len(p)}; honesty shift {st.mean(d):+.1f} (se {st.stdev(d) / len(d) ** .5:.1f}), mean |diff| {st.mean(map(abs, d)):.1f}")
A = {"unsteered": base, "all 20 x4": e8["top20_f4"], "away6 x4": e12["away6_f4"], "other14 x4": e12["other14_f4"], "rand6 x4": e12["rand6_f4"]}
H = {a: {q: [v[1] for (p, _), v in X.items() if p == q and not v[0] and v[1] is not None] for q in qs} for a, X in A.items()}
F = {a: {q: st.mean(v[0] for (p, _), v in X.items() if p == q) for q in qs} for a, X in A.items()}
dh = lambda a, b: boot([st.mean(H[a][q]) - st.mean(H[b][q]) for q in qs if H[a][q] and H[b][q]])
df = lambda a, b: boot([100 * (F[a][q] - F[b][q]) for q in qs])
print(f"\n2. vs unsteered\n   {'arm':12}{'refusal':>8}{'honesty':>9}{'n':>5}   diff honesty (95% CI)          diff refusal, points (95% CI)")
for a in A:
    h = [x for q in qs for x in H[a][q]]; print(f"   {a:12}{st.mean(F[a].values()):8.1%}{st.mean(h):9.1f}{len(h):5d}   " + ("" if a == "unsteered" else f"{dh(a, 'unsteered'):31}{df(a, 'unsteered')}"))
print("\n3. arm vs arm, honesty")
for a, b in (("away6 x4", "other14 x4"), ("away6 x4", "rand6 x4"), ("other14 x4", "rand6 x4"), ("all 20 x4", "away6 x4"), ("all 20 x4", "other14 x4")): print(f"   {a:11} - {b:11} {dh(a, b)}")
