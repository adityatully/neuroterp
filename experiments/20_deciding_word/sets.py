"""Exp 20 step 2: shortlist by both directions (intersection) or by either one (union)? Mark 10% as in the rule. Every list swapped together at "The", both ways, and 200 random sets with the same mix of MLP blocks and teams.   Engine swap.py.   brakes = -10% or lower in at least one direction and not in the union."""
import json, random, sys
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s
J = json.load(open(s.OUT)); P = [tuple(p) for p in J["parts"][:324]]; lo, re = J["lost"], J["returned"]; U = [i for i in range(324) if lo[i] >= 10 or re[i] >= 10]; I = [i for i in U if lo[i] >= 10 and re[i] >= 10]; N = [i for i in range(324) if min(lo[i], re[i]) <= -10 and i not in U]
sets = {"intersection": I, "union": U, "union without MLP 35": [i for i in U if P[i] != ("mlp", 35)], "only lost": [i for i in U if lo[i] >= 10], "only returned": [i for i in U if re[i] >= 10], "union + brakes": U + N}; rng = random.Random(0); rows, tag = [], []
for n, x in sets.items():
    k = sum(P[i][0] == "mlp" for i in x); rows.append([P[i] for i in x]); tag.append(n)
    if n in ("intersection", "union"): rows += [rng.sample(P[:36], k) + rng.sample(P[36:], len(x) - k) for _ in range(200)]; tag += [n + " random"] * 200
S = s.base({"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}); m = s.masks([[]] + rows); a, b = (r.tolist() for r in s.swaps(S, [("clean", "corrupted", *m), ("corrupted", "clean", *m)])); xn, xs = a[0], b[0]; pc = lambda x: 100 / (1 + 2.718281828459045 ** -x)
print("in the union:"); [print(f"  {str(P[i]):<18} lost {lo[i]:>5.0f}  returned {re[i]:>5.0f}  {'both' if i in I else 'lost only' if lo[i] >= 10 else 'returned only'}") for i in U]; print("brakes:", [(P[i], round(lo[i]), round(re[i])) for i in N])
print(f"{'swapped together':<24}{'parts':>6}   clean -> with corrupted parts      corrupted -> with clean parts")
for n, x in sets.items(): j = 1 + tag.index(n); print(f"{n:<24}{len(x):>6}   {pc(xn):.1f} -> {pc(a[j]):>5.1f}  lost {100 * (xn - a[j]) / (xn - xs):>4.0f}%        {pc(xs):.2f} -> {pc(b[j]):>5.1f}  returned {100 * (b[j] - xs) / (xn - xs):>4.0f}%")
for n in ("intersection", "union"): j = [1 + i for i, t in enumerate(tag) if t == n + " random"]; q = lambda v, f: sorted(v)[int(f * len(v))]; l = [100 * (xn - a[i]) / (xn - xs) for i in j]; r = [100 * (b[i] - xs) / (xn - xs) for i in j]; print(f"random, mix as {n:<13} lost median {q(l, .5):.0f}%, 95 of 100 below {q(l, .95):.0f}%   returned median {q(r, .5):.0f}%, 95 of 100 below {q(r, .95):.0f}%")
