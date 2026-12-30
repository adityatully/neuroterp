"""Exp 20 step 8, after the tracing (coe9, CPU, float32): how much do the parts shared by all three circuits of n235 do together, in each of the three runs? Engine and control sets of vec_compare.py.
Usage: python three_core.py sentence|paper|own"""
import sys; sys.argv = [sys.argv[0], sys.argv[1], "paper" if sys.argv[1] == "own" else "own"]
exec(compile(open("/data/coe9/neuroterp/experiments/20_deciding_word/vec_compare.py").read().split("sh = [c for c in C if c in CO]")[0], "vec_compare", "exec"))
A3 = {c: {tuple(x) for x in json.load(open(ART + f"trace_{c}.json"))["components"]} for c in ("sentence", "paper", "own")}; allp = set.union(*A3.values()); core = sorted(set.intersection(*A3.values())); n_ = [c for c in core if c[0] == "n"]; h_ = [c for c in core if c[0] == "h"]
GR = {"own circuit": sorted(A3[CON]), "all three": core, "their neurons": n_, "their heads": h_, "own circuit without them": sorted(A3[CON] - set(core))}; cs = [ctl(core) for _ in range(40)]; g = both([join(v) for v in GR.values()] + [join(c) for c in cs] + [join([c]) for c in core])
check("own circuit as in the tracing", all(abs(g[m][0].item() - v) < .1 for m, v in zip(RUNS, me["ours_together"])))
sho = lambda i: f"{g[cl][i]:.0f} / {g[co][i]:.0f}   ' Chinese' {pc(X[cl]):.1f} -> {pc(X[cl] - g[cl][i].item() / 100 * dx):.1f},  {pc(X[co]):.2f} -> {pc(X[co] + g[co][i].item() / 100 * dx):.1f}"
for i, (k, v) in enumerate(GR.items()): print(f"{CON:<9}{k:<26}{len(v):>3} parts   {sho(i)}")
e = len(GR) + 40; print(f"{CON:<9}40 control sets for 'all three', highest {g[cl][len(GR):e].max():.0f} | {g[co][len(GR):e].max():.0f}"); [print(f"{CON:<9}{nm(c):<12} {sho(e + j)}") for j, c in enumerate(core)]
assert all(CHK.values()); print("CORE OK")
