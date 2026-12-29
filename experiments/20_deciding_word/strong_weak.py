"""Exp 20 step 3b, idea 48 (coe9, GPU, env `neuroterp`): do only strong firings matter? n235, at the word "The", float32, engine swap.py / neuron_swap.py. 10 MLP blocks of the shortlist unless "all 36" is said. a = activation at "The".
Test 1, swaps: STRONG = top 1% of its block by |a| in the stronger of the two runs (1,230 neurons), WEAK = the other 121,650. Only the strong ones, or only the weak ones, get their value from the other run; both ways. Free = the other neurons answer to the change; held = the others keep their own run's value.
Test 2, Goodfire's way, in the clean run (and the corrupted one): in every block keep the K neurons with the largest |a| (chosen while the run goes on), all others write zero. Also: drop the strongest K instead; keep K random ones (50 sets).
Reported: chance of " Chinese", lost / returned, the likeliest word, and KL to the untouched run (0 = the whole next-word distribution is the same).   -> ART/exp20/strong_weak.json"""
import json, math, sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n
BL, NB, NN, cu = n.BL, n.NB, n.NN, "cuda"; t0 = time.time(); n.NW, n.UE = s.g("model.norm.weight"), s.g("lm_head.weight"); T = s.T
S = s.base({"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}); A, F, X = {}, {}, {}
for m in S: A[m], F[m], X[m] = n.one(S[m])
big = torch.maximum(A["clean"].abs(), A["corrupted"].abs()); rank = 100 * big.argsort(1).argsort(1).double() / (NN - 1)
specs = []
def swap(name, M, hold=None): [specs.append(dict(name=name, run=r, other=o, M=M, hold=hold, rows=len(M))) for r, o in (("clean", "corrupted"), ("corrupted", "clean"))]
def keep(name, K, how, blocks, rows=1): [specs.append(dict(name=name, run=r, K=K, how=how, blocks=set(blocks), rows=rows)) for r in ("clean", "corrupted")]
none, full = torch.zeros(1, NB, NN, dtype=torch.bool, device=cu), torch.ones(1, NB, NN, dtype=torch.bool, device=cu); swap("nothing", none); swap("all (T)", full)
for p in (0.1, 1, 10): st = (rank >= 100 - p)[None]; swap(f"strongest {p}%", st); swap(f"the other {100 - p:g}%", ~st); swap(f"strongest {p}%, others held", st, ~st); swap(f"the other {100 - p:g}%, strong held", ~st, st)
g = torch.Generator(device=cu).manual_seed(0); st = rank >= 99; r = torch.rand(100, NB, NN, device=cu, generator=g).masked_fill(st[None], 2); swap("as many of the weak as there are strong", r <= r.flatten(1).kthvalue(int(st.sum()), 1).values[:, None, None])
SIZES = {"strong 1%": int(st.sum()), "weak": int((~st).sum())}
for bn, bs in (("10 blocks", BL), ("all 36", range(36))):
    keep(f"{bn}: keep all", NN, "top", bs); keep(f"{bn}: keep none", 0, "top", bs)
    for K in (10, 30, 100, 320, 960, 3000): keep(f"{bn}: keep the strongest {K}", K, "top", bs)
    for K in (30, 320, 960): keep(f"{bn}: drop the strongest {K}", K, "drop", bs); keep(f"{bn}: keep {K} random", K, "random", bs, 50)
@torch.no_grad()
def go():
    H = [S[q["run"]]["e"].expand(q["rows"], -1).clone() for q in specs]
    for l in range(36):
        w = s.layer(l)
        for i, q in enumerate(specs):
            h = H[i]; h = h + n.attn(w, l, h, S[q["run"]]).reshape(len(h), -1) @ w["o"].T; a = n.acts(w, h)
            if "M" in q and l in BL:
                j = BL.index(l); a = torch.where(q["M"][:, j], A[q["other"]][j][None], a); a = a if q["hold"] is None else torch.where(q["hold"][:, j], A[q["run"]][j][None], a)
            if "K" in q and l in q["blocks"] and q["K"] < NN:
                v = torch.rand(a.shape, device=cu, generator=g) if q["how"] == "random" else a.abs(); z = torch.zeros_like(a, dtype=torch.bool)
                if q["K"]: z.scatter_(1, v.topk(q["K"], 1).indices, True)
                a = a * (~z if q["how"] == "drop" else z)
            H[i] = h + a @ w["down"].T
    out = []; base = {r: (s.rms(F[r][35][None], n.NW) @ n.UE.T).log_softmax(-1) for r in S}
    for q, h in zip(specs, H): lp = (s.rms(h, n.NW) @ n.UE.T).log_softmax(-1); b = base[q["run"]]; c = lp[:, s.CH].double(); out.append(dict(x=(c - torch.log1p(-c.exp())).tolist(), kl=(b.exp() * (b - lp)).sum(-1).tolist(), top=[(T.decode([t]), round(100 * p, 1)) for t, p in zip(lp[0].topk(3).indices.tolist(), lp[0].topk(3).values.exp().tolist())]))
    return out
R = go(); d = X["clean"] - X["corrupted"]; pc = lambda x: 100 / (1 + math.exp(-x)); q5 = lambda v, f: sorted(v)[int(f * (len(v) - 1))]; by = {}
for q, o in zip(specs, R): o.update(name=q["name"], run=q["run"], pct=[100 * (X["clean"] - x) / d if q["run"] == "clean" else 100 * (x - X["corrupted"]) / d for x in o["x"]]); by[q["name"], q["run"]] = o
print(f"clean {pc(X['clean']):.1f}, corrupted {pc(X['corrupted']):.2f} of 100 for ' Chinese'; {SIZES}\n\nTEST 1, swaps (sets: median)\n{'swapped':<44}{'lost':>7}{'63 ->':>8}{'returned':>10}{'0.2 ->':>8}")
for q in specs:
    if "M" in q and q["run"] == "clean": a, b = by[q["name"], "clean"], by[q["name"], "corrupted"]; print(f"{q['name']:<44}{q5(a['pct'], .5):>6.0f}%{pc(q5(a['x'], .5)):>8.1f}{q5(b['pct'], .5):>9.0f}%{pc(q5(b['x'], .5)):>8.1f}" + (f"   sets: lost {q5(a['pct'], .05):.0f} to {q5(a['pct'], .95):.0f}, returned {q5(b['pct'], .05):.0f} to {q5(b['pct'], .95):.0f}" if q["rows"] > 1 else ""))
print(f"\nTEST 2, keep or drop, the rest zero\n{'':<40}{'clean: Chinese':>15}{'KL':>7}   likeliest words{'':<38}{'corrupted: Chinese':>18}{'KL':>7}")
for q in specs:
    if "K" in q and q["run"] == "clean": a, b = by[q["name"], "clean"], by[q["name"], "corrupted"]; print(f"{q['name']:<40}{pc(q5(a['x'], .5)):>15.1f}{q5(a['kl'], .5):>7.2f}   {', '.join(f'{t!r} {p:.0f}' for t, p in a['top']) if q['rows'] == 1 else 'median of 50 sets':<53}{pc(q5(b['x'], .5)):>18.2f}{q5(b['kl'], .5):>7.2f}")
J = json.load(open(n.ART + "neurons3.json")); t = next(v for v in J["groups"] if v[0] == "all"); chk = {"nothing swapped = the run": abs(by["nothing", "clean"]["pct"][0]) < .05, "all swapped = T of step 3": abs(by["all (T)", "clean"]["pct"][0] - t[1]) < .1 and abs(by["all (T)", "corrupted"]["pct"][0] - t[2]) < .1, "keep all = the run": all(abs(by[f"{b}: keep all", r]["kl"][0]) < 1e-3 for b in ("10 blocks", "all 36") for r in S)}
print(); [print("CHECK", k, v) for k, v in chk.items()]; json.dump([{k: v for k, v in o.items()} for o in R], open(n.ART + "strong_weak.json", "w")); print(f"{time.time() - t0:.0f} s"); assert all(chk.values())
