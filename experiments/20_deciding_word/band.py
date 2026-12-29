"""Exp 20 step 3c (coe9, GPU, env `neuroterp`): swap only the neurons of rank 2 to 10% by |a| (stronger run), at "The" in n235, 10 blocks, both ways. Same engine, ranks and groups as strong_weak.py; known groups again as a check; 50 random sets of the same size from the lower 90%.   -> ART/exp20/band.json"""
import json, math, sys, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n
BL, NB, NN, cu = n.BL, n.NB, n.NN, "cuda"; n.NW, n.UE = s.g("model.norm.weight"), s.g("lm_head.weight")
S = s.base({"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}); A, X = {}, {}
for m in S: A[m], _, X[m] = n.one(S[m])
big = torch.maximum(A["clean"].abs(), A["corrupted"].abs()); rank = 100 * big.argsort(1).argsort(1).double() / (NN - 1); top1, top10 = rank >= 99, rank >= 90; band = top10 & ~top1
g = torch.Generator(device=cu).manual_seed(0); r = torch.rand(50, NB, NN, device=cu, generator=g).masked_fill(top10[None], 2); rnd = r <= r.flatten(1).kthvalue(int(band.sum()), 1).values[:, None, None]
G = {"nothing": (~top1 & top1)[None], "strongest 1%": top1[None], "band 2 to 10%": band[None], "lower 90%": ~top10[None], "strongest 10%": top10[None], "other 99%": ~top1[None], "all": (top1 | ~top1)[None], "random from the lower 90%, same size": rnd}
@torch.no_grad()
def go(M, run, other):
    h = S[run]["e"].expand(len(M), -1).clone()
    for l in range(36):
        w = s.layer(l); h = h + n.attn(w, l, h, S[run]).reshape(len(h), -1) @ w["o"].T; a = n.acts(w, h)
        if l in BL: j = BL.index(l); a = torch.where(M[:, j], A[other][j][None], a)
        h = h + a @ w["down"].T
    c = (s.rms(h, n.NW) @ n.UE.T).log_softmax(-1)[:, s.CH].double(); return (c - torch.log1p(-c.exp())).tolist()
d = X["clean"] - X["corrupted"]; pc = lambda x: 100 / (1 + math.exp(-x)); med = lambda v: sorted(v)[len(v) // 2]; out = {}
print(f"{'swapped':<40}{'neurons':>9}{'lost':>7}{'63 ->':>8}{'returned':>10}{'0.2 ->':>8}")
for k, M in G.items():
    a, b = go(M, "clean", "corrupted"), go(M, "corrupted", "clean"); L, R = [100 * (X["clean"] - x) / d for x in a], [100 * (x - X["corrupted"]) / d for x in b]; out[k] = dict(x_clean=a, x_corrupted=b, lost=L, returned=R)
    print(f"{k:<40}{int(M[0].sum()):>9}{med(L):>6.0f}%{pc(med(a)):>8.1f}{med(R):>9.0f}%{pc(med(b)):>8.1f}" + (f"   sets: lost {min(L):.0f} to {max(L):.0f}, returned {min(R):.0f} to {max(R):.0f}" if len(M) > 1 else ""))
old = {(o["name"], o["run"]): o["pct"][0] for o in json.load(open(n.ART + "strong_weak.json"))}; names = {"strongest 1%": "strongest 1%", "lower 90%": "the other 90%", "strongest 10%": "strongest 10%", "other 99%": "the other 99%", "all": "all (T)", "nothing": "nothing"}
ok = all(abs(out[k]["lost"][0] - old[v, "clean"]) < .1 and abs(out[k]["returned"][0] - old[v, "corrupted"]) < .1 for k, v in names.items()); print("CHECK six known groups give the numbers of step 3b:", ok); json.dump(out, open(n.ART + "band.json", "w")); assert ok
