"""Exp 22 step 3d part 1: the common places a second time, from the raw cells (not from the saved scores), weights written out again, plain loops, interval by the normal formula.      Usage (coe9, CPU): python -B map_count_again.py      -> prints one line per common place"""
import math, torch
torch.set_num_threads(4); d = torch.load("/data/coe9/artifacts/neuroterp/exp22/map_full.pt", weights_only=False); C, pl = d["cells"], d["places"].tolist(); nq = len(d["ids"]); val = {}
for q in range(nq):
    for m in (0, 1, 2):
        x = C[q, m].float().mean(2)      # [648, 36 blocks, 9 tokens], keys and values averaged
        mid, late = x[:, 12:24].mean(1), x[:, 24:36].mean(1); z = (2 * mid + late) / 3; s = (z[:, 8] + z[:, :8].mean(1)) / 2
        for p, v in enumerate(s.tolist()): val[q, m, p] = v
count, st = dict.fromkeys(range(648), 0), {}
for q in range(nq):
    for t in range(9):
        here = sorted(((val[q, 0, p] + val[q, 1, p]) / 2, p) for p in range(648) if pl[p][2] == t)
        for v, p in here[-10:]: count[p] += v > 0
for p in range(648): v = [(val[q, 0, p] + val[q, 1, p]) / 2 for q in range(nq)]; a = sum(v) / nq; st[p] = (a, 1.96 * math.sqrt(sum((x - a) ** 2 for x in v) / (nq - 1) / nq))
found = sorted((p for p in st if count[p] >= 20 and st[p][0] >= .01 and st[p][0] - st[p][1] > 0), key=lambda p: -st[p][0]); print(len(found), "common places")
for p in found: l, n, t = pl[p]; b, T = (sum(val[q, m, p] for q in range(nq)) / nq for m in (0, 2)); print(t + 1, "MLP" if n else "attention", l, f"{100 * st[p][0]:.1f}", count[p], f"tomatoes {100 * T:.1f}", "extra text" if b >= .005 and T / b >= .5 else "request" if b >= .005 else "?")
