"""Exp 20 step 4b (coe9, GPU): is somebody important missing? Rules: README. n235 at "The", both ways.   -> ART/exp20/drivers.json, drivers.pt
1) real single swaps: all neurons of 8 untested blocks, all heads, 2,000 neurons of blocks 0-17 chosen by the plain gradient   2) the real edge from every earlier writer into 30 neurons and 6 heads, and the exact split of the neurons' change   3) who writes the word directly"""
import json, time, torch
from flow import *
t0 = time.time(); NN = 12288; NEW = [23, 25, 27, 28, 30, 31, 32, 34]; cl, co = RUNS; silu = torch.nn.functional.silu; bar = (TOP[29]["lost"] + TOP[29]["returned"]) / 2; ours = {("n", *c) for c in N30} | {("h", *c) for c in H17}; nm = lambda c: ("head " if c[0] == "h" else "") + f"{c[1]}.{c[2]}"
dA = {m: torch.stack(R[OTH[m]]["a"]) - torch.stack(R[m]["a"]) for m in RUNS}      # [36, 12288], what a swap changes
# ---- plain gradient of the score, block by block from the end
G = {}; gw = {}
for m in RUNS:
    h = R[m]["post"][35][None].clone().requires_grad_(); gv = torch.autograd.grad(n.score(h).sum(), h)[0].float(); gw[m] = gv[0]; Ga = [None] * 36
    for l in range(35, -1, -1):
        w = s.layer(l); h = R[m]["pre"][l][None].clone().requires_grad_(); e = torch.zeros(1, NN, device=cu, requires_grad=True); y = h + n.attn(w, l, h, S[m]).reshape(1, -1) @ w["o"].T; o = y + (n.acts(w, y) + e) @ w["down"].T; gh, ge = torch.autograd.grad(o, (h, e), gv); Ga[l] = ge[0]; gv = gh
    G[m] = torch.stack(Ga)
est = {cl: -100 * G[cl] * dA[cl] / dx, co: 100 * G[co] * dA[co] / dx}; em = (est[cl] + est[co]) / 2; print(f"gradient {time.time() - t0:.0f} s", flush=True)
# ---- 1 real single swaps
early = em[:18].abs().flatten().topk(2000).indices; items, who = [], []
for m in RUNS:
    for l in NEW: items.append((m, l, "n", lambda w, m=m, l=l: dA[m][l][:, None] * w["down"].T)); who.append([("n", l, i) for i in range(NN)])
    for l in range(18):
        ix = early[early // NN == l] % NN
        if len(ix): items.append((m, l, "n", lambda w, m=m, l=l, ix=ix: dA[m][l][ix, None] * w["down"][:, ix].T)); who.append([("n", l, i) for i in ix.tolist()])
    for l in range(36): items.append((m, l, "h", lambda w, m=m, l=l: head_out(w, R[OTH[m]]["z"][l] - R[m]["z"][l]))); who.append([("h", l, h) for h in range(32)])
    for l in sorted({b for b, _ in N30}): ix = [i for b, i in N30 if b == l]; items.append((m, l, "n", lambda w, m=m, l=l, ix=ix: dA[m][l][ix, None] * w["down"][:, ix].T)); who.append([("n", l, i) for i in ix])
W1 = {m: {} for m in RUNS}
for (m, *_), names, v in zip(items, who, fly(items)): W1[m].update(zip(names, v.tolist()))
one = {c: (W1[cl][c], W1[co][c]) for c in W1[cl]}; mean = {c: sum(v) / 2 for c, v in one.items()}; print(f"single swaps {len(one)} parts, both ways, {time.time() - t0:.0f} s", flush=True)
check("the 30 neurons as in step 3 (0.1 points)", all(abs(one["n", v["block"], v["neuron"]][0] - v["lost"]) < .1 and abs(one["n", v["block"], v["neuron"]][1] - v["returned"]) < .1 for v in TOP[:30]))
ln = torch.tensor([[mean["n", l, i] for i in range(NN)] for l in NEW]); r100 = set(ln.flatten().topk(100).indices.tolist()); g100 = set(em[NEW].flatten().topk(100).indices.tolist()); print(f"plain gradient in the 8 new blocks: finds {len(r100 & g100)} of the real first 100")
miss = sorted([c for c, v in one.items() if c not in ours and mean[c] >= bar and min(v) > 0], key=lambda c: -mean[c]); print(f"\n1) MISSING: at least as strong as the 30th neuron (mean {bar:.2f}%), both ways above 0, not among the 47: {len(miss)}  (neurons {sum(c[0] == 'n' for c in miss)}, heads {sum(c[0] == 'h' for c in miss)})\n   lost / returned: " + ", ".join(f"{nm(c)} {one[c][0]:.1f}/{one[c][1]:.1f}" for c in miss[:40]))
print("   strongest AGAINST the word, new blocks: " + ", ".join(f"{nm(c)} {one[c][0]:.1f}/{one[c][1]:.1f}" for c in sorted([c for c in one if c not in ours], key=lambda c: mean[c])[:8])); print("   real top 30 of all tested neurons would hold", sum(c in ours for c in sorted([c for c in one if c[0] == "n"], key=lambda c: -mean[c])[:30]), "of our 30; per new block, sum of pushes for / against (mean): " + ", ".join(f"{l}: {ln[j][ln[j] > 0].sum():+.0f}/{ln[j][ln[j] < 0].sum():+.0f}" for j, l in enumerate(NEW)))
# ---- 2 drivers of the 30 neurons: every earlier writer
T = len(N30); rows = {k: torch.zeros(T, 4096, device=cu) for k in ("gate", "up")}
for t, (l, i) in enumerate(N30): w = s.layer(l); rows["gate"][t], rows["up"][t] = w["gate"][i] * w["n2"], w["up"][i] * w["n2"]
eps = s.cfg["rms_norm_eps"]; xm = {m: torch.stack([R[m]["mid"][l] for l, _ in N30]) for m in RUNS}; at = {m: torch.stack([R[m]["a"][l][i] for l, i in N30]) for m in RUNS}; rho = {m: ((xm[m] ** 2).mean(1) + eps).sqrt() for m in RUNS}; dot = {(m, k): (rows[k] * xm[m]).sum(1) for m in RUNS for k in rows}; ga = {m: dot[m, "gate"] / rho[m] for m in RUNS}; ua = {m: dot[m, "up"] / rho[m] for m in RUNS}
check("gate and up of the 30 give their activations", all((silu(ga[m]) * ua[m] - at[m]).abs().max() < 1e-3 * at[m].abs().max() for m in RUNS))
def edge(m, pg, pu, px, nn):      # p* [k, T]: dot products of the added vector with gate row, up row, stream; nn [k, 1]: its squared length
    r = (((xm[m] ** 2).sum(1) + 2 * px + nn) / 4096 + eps).sqrt(); return 100 * (silu((dot[m, "gate"] + pg) / r) * ((dot[m, "up"] + pu) / r) - at[m]) / (at[OTH[m]] - at[m])
kb = (1 / rho[cl] + 1 / rho[co]) / 2; sl = (silu(ga[co]) - silu(ga[cl])) / (ga[co] - ga[cl]); sb, ub = (silu(ga[cl]) + silu(ga[co])) / 2, (ua[cl] + ua[co]) / 2; DA = at[co] - at[cl]; split = lambda pg, pu: 100 * kb * (sb * pu + ub * sl * pg) / DA; xb = (xm[cl] + xm[co]) / 2; norm_row = 100 * (1 / rho[co] - 1 / rho[cl]) * (sb * (rows["up"] * xb).sum(1) + ub * sl * (rows["gate"] * xb).sum(1)) / DA
blk = torch.tensor([l for l, _ in N30], device=cu); EN = {m: torch.zeros(36, NN, T) for m in RUNS}; EH = {m: torch.zeros(36, 32, T) for m in RUNS}; SN, SH = torch.zeros(36, NN, T), torch.zeros(36, 32, T); HO = []
with torch.no_grad():
    for b in range(36):
        w = s.layer(b); ho = {m: head_out(w, R[OTH[m]]["z"][b] - R[m]["z"][b]) for m in RUNS}; HO.append(ho); pg, pu = w["down"].T @ rows["gate"].T, w["down"].T @ rows["up"].T; q = (w["down"] ** 2).sum(0)[:, None]
        for m in RUNS:
            d = dA[m][b][:, None]; EN[m][b] = (edge(m, d * pg, d * pu, d * (w["down"].T @ xm[m].T), d * d * q) * (b < blk)).cpu(); v = ho[m]; EH[m][b] = (edge(m, v @ rows["gate"].T, v @ rows["up"].T, v @ xm[m].T, (v * v).sum(1, keepdim=True)) * (b <= blk)).cpu()
        SN[b] = (split(dA[cl][b][:, None] * pg, dA[cl][b][:, None] * pu) * (b < blk)).cpu(); SH[b] = (split(ho[cl] @ rows["gate"].T, ho[cl] @ rows["up"].T) * (b <= blk)).cpu()
tot = SN.sum((0, 1)) + SH.sum((0, 1)) + norm_row.cpu(); check(f"the exact split adds up to 100% ({tot.min():.2f} to {tot.max():.2f})", (tot - 100).abs().max() < .5)
# ---- drivers of the 6 heads: every earlier writer, the head computed again
FN, FH, GR = {}, {}, {}; GRN = {}
with torch.no_grad():
    down = {}
    for l in sorted({l for l, _ in H6}):
        w = s.layer(l); hs = [h for b, h in H6 if b == l]
        for m in RUNS:
            zr = R[m]["z"][l]; full = [w["o"][:, D * h:D * h + D] @ (R[OTH[m]]["z"][l][h] - zr[h]) for h in hs]; back = [(w["o"][:, D * h:D * h + D].T @ f) / (f @ f) for h, f in zip(hs, full)]
            sh = lambda U: torch.stack([100 * ((z := n.attn(w, l, R[m]["pre"][l][None] + U, S[m]))[:, h] - zr[h]) @ k for h, k in zip(hs, back)], 1)
            for b in range(l):
                wd = s.g(f"model.layers.{b}.mlp.down_proj.weight"); d = dA[m][b]; r = torch.cat([sh((d[i:i + 2048, None] * wd[:, i:i + 2048].T)) for i in range(0, NN, 2048)]).cpu(); rh = sh(HO[b][m]).cpu()
                for j, h in enumerate(hs): FN.setdefault((m, (l, h)), torch.zeros(36, NN))[b] = r[:, j]; FH.setdefault((m, (l, h)), torch.zeros(36, 32))[b] = rh[:, j]
            on = sum((dA[m][b][i] * s.W[f"model.layers.{b}.mlp.down_proj.weight"][:, i].to(cu).float() for b, i in N30 if b < l), torch.zeros(4096, device=cu)); oh = sum((HO[b][m][h] for b, h in H17 if b < l), torch.zeros(4096, device=cu)); ah = sum((HO[b][m].sum(0) for b in range(l)), torch.zeros(4096, device=cu)); al = R[OTH[m]]["pre"][l] - R[m]["pre"][l]
            g4 = sh(torch.stack([on + oh, ah - oh, al - ah - on, al])).cpu(); [GR.__setitem__((m, ("h", l, h)), g4[:, j].tolist()) for j, h in enumerate(hs)]
        print(f"head receivers of block {l}, {time.time() - t0:.0f} s", flush=True)
    for t, (l, i) in enumerate(N30):
        w = s.layer(l)
        for m in RUNS: on = sum((dA[m][b][k] * s.W[f"model.layers.{b}.mlp.down_proj.weight"][:, k].to(cu).float() for b, k in N30 if b < l), torch.zeros(4096, device=cu)); oh = sum((HO[b][m][h] for b, h in H17 if b <= l), torch.zeros(4096, device=cu)); ah = sum(HO[b][m].sum(0) for b in range(l + 1)); al = R[OTH[m]]["mid"][l] - R[m]["mid"][l]; U = torch.stack([on + oh, ah - oh, al - ah - on, al]); GR[m, ("n", l, i)] = (100 * (n.acts(w, R[m]["mid"][l][None] + U)[:, i] - at[m][t]) / (at[OTH[m]][t] - at[m][t])).tolist()
check("everything at The gives each of the 30 its full change", all(abs(GR[m, ("n", *c)][3] - 100) < .5 for m in RUNS for c in N30))
rec = [("n", *c) for c in N30] + [("h", *c) for c in H6]; EDG = {}      # receiver -> [(sender, clean, corrupted)]
for r in rec:
    if r[0] == "n": t = N30.index(r[1:]); a = [torch.cat([EN[m][:, :, t].flatten(), EH[m][:, :, t].flatten()]) for m in RUNS]
    else: a = [torch.cat([FN[m, r[1:]].flatten(), FH[m, r[1:]].flatten()]) for m in RUNS]
    lo = torch.minimum(*a); ix = lo.topk(60).indices.tolist(); name = lambda i: ("n", i // NN, i % NN) if i < 36 * NN else ("h", (i - 36 * NN) // 32, (i - 36 * NN) % 32); EDG[r] = [(name(i), a[0][i].item(), a[1][i].item()) for i in ix]
f2 = lambda a, b: f"{a:.0f}/{b:.0f}"; print(f"\n2) DRIVERS. Share of the receiver's own change, clean/corrupted. ours = our earlier parts together; the three groups are real cuts and need not add up.\n{'receiver':<12}{'its effect':>11}{'at The':>10}{'ours':>9}{'other heads':>13}{'other neurons':>15}   drivers that count (10% both ways); * = not ours")
expl = 0
for r in rec:
    a, b = GR[cl, r], GR[co, r]; expl += min(a[0], b[0]) >= 50; ok = [e for e in EDG[r] if min(e[1:]) >= 10]; print(f"{nm(r):<12}{'%.1f/%.1f' % one[r]:>11}{f2(a[3], b[3]):>10}{f2(a[0], b[0]):>9}{f2(a[1], b[1]):>13}{f2(a[2], b[2]):>15}   " + (", ".join(("" if e[0] in ours else "*") + nm(e[0]) + " " + f2(*e[1:]) for e in ok) or "none; best " + ", ".join(("" if e[0] in ours else "*") + nm(e[0]) + " " + f2(*e[1:]) for e in EDG[r][:2])))
cnt = lambda q: sum(min(e[1:]) >= 10 for r in rec for e in EDG[r] if q(e[0])); print(f"our circuit explains (at least half, both ways) {expl} of {len(rec)}; drivers that count: from ours {cnt(lambda c: c in ours)}, from others {cnt(lambda c: c not in ours)}")
print("\nexact split of the 30 neurons' change (adds up to 100%; the same number both ways): ours | other heads | other neurons | norm | how many writers make 80% of all pushes")
for t, (l, i) in enumerate(N30):
    o = sum(SN[b, k, t].item() for b, k in N30 if b < l) + sum(SH[b, h, t].item() for b, h in H17 if b <= l); v = torch.cat([SN[:, :, t].flatten(), SH[:, :, t].flatten()]).abs().sort(descending=True).values; k80 = int((v.cumsum(0) < .8 * v.sum()).sum()) + 1; oh = sum(SH[b, h, t].item() for b, h in H17 if b <= l); print(f"  {l}.{i:<7}{o:>6.0f} |{SH[:, :, t].sum() - oh:>6.0f} |{SN[:, :, t].sum() - (o - oh):>6.0f} |{norm_row[t]:>6.0f} | {k80}")
hub = {}
for r in rec:
    for c, a, b in EDG[r]:
        if min(a, b) >= 5: hub.setdefault(c, []).append(r)
print("\nwriters that feed several receivers (at least 5% both ways): " + "; ".join(f"{'' if c in ours else '*'}{nm(c)} -> {len(v)} ({', '.join(nm(x) for x in v[:6])})" for c, v in sorted(hub.items(), key=lambda q: -len(q[1]))[:14]))
# ---- 3 the word as a receiver
with torch.no_grad():
    dn, dh = {}, {}
    for m in RUNS: sg = -1 if m == cl else 1; dn[m] = torch.stack([dA[m][b] * (s.g(f"model.layers.{b}.mlp.down_proj.weight").T @ gw[m]) for b in range(36)]) * 100 * sg / dx; dh[m] = torch.stack([HO[b][m] @ gw[m] for b in range(36)]) * 100 * sg / dx
    fst = torch.cat([(dn[cl] + dn[co]).flatten(), (dh[cl] + dh[co]).flatten()]) / 2; ix = fst.abs().topk(1500).indices.tolist(); name = lambda i: ("n", i // NN, i % NN) if i < 36 * NN else ("h", (i - 36 * NN) // 32, (i - 36 * NN) % 32); cs = [name(i) for i in ix]
    vec = lambda m, c: HO[c[1]][m][c[2]] if c[0] == "h" else dA[m][c[1]][c[2]] * s.W[f"model.layers.{c[1]}.mlp.down_proj.weight"][:, c[2]].to(cu).float()
    DIR = {m: way(m, n.score(R[m]["post"][35][None] + torch.stack([vec(m, c) for c in cs]))).tolist() for m in RUNS}; direct = {c: (DIR[cl][i], DIR[co][i]) for i, c in enumerate(cs)}
    grp = {}
    for m in RUNS: al = R[OTH[m]]["post"][35] - R[m]["post"][35]; ah = sum(HO[b][m].sum(0) for b in range(36)); on = sum(vec(m, ("n", *c)) for c in N30); oh = sum(vec(m, ("h", *c)) for c in H17); mm = sum(vec(m, c) for c in miss) if miss else 0 * al; grp[m] = way(m, n.score(R[m]["post"][35][None] + torch.stack([on + oh, ah - oh, al - ah - on, on + oh + mm, al]))).tolist()
top = sorted(direct, key=lambda c: -sum(direct[c])); print("\n3) WHO WRITES THE WORD DIRECTLY, lost/returned: ours together {}; other heads {}; other neurons {}; ours + missing {}; all {}".format(*[f2(a, b) for a, b in zip(grp[cl], grp[co])])); print("   for the word: " + ", ".join(f"{'' if c in ours else '*'}{nm(c)} {direct[c][0]:.1f}/{direct[c][1]:.1f}" for c in top[:16])); print("   against it:   " + ", ".join(f"{'' if c in ours else '*'}{nm(c)} {direct[c][0]:.1f}/{direct[c][1]:.1f}" for c in top[::-1][:10]))
print("   missing ones, direct part: " + ", ".join(f"{nm(c)} {direct.get(c, (0, 0))[0]:.1f}/{direct.get(c, (0, 0))[1]:.1f}" for c in miss[:20]))
js = lambda d: {nm(k): v for k, v in d.items()}; json.dump(dict(bar=bar, missing=[[nm(c), *one[c]] for c in miss], edges={nm(r): [[nm(c), a, b] for c, a, b in EDG[r]] for r in rec}, groups={nm(r): [GR[cl, r], GR[co, r]] for r in rec}, direct=js(direct), direct_groups=grp, heads_single={nm(c): v for c, v in one.items() if c[0] == "h"}, sample={nm(c): one[c] for c in miss[:6]}), open(ART + "drivers.json", "w")); torch.save(dict(new_blocks=NEW, mean=ln, est=em.cpu()), ART + "drivers.pt")
print(f"\n{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB\nDRIVERS OK")
