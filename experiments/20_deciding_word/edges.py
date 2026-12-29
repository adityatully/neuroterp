"""Exp 20 step 4a (coe9, GPU, env `neuroterp`): path patching between the 47 components at "The" (n235, normal Qwen3-8B, float32; engine swap.py / neuron_swap.py). Block l counts from 0.
Components: the 30 neurons of step 3 and 17 heads (23.0-3, 23.20-23, 26.8-11, 27.16-19, 28.3).   r = own run, o = other run (clean / corrupted, both ways).
Edge s -> t: only s's change, out_s(o) - out_s(r) [4096], is added to what t reads; all between them keeps r's value. t is computed again -> new value t'. Then t' is put into run r and everything after t reacts freely.
  share = how much of t's own change between the runs this makes (neuron: (a' - a_r) / (a_o - a_r); head: projection of the new written change on the full written change)      word = lost / returned in %, as before
Everything = t reads the whole stream of the other run at "The" (100% for a neuron by construction; less for a head, which also reads earlier words that differ between the runs).
Budget of a sender: total = all after it react; direct = nothing reacts; via ours = total - (total with our later components held at r's value); via others = the rest.
Controls: neurons of the same block with about the same written change, other heads of the same block.   -> ART/exp20/edges.json"""
import json, math, sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n
t0 = time.time(); cu, D, ART, BL = "cuda", 128, n.ART, n.BL; n.NW, n.UE = s.g("model.norm.weight"), s.g("lm_head.weight"); RUNS = ("clean", "corrupted"); OTH = dict(zip(RUNS, RUNS[::-1]))
key = lambda c: (c[1], c[0] == "n", c[2]); before = lambda a, b: a[1] < b[1] or (a[1] == b[1] and a[0] == "h" and b[0] == "n"); nm = lambda c: ("head " if c[0] == "h" else "") + f"{c[1]}.{c[2]}"
top = json.load(open(ART + "neurons3.json"))["top"]; C = sorted([("n", v["block"], v["neuron"]) for v in top[:30]] + [("h", l, h) for l, hs in ((23, (0, 1, 2, 3, 20, 21, 22, 23)), (26, (8, 9, 10, 11)), (27, (16, 17, 18, 19)), (28, (3,))) for h in hs], key=key); assert len(set(C)) == 47
S = s.base({"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}); R = {m: dict(pre=[], mid=[], z=[], a=[], post=[]) for m in RUNS}; WN = {}; dv = {m: {} for m in RUNS}; g = torch.Generator().manual_seed(0); LIKE = {}
with torch.no_grad():
    st = {m: S[m]["e"][None] for m in RUNS}
    for l in range(36):
        w = s.layer(l)
        for m in RUNS: h, q = st[m], R[m]; z = n.attn(w, l, h, S[m]); mid = h + z.reshape(1, -1) @ w["o"].T; a = n.acts(w, mid); st[m] = mid + a @ w["down"].T; [q[k].append(v[0]) for k, v in (("pre", h), ("mid", mid), ("z", z), ("a", a), ("post", st[m]))]
        here = [c for c in C if c[1] == l]
        if not here: continue
        size = ((R["clean"]["a"][l] - R["corrupted"]["a"][l]).abs() * w["down"].norm(dim=0)).cpu(); own = {c[2] for c in here if c[0] == "n"}
        for c in here:      # 20 unused neurons with the closest written change; or all other heads of the block
            LIKE[c] = [("n", l, i) for i in (size - size[c[2]]).abs().argsort()[:20 + len(own)].tolist() if i not in own][:20] if c[0] == "n" else [("h", l, h) for h in range(32) if ("h", l, h) not in C]
        for c in {x for c in here for x in [c] + LIKE[c]}:
            for m in RUNS: o = OTH[m]; i = c[2]; dv[m][c] = (R[o]["a"][l][i] - R[m]["a"][l][i]) * w["down"][:, i] if c[0] == "n" else w["o"][:, D * i:D * i + D] @ (R[o]["z"][l][i] - R[m]["z"][l][i])
X = {m: n.score(R[m]["post"][35][None]).item() for m in RUNS}; dx = X["clean"] - X["corrupted"]; way = lambda m, x: (100 * (X["clean"] - x) / dx if m == "clean" else 100 * (x - X["corrupted"]) / dx)
pick = lambda c: LIKE[c][torch.randint(len(LIKE[c]), (1,), generator=g).item()]; SETS = [{c: pick(c) for c in C} for _ in range(100)]
edge, recv, ctrl = {}, {}, {}      # edge[(m, s, t)] = share; recv[(m, t)] = everything, ours, sets; ctrl[(m, s, t)] = shares of the control senders
@torch.no_grad()
def edges():
    st, tag = {m: None for m in RUNS}, {m: [] for m in RUNS}
    for l in range(18, 36):
        w = s.layer(l)
        for m in RUNS: st[m] = None if st[m] is None else n.block(w, l, st[m], S[m])
        for kind in ("h", "n"):
            T = [c for c in C if c[1] == l and c[0] == kind]
            if not T: continue
            send = [c for c in C if before(c, T[0])]; con = [(c, x) for c in send for x in LIKE[c]]
            for m in RUNS:
                q, o = R[m], OTH[m]; k = "pre" if kind == "h" else "mid"; zero = torch.zeros(4096, device=cu)
                dl = torch.stack([zero, R[o][k][l] - q[k][l], sum((dv[m][c] for c in send), zero)] + [sum((dv[m][S_[c]] for c in send), zero) for S_ in SETS] + [dv[m][c] for c in send] + [dv[m][x] for _, x in con]); base = q[k][l][None] + dl
                val = torch.cat([n.attn(w, l, b, S[m]) if kind == "h" else n.acts(w, b)[:, [t[2] for t in T]] for b in base.split(256)])
                for j, t in enumerate(T):
                    if kind == "h": Wo = w["o"][:, D * t[2]:D * t[2] + D]; u = (val[:, t[2]] - q["z"][l][t[2]]) @ Wo.T; full = dv[m][t]; share = 100 * (u @ full) / (full @ full)
                    else: da = val[:, j] - q["a"][l][t[2]]; u = da[:, None] * w["down"][:, t[2]]; share = 100 * da / (R[o]["a"][l][t[2]] - q["a"][l][t[2]])
                    sh = share.tolist(); recv[m, t] = dict(zero=sh[0], everything=sh[1], ours=sh[2], sets=sh[3:103])
                    for c, v in zip(send, sh[103:]): edge[m, c, t] = v
                    for (c, x), v in zip(con, sh[103 + len(send):]): ctrl.setdefault((m, c, t), []).append(v)
                    u = torch.cat([u[:3], u[103:103 + len(send)], dv[m][t][None]]); new = q["post"][l][None] + u if kind == "n" else (y := q["mid"][l][None] + u) + n.acts(w, y) @ w["down"].T
                    st[m] = new if st[m] is None else torch.cat([st[m], new]); tag[m] += [("zero", t), ("everything", t), ("ours", t)] + [(c, t) for c in send] + [("full", t)]
    return {(m, *k): way(m, v) for m in RUNS for k, v in zip(tag[m], n.score(st[m]).tolist())}
@torch.no_grad()
def run(jobs):
    """jobs = [(swapped components, held components)]; all later parts react, the held ones keep r's value"""
    st = {m: R[m]["pre"][18].expand(len(jobs), -1).clone() for m in RUNS}; at = {}
    for r, (sw, ho) in enumerate(jobs): [at.setdefault((k, c[0], c[1]), []).append((r, c[2])) for k, cs in (("s", sw), ("h", ho)) for c in cs]
    for l in range(18, 36):
        w = s.layer(l)
        for m in RUNS:
            def put(v, kind, name):
                for k, src in (("h", m), ("s", OTH[m])):
                    if (k, kind, l) in at: r, i = torch.tensor(at[k, kind, l], device=cu).T; v[r, i] = R[src][name][l][i]
                return v
            h = st[m]; h = h + put(n.attn(w, l, h, S[m]), "h", "z").reshape(len(h), -1) @ w["o"].T; st[m] = h + put(n.acts(w, h), "n", "a") @ w["down"].T
    return {m: [way(m, x) for x in n.score(st[m]).tolist()] for m in RUNS}
E = edges(); print(f"edges done {time.time() - t0:.0f} s", flush=True); early, late = [c for c in C if c[1] <= 24], [c for c in C if c[1] >= 26]; rest = lambda A: [c for c in C if c not in A]
hold = [[S_[c] for c in late] for S_ in SETS]; swapc = [[S_[c] for c in early] for S_ in SETS]
jobs = [([c], []) for c in C] + [([c], rest([c])) for c in C] + [([], []), (C, []), (early, []), (early, late), (late, [])] + [(early, h) for h in hold] + [(x, []) for x in swapc]; J = run(jobs)
direct = {(m, c): way(m, n.score((R[m]["post"][35] + dv[m][c])[None]).item()) for m in RUNS for c in C}; dsum = lambda A: [way(m, n.score((R[m]["post"][35] + sum(dv[m][c] for c in A))[None]).item()) for m in RUNS]
pairs = sorted({(a, b) for _, a, b in edge}, key=lambda p: -(E["clean", *p] + E["corrupted", *p])); cl, co = RUNS; two = lambda d, *k: (d[cl, *k], d[co, *k]); ok = [p for p in pairs if min(two(edge, *p)) >= 10]
cp = [min(a, b) >= 10 for p in pairs for a, b in zip(ctrl[cl, *p], ctrl[co, *p])]; med = lambda v: sorted(v)[len(v) // 2]; p95 = lambda v: sorted(v)[94]
print(f"clean {100 / (1 + math.exp(-X[cl])):.1f}, corrupted {100 / (1 + math.exp(-X[co])):.2f} of 100; possible edges {len(pairs)}\n\nEDGES that count (sender alone makes at least 10% of the receiver's change, both ways): {len(ok)} of {len(pairs)}; control senders: {sum(cp)} of {len(cp)} ({100 * sum(cp) / len(cp):.1f}%)")
print(f"{'sender':<13}-> {'receiver':<13}{'share of the change, clean / corrupted':>40}{'word lost / returned':>24}{'receiver alone':>18}")
line = lambda p: print(f"{nm(p[0]):<13}-> {nm(p[1]):<13}{'%.0f%% / %.0f%%' % two(edge, *p):>40}{'%.1f%% / %.1f%%' % two(E, *p):>24}{'%.1f / %.1f' % two(E, 'full', p[1]):>18}")
for p in ok[:45]: line(p)
print("\nstrongest edges by the word that do NOT pass the 10% rule"); [line(p) for p in [q for q in pairs if q not in ok][:8]]; print("strongest edges AGAINST the word"); [line(p) for p in pairs[::-1][:10]]
print(f"\nRECEIVERS: how much of their change comes from ...\n{'':<14}{'everything at The':>20}{'all our earlier ones':>23}{'100 control sets: median, 95th':>40}{'nr':>5}")
for t in C:
    a, b = recv[cl, t], recv[co, t]; k = sum(before(c, t) for c in C)
    if k: print(f"{nm(t):<14}{'%.0f / %.0f' % (a['everything'], b['everything']):>20}{'%.0f / %.0f' % (a['ours'], b['ours']):>23}{'%.0f, %.0f / %.0f, %.0f' % (med(a['sets']), p95(a['sets']), med(b['sets']), p95(b['sets'])):>40}{k:>5}")
print(f"\nSENDERS, lost / returned: total = direct to the word + via our later ones + via others\n{'':<14}{'total':>16}{'direct':>16}{'via ours':>16}{'via others':>16}"); nC = len(C); bud = {}
for i, c in sorted(enumerate(C), key=lambda q: -(J[cl][q[0]] + J[co][q[0]])): t = [J[m][i] for m in RUNS]; hh = [J[m][nC + i] for m in RUNS]; d = two(direct, c); bud[nm(c)] = dict(total=t, held=hh, direct=d); f = lambda v: "%.1f / %.1f" % tuple(v); print(f"{nm(c):<14}{f(t):>16}{f(d):>16}{f([x - y for x, y in zip(t, hh)]):>16}{f([x - y for x, y in zip(hh, d)]):>16}")
G = 2 * nC; f = lambda i: "%.0f / %.0f" % (J[cl][i], J[co][i]); cs = lambda a: ", ".join("median %.0f (5th to 95th: %.0f to %.0f)" % (med(v := J[m][a:a + 100]), sorted(v)[5], sorted(v)[94]) for m in RUNS)
print(f"\nGROUPS, lost / returned\nall 47 {f(G + 1)};  only their direct writing {'%.0f / %.0f' % tuple(dsum(C))}\nearly ({len(early)}, blocks 18-24) {f(G + 2)};  early with our late ones held {f(G + 3)};  only their direct writing {'%.0f / %.0f' % tuple(dsum(early))}\nlate ({len(late)}, blocks 26-35) {f(G + 4)};  only their direct writing {'%.0f / %.0f' % tuple(dsum(late))}\nearly with 21 control parts held (100 sets): {cs(G + 5)}\n26 control parts swapped instead of early (100 sets): {cs(G + 105)}")
L3 = {("n", v["block"], v["neuron"]): (v["lost"], v["returned"]) for v in top[:30]}; one = {c: [J[m][i] for m in RUNS] for i, c in enumerate(C)}
chk = {"a sender that changes nothing changes nothing": all(abs(v["zero"]) < .5 for v in recv.values()) and all(abs(E[m, "zero", t]) < .05 for m in RUNS for t in C), "everything at The gives a neuron its full change": all(abs(v["everything"] - 100) < .5 for (m, t), v in recv.items() if t[0] == "n"), "single neurons as in step 3": all(abs(one[c][k] - L3[c][k]) < .1 for c in L3 for k in (0, 1)), "receiver with its full change = the single swap": all(abs(E[m, "full", c] - one[c][k]) < .1 for c in C for k, m in enumerate(RUNS)), "nothing swapped changes nothing": abs(J[cl][G]) < .05 and abs(J[co][G]) < .05}
print(); [print("CHECK", k, v) for k, v in chk.items()]
json.dump({"components": [nm(c) for c in C], "x": X, "edges": [[nm(a), nm(b), *two(edge, a, b), *two(E, a, b)] for a, b in pairs], "receivers": {nm(t): [recv[cl, t], recv[co, t]] for t in C}, "receiver_word": {nm(t): {k: two(E, k, t) for k in ("everything", "ours", "full")} for t in C}, "budget": bud, "groups": {"all47": f(G + 1), "early": f(G + 2), "early_late_held": f(G + 3), "late": f(G + 4)}, "control_pass": [sum(cp), len(cp)], "checks": chk}, open(ART + "edges.json", "w")); print(f"{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); assert all(chk.values()); print("EDGES OK")
