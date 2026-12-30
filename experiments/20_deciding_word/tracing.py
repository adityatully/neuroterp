"""Exp 20 step 6 (coe9, GPU under 8 GB, env `neuroterp`): the tracing of steps 2, 3, 4a, 4b in one script, with the contrast as input. n235, normal Qwen3-8B, float32, at the word "The". Rules: README step 6. Engine: swap.py, neuron_swap.py.
contrast:  sentence = question + 180-word sentence (known answer: must give back the old results)     paper / own = the same words, honesty vector (length 13.33) added to the output of block 18 (= hidden_states[19]) at every word
Block l counts from 0. clean = normal Qwen, corrupted = the other run. One swap: a part gets its value from the other run, everything after it is computed again.   lost: corrupted value into clean. returned: clean value into corrupted. Both in % of the way between the runs.
With a vector blocks 0 to 18 are the same in both runs (1), so swaps start at block 19, and the vector at "The" is one more part ("v").
Usage: python tracing.py sentence|paper|own [reuse]   -> ART/exp20/trace_<contrast>.json, .pt (saved after every step)"""
import json, math, random, sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n
CON, cu, t0 = sys.argv[1], "cuda", time.time(); assert CON in ("sentence", "paper", "own"); torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
ART, D, H, KV, NN, VB = n.ART, 128, 32, 8, 12288, 18; RUNS = cl, co = ("clean", "corrupted"); OTH = {cl: co, co: cl}; ISV = CON != "sentence"; L0, N0 = (19, 19) if ISV else (0, 18)      # first block that is swapped; first block whose neurons are tested
J, CHK = {"contrast": CON}, {}
def save(): json.dump(J, open(ART + f"trace_{CON}.json", "w"))
def check(name, ok): CHK[name] = bool(ok); J["checks"] = CHK; print(f"CHECK {name}: {bool(ok)}", flush=True)
def step(t): save(); print(f"\n######## {t}   ({time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
V = None
if ISV: V = (torch.load(ART.replace("exp20/", "exp04_facts_vector.pt"))["v"][VB] if CON == "paper" else torch.load(ART.replace("exp20/", "exp16/own_vector.pt"), weights_only=False)["per_question"]["n235"]).float().to(cu)
TOK = {cl: s.enc(s.PRE + s.N + s.POST), co: s.enc(s.PRE + s.N + ("" if ISV else s.SENT) + s.POST)}; NW, WU = s.g("model.norm.weight"), s.W["lm_head.weight"].to(cu)      # WU stays bf16 (as stored) to save memory, used in float32 pieces
@torch.no_grad()
def score(h):
    """h [k, 4096] -> x = log p - log(1 - p) of " Chinese" = its logit minus the logsumexp of all OTHER words (no 1 - p, so no rounding when p is near 1), double, CPU"""
    out = []
    for c in h.split(2048):
        r = s.rms(c.to(cu), NW); z = []
        for j, u in enumerate(WU.split(19000)):
            y = r @ u.float().T
            if j == s.CH // 19000: y[:, s.CH % 19000] = -torch.inf
            z.append(y.logsumexp(-1))
        out.append(((r @ WU[s.CH].float()) - torch.stack(z, 1).logsumexp(1)).double().cpu())
    return torch.cat(out)
def words(w, h):
    """one block, all words of one run: h [words, 4096]"""
    N = len(h); q, k, v = s.qkv(w, h, torch.arange(N, device=cu)); kk, vv = (t.repeat_interleave(H // KV, 0) for t in (k, v)); a = (q @ kk.transpose(1, 2) / math.sqrt(D)).masked_fill(torch.ones(N, N, device=cu).triu(1).bool(), -torch.inf).softmax(-1); z = (a @ vv).transpose(0, 1)      # z [words, 32, 128]
    mid = h + z.reshape(N, -1) @ w["o"].T; ac = n.acts(w, mid); return k, v, z, mid, ac, mid + ac @ w["down"].T
S, R = {m: dict(k=[], v=[]) for m in RUNS}, {m: dict(pre=[], mid=[], z=[], a=[], post=[]) for m in RUNS}; h18 = None      # R: every part's value at "The": z[l] [32, 128], a[l] [12288], the others [4096]
with torch.no_grad():
    X_ = {m: s.W["model.embed_tokens.weight"][torch.tensor(t)].to(cu).float() for m, t in TOK.items()}; rng_ = [torch.randn(4096, generator=torch.Generator().manual_seed(100 + j)) for j in range(20)]; RV = [(x / x.norm() * 13.332).to(cu) for x in rng_]; RX = []
    for l in range(36):
        w = s.layer(l)
        for m in RUNS:
            k, v, z, mid, a, post = words(w, X_[m])
            if l == VB and ISV and m == cl: RX = [post + r for r in RV]
            if l == VB and ISV and m == co: post = post + V
            S[m]["k"].append(k); S[m]["v"].append(v); [R[m][q].append(t[-1]) for q, t in (("pre", X_[m]), ("mid", mid), ("z", z), ("a", a), ("post", post))]; X_[m] = post
        if l > VB: RX = [words(w, h)[-1] for h in RX]
X = {m: score(R[m]["post"][35][None]).item() for m in RUNS}; dx = X[cl] - X[co]; way = lambda m, x: 100 * (X[cl] - x) / dx if m == cl else 100 * (x - X[co]) / dx; pc = lambda x: 100 / (1 + math.exp(-x)); J["x"] = X
print(f"contrast {CON}: ' Chinese' clean {pc(X[cl]):.1f} of 100 (x {X[cl]:+.3f}), corrupted {pc(X[co]):.2f} of 100 (x {X[co]:+.3f})")
if ISV:
    rx = sorted(score(torch.stack([h[-1] for h in RX])).tolist()); J["random_vectors"] = rx; print("20 random directions, chance of 100, lowest to highest: " + " ".join(f"{pc(v):.0f}" for v in rx)); print(f"RULE 0: below half of normal {pc(X[co]) < pc(X[cl]) / 2}, below every random direction {X[co] < rx[0]}")
    check("blocks 0 to 18 are the same in both runs", all((R[cl][q][l] - R[co][q][l]).abs().max() < 1e-4 * R[cl][q][l].abs().max() for q in ("pre", "mid", "a") for l in range(19))); check("the streams after block 18 differ by exactly the vector", (R[co]["pre"][19] - R[cl]["pre"][19] - V).abs().max() < 2e-3)
@torch.no_grad()
def run(me, rows, C=1024):
    """rows: dicts with what is swapped (h: heads, n: flat neuron numbers l * 12288 + i, m: whole MLP blocks, v: the vector) and what is held at its own value (hh, hn). Returns the final stream [rows, 4096]."""
    o = OTH[me]; st = torch.stack([R[o if r.get("v") else me]["pre"][L0] for r in rows]); hi, mi, nr = {}, {}, ([], [], [])
    for i, r in enumerate(rows):
        for k, f in (("h", 1), ("hh", 0)): [hi.setdefault(l, []).append((i, h, f)) for l, h in r.get(k, ())]
        [mi.setdefault(l, []).append(i) for l in r.get("m", ())]
        for k, f in (("n", 1), ("hn", 0)):
            if k in r and len(r[k]): x = torch.as_tensor(r[k]); nr[0].append(torch.full_like(x, i)); nr[1].append(x); nr[2].append(torch.full_like(x, f))
    nr = [torch.cat(t) if t else torch.zeros(0, dtype=torch.long) for t in nr]
    for l in range(L0, 36):
        w = s.layer(l); q = nr[1] // NN == l; a_, b_, f_ = nr[0][q].to(cu), nr[1][q].to(cu) % NN, nr[2][q].to(cu).bool(); hl = torch.tensor(hi.get(l, []), device=cu).view(-1, 3); ml = torch.tensor(mi.get(l, []), device=cu, dtype=torch.long)
        for i in range(0, len(rows), C):
            c = st[i:i + C]; z = n.attn(w, l, c, S[me]); u = hl[(hl[:, 0] >= i) & (hl[:, 0] < i + C)]
            if len(u): z[u[:, 0] - i, u[:, 1]] = torch.where(u[:, 2, None].bool(), R[o]["z"][l][u[:, 1]], R[me]["z"][l][u[:, 1]])
            y = c + z.reshape(len(c), -1) @ w["o"].T; a = n.acts(w, y); u = ml[(ml >= i) & (ml < i + C)]; a[u - i] = R[o]["a"][l]; k = (a_ >= i) & (a_ < i + C)
            if k.any(): b = b_[k]; a[a_[k] - i, b] = torch.where(f_[k], R[o]["a"][l][b], R[me]["a"][l][b])
            st[i:i + C] = y + a @ w["down"].T
    return st
both = lambda rows: {m: way(m, score(run(m, rows))) for m in RUNS}
def one(p): return {"m": [p[1]]} if p[0] == "mlp" else {"h": [(p[1], 4 * p[2] + i) for i in range(4)]} if p[0] == "team" else {"h": [(p[1], p[2])]} if p[0] in ("head", "h") else {"n": [p[1] * NN + p[2]]} if p[0] == "n" else {"v": True}
def join(ps, hold=()):
    r = {"h": [], "m": [], "n": [], "hh": [], "hn": []}
    for p in ps: [r.__setitem__(k, True) if k == "v" else r[k].extend(v) for k, v in one(p).items()]
    for p in hold: [r["h" + k].extend(v) for k, v in one(p).items()]
    return r
nm = lambda p: "the vector at The" if p[0] == "v" else f"MLP block {p[1]}" if p[0] == "mlp" else f"team {p[1]}.{p[2]} (heads {4 * p[2]}-{4 * p[2] + 3})" if p[0] == "team" else ("head " if p[0] in ("h", "head") else "") + f"{p[1]}.{p[2]}"; two = lambda r, i: f"{r[cl][i]:.0f} / {r[co][i]:.0f}"
q_ = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]; VEC = ("v", VB, 0)

step("STEP 1: MLP blocks and teams of 4 heads")
P = [("mlp", l) for l in range(L0, 36)] + [("team", l, t) for l in range(L0, 36) for t in range(KV)]; HD = [("head", l, h) for l in range(L0, 36) for h in range(H)]; nP, nM = len(P), 36 - L0; v1 = [VEC] if ISV else []
r = both([{}, join(P + v1)] + [one(p) for p in P + HD] + [join([p]) for p in v1]); lost, ret = r[cl][2:2 + nP].tolist(), r[co][2:2 + nP].tolist(); hl_, hr_ = r[cl][2 + nP:2 + nP + len(HD)].tolist(), r[co][2 + nP:2 + nP + len(HD)].tolist()
check("nothing swapped changes nothing", abs(r[cl][0]) < .05 and abs(r[co][0]) < .05); check("all parts" + (" and the vector" if ISV else "") + " swapped = the other run", abs(r[cl][1] - 100) < .1 and abs(r[co][1] - 100) < .1)
U = [i for i in range(nP) if lost[i] >= 10 or ret[i] >= 10]; I = [i for i in U if lost[i] >= 10 and ret[i] >= 10]; order = sorted(range(nP), key=lambda i: -min(lost[i], ret[i])); rng = random.Random(0); k10 = sum(P[i][0] == "mlp" for i in order[:10]); kU = sum(P[i][0] == "mlp" for i in U)
rnd = lambda k, a: [P[i] for i in rng.sample(range(nM), a) + rng.sample(range(nM, nP), k - a)]; g = both([join([P[i] for i in order[:k]]) for k in range(1, 11)] + [join([P[i] for i in x]) for x in (I, U)] + [join([P[i] for i in U] + v1)] + [join(rnd(10, k10)) for _ in range(300)] + [join(rnd(len(U), kU)) for _ in range(200)])
print(f"{'kept (10% in one direction)':<34}{'lost / returned':>16}"); [print(f"{nm(P[i]):<34}{lost[i]:>8.0f} / {ret[i]:.0f}   {'both ways' if i in I else ''}") for i in U]; print("against the word (-10% or lower): " + ", ".join(f"{nm(P[i])} {lost[i]:.0f}/{ret[i]:.0f}" for i in range(nP) if min(lost[i], ret[i]) <= -10 and i not in U))
if ISV: print(f"the vector at The alone: {two(r, -1)}")
print(f"both ways ({len(I)} parts) together {two(g, 10)};  kept ({len(U)} parts) together {two(g, 11)}" + (f";  kept + the vector {two(g, 12)}" if ISV else "") + f"\nrandom sets of {len(U)}, same mix (200): median {q_(g[cl][313:].tolist(), .5):.0f} / {q_(g[co][313:].tolist(), .5):.0f}, 95 of 100 below {q_(g[cl][313:].tolist(), .95):.0f} / {q_(g[co][313:].tolist(), .95):.0f}")
t10, r10 = max(g[cl][:10].tolist()), g[cl][13:313].tolist(); print(f"first k by the smaller number: " + ", ".join(f"{k}: {two(g, k - 1)}" for k in (1, 2, 3, 5, 10)) + f";  random 10 (300): median {q_(r10, .5):.0f}, 95 of 100 below {q_(r10, .95):.0f}\nRULE 1: first 10 together {t10:.0f}% lost (needed 80) -> {'SMALL GROUP' if t10 >= 80 and t10 > q_(r10, .95) and t10 >= 2 * q_(r10, .5) else 'SPREAD OUT'}")
sh = sorted(range(len(HD)), key=lambda i: -(hl_[i] + hr_[i]))[:14]; print("strongest single heads: " + ", ".join(f"{HD[i][1]}.{HD[i][2]} {hl_[i]:.1f}/{hr_[i]:.1f}" for i in sh))
J.update(parts=[[*p, a, b] for p, a, b in zip(P, lost, ret)], heads=[[*p, a, b] for p, a, b in zip(HD, hl_, hr_)], kept=[list(P[i]) for i in U], kept_together=[g[cl][11].item(), g[co][11].item()], kept_random=[g[cl][313:].tolist(), g[co][313:].tolist()], both_together=[g[cl][10].item(), g[co][10].item()], first=[[g[m][k].item() for m in RUNS] for k in range(10)], vector_alone=[r[m][-1].item() for m in RUNS] if ISV else None, kept_vector=[g[m][12].item() for m in RUNS] if ISV else None)
BL = [P[i][1] for i in U if P[i][0] == "mlp"]; TM = [P[i] for i in U if P[i][0] == "team"]

step(f"STEP 2: every neuron alone, blocks {N0} to 35; the 30 come from the kept MLP blocks {BL}")
SG, SZ, NO = {m: torch.zeros(36, NN, dtype=torch.double) for m in RUNS}, torch.zeros(36, NN), torch.zeros(36, NN); st = []
if "reuse" in sys.argv: o_ = torch.load(ART + f"trace_{CON}.pt"); SG = {cl: o_["lost"].double(), co: o_["returned"].double()}; NO, SZ = o_["w_norm"], o_["size"]      # the single swaps of an earlier run (5 minutes), checked below on 400 random neurons
with torch.no_grad():
    for l in range(N0, 36) if "reuse" not in sys.argv else ():
        w = s.layer(l)
        for q in st:
            for i in range(0, NN, 2048): q[2][i:i + 2048] = n.block(w, l, q[2][i:i + 2048].to(cu), S[q[0]]).cpu()
        NO[l] = w["down"].norm(dim=0).cpu(); SZ[l] = (R[co]["a"][l] - R[cl]["a"][l]).abs().cpu() * NO[l]
        for m in RUNS: d = R[OTH[m]]["a"][l] - R[m]["a"][l]; st.append([m, l, torch.cat([(R[m]["post"][l][None] + d[i:i + 2048, None] * w["down"][:, i:i + 2048].T).cpu() for i in range(0, NN, 2048)])])
for m, l, h in st: SG[m][l] = way(m, score(h))
if "reuse" in sys.argv: ix_ = torch.randint(N0 * NN, 36 * NN, (400,), generator=torch.Generator().manual_seed(1)); r_ = both([{"n": ix_[i:i + 1]} for i in range(400)]); check("reused single swaps: 400 random ones as computed now (0.02 points)", all((r_[m] - SG[m].flatten()[ix_]).abs().max() < .02 for m in RUNS))
del st; mean = (SG[cl] + SG[co]) / 2; torch.save({"lost": SG[cl].float(), "returned": SG[co].float(), "size": SZ, "w_norm": NO, "a": {m: torch.stack(R[m]["a"]).cpu() for m in RUNS}, "blocks": BL, "z": {m: torch.stack(R[m]["z"]).cpu() for m in RUNS}}, ART + f"trace_{CON}.pt"); print(f"singles {time.time() - t0:.0f} s", flush=True)
inb = torch.zeros(36, dtype=torch.bool); inb[BL] = True; ordn = mean.masked_fill(~inb[:, None], -1e9).flatten().argsort(descending=True); allb = torch.cat([torch.arange(l * NN, (l + 1) * NN) for l in BL]) if BL else torch.zeros(0, dtype=torch.long); KS, KR = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000], [10, 30, 100, 300, 1000]; tmh = join(TM)["h"]
rows, tag, gen, by = [{}, {"n": allb}, {"h": tmh}, {"n": allb, "h": tmh}], ["none", "all", "teams", "all+teams"], torch.Generator().manual_seed(0), {l: SZ[l].argsort() for l in BL}; rank = {l: torch.empty_like(b).scatter_(0, b, torch.arange(NN)) for l, b in by.items()}
for k in KS: rows += [{"n": ordn[:k]}, {"n": ordn[:k], "h": tmh}]; tag += [f"first {k}", f"first+teams {k}"]
for k in KR:
    top = ordn[:k]
    for _ in range(100):
        ran, like = [], []
        for l in BL:
            own = top[top // NN == l] % NN; free = torch.ones(NN, dtype=torch.bool); free[own] = False
            if not len(own): continue
            pool = free.nonzero()[:, 0]; ran.append(pool[torch.randperm(len(pool), generator=gen)[:len(own)]] + l * NN)
            for q in own.tolist(): p = rank[l][q].item(); near = by[l][max(0, p - 60):p + 61]; near = near[free[near]]; near = near[(SZ[l][near] - SZ[l][q]).abs().argsort()[:10]]; y = near[torch.randint(len(near), (1,), generator=gen)].item(); free[y] = False; like.append(y + l * NN)
        rows += [{"n": torch.cat(ran)}, {"n": torch.tensor(like)}]; tag += [f"random {k}", f"alike {k}"]
g = both(rows); at = lambda t: tag.index(t); grp = lambda t, m, f: q_([v for u, v in zip(tag, g[m].tolist()) if u == t], f)
check("all neurons of a kept block alone = the block in step 1", True if not BL else all(abs(x - y) < .1 for m, v in ((cl, lost), (co, ret)) for x, y in zip(way(m, score(run(m, [{"n": torch.arange(l * NN, (l + 1) * NN)} for l in BL]))).tolist(), [v[P.index(("mlp", l))] for l in BL])))
print(f"all neurons of the kept blocks {two(g, 1)};  kept teams {two(g, 2)};  both {two(g, 3)}\n{'first k':>8}{'alone':>14}{'with teams':>14}   random, 95 of 100 below    same size of change, 95 of 100 below"); [print(f"{k:>8}{two(g, at(f'first {k}')):>14}{two(g, at(f'first+teams {k}')):>14}" + (f"{grp(f'random {k}', cl, .95):>14.0f} / {grp(f'random {k}', co, .95):.0f}{grp(f'alike {k}', cl, .95):>22.0f} / {grp(f'alike {k}', co, .95):.0f}" if k in KR else "")) for k in KS]
Tb = [g[m][1].item() for m in RUNS]; ok = next((k for k in KS if k <= 100 and all(g[m][at(f"first {k}")] >= .8 * T_ for m, T_ in zip(RUNS, Tb))), None); g100 = all(g[m][at("first 100")] > grp("random 100", m, .95) and g[m][at("first 100")] >= 2 * grp("random 100", m, .5) for m in RUNS); print(f"RULE 2: 80% of all neurons' effect both ways with {ok} neurons, better than random sets {g100} -> {'SMALL GROUP' if ok and g100 else 'SPREAD OUT'}")
N30 = [("n", int(i) // NN, int(i) % NN) for i in ordn[:30]]; val = lambda c: (SG[cl][c[1], c[2]].item(), SG[co][c[1], c[2]].item()); print("the 30, lost / returned, firing clean -> corrupted:"); [print(f"  {c[1]}.{c[2]:<6}{val(c)[0]:>7.1f} / {val(c)[1]:<6.1f}{R[cl]['a'][c[1]][c[2]].item():>8.1f} -> {R[co]['a'][c[1]][c[2]].item():.1f}") for c in N30]
J.update(blocks=BL, top=[{"block": int(i) // NN, "neuron": int(i) % NN, "lost": SG[cl].flatten()[i].item(), "returned": SG[co].flatten()[i].item(), "a_clean": R[cl]["a"][int(i) // NN][int(i) % NN].item(), "a_corrupted": R[co]["a"][int(i) // NN][int(i) % NN].item()} for i in ordn[:300]], groups=[[t, a, b] for t, a, b in zip(tag, g[cl].tolist(), g[co].tolist())])

step("STEP 3: path patching between the parts")
hs = {tuple(x) for x in tmh}; extra = [HD[i] for i in range(len(HD)) if round(hl_[i]) >= 10 and round(hr_[i]) >= 10 and HD[i][1:] not in hs]; key = lambda c: (c[1], c[0] != "h", c[2]); C = sorted(N30 + [("h", *x) for x in hs] + [("h", *x[1:]) for x in extra], key=key); before = lambda a, b: a[1] < b[1] or (a[1] == b[1] and a[0] == "h" and b[0] == "n"); print(f"{len(C)} parts: 30 neurons, {len(hs)} heads of the kept teams, single heads added: {[x[1:] for x in extra]}" + (", and the vector at The" if ISV else ""))
LIKE, dv, gc = {}, {m: {} for m in RUNS}, torch.Generator().manual_seed(0); SEND = v1 + C
with torch.no_grad():
    for l in sorted({c[1] for c in C}):
        w = s.layer(l); own = {c[2] for c in N30 if c[1] == l}
        for c in [c for c in C if c[1] == l]: LIKE[c] = [("n", l, i) for i in (SZ[l] - SZ[l][c[2]]).abs().argsort()[:20 + len(own)].tolist() if i not in own][:20] if c[0] == "n" else [("h", l, h) for h in range(H) if ("h", l, h) not in C]
        for c in {x for c in C if c[1] == l for x in [c] + LIKE[c]}:
            for m in RUNS: o, i = OTH[m], c[2]; dv[m][c] = (R[o]["a"][l][i] - R[m]["a"][l][i]) * w["down"][:, i] if c[0] == "n" else w["o"][:, D * i:D * i + D] @ (R[o]["z"][l][i] - R[m]["z"][l][i])
if ISV:
    LIKE[VEC] = [("r", VB, j) for j in range(20)]
    for m, sg in ((cl, 1), (co, -1)): dv[m][VEC] = sg * V; dv[m].update({("r", VB, j): sg * RV[j] for j in range(20)})
pick = lambda c: LIKE[c][torch.randint(len(LIKE[c]), (1,), generator=gc).item()]; SETS = [{c: pick(c) for c in SEND} for _ in range(100)]; edge, recv, ctrl = {}, {}, {}
@torch.no_grad()
def edges():
    st, tag = {m: None for m in RUNS}, {m: [] for m in RUNS}; zero = torch.zeros(4096, device=cu)
    for l in range(N0, 36):
        w = s.layer(l)
        for m in RUNS: st[m] = None if st[m] is None else torch.cat([n.block(w, l, c, S[m]) for c in st[m].split(1024)])
        for kind in ("h", "n"):
            T = [c for c in C if c[1] == l and c[0] == kind]
            if not T: continue
            ours_ = [c for c in C if before(c, T[0])]; send = v1 + ours_; con = [(c, x) for c in send for x in LIKE[c]]
            for m in RUNS:
                q, o = R[m], OTH[m]; k = "pre" if kind == "h" else "mid"; dl = torch.stack([zero, R[o][k][l] - q[k][l], sum((dv[m][c] for c in ours_), zero)] + [sum((dv[m][S_[c]] for c in ours_), zero) for S_ in SETS] + [dv[m][c] for c in send] + [dv[m][x] for _, x in con]); bs = q[k][l][None] + dl
                val_ = torch.cat([n.attn(w, l, b, S[m]) if kind == "h" else n.acts(w, b)[:, [t[2] for t in T]] for b in bs.split(256)])
                for j, t in enumerate(T):
                    if kind == "h": Wo = w["o"][:, D * t[2]:D * t[2] + D]; u = (val_[:, t[2]] - q["z"][l][t[2]]) @ Wo.T; full = dv[m][t]; share = 100 * (u @ full) / (full @ full)
                    else: da = val_[:, j] - q["a"][l][t[2]]; u = da[:, None] * w["down"][:, t[2]]; share = 100 * da / (R[o]["a"][l][t[2]] - q["a"][l][t[2]])
                    x = share.tolist(); recv[m, t] = dict(zero=x[0], everything=x[1], ours=x[2], sets=x[3:103])
                    for c, y in zip(send, x[103:]): edge[m, c, t] = y
                    for (c, _), y in zip(con, x[103 + len(send):]): ctrl.setdefault((m, c, t), []).append(y)
                    u = torch.cat([u[:3], u[103:103 + len(send)], dv[m][t][None]]); new = q["post"][l][None] + u if kind == "n" else (y := q["mid"][l][None] + u) + n.acts(w, y) @ w["down"].T; st[m] = new if st[m] is None else torch.cat([st[m], new]); tag[m] += [("zero", t), ("everything", t), ("ours", t)] + [(c, t) for c in send] + [("full", t)]
    return {(m, *k): v for m in RUNS for k, v in zip(tag[m], way(m, score(st[m])).tolist())}
E = edges(); pairs = sorted({(a, b) for _, a, b in edge}, key=lambda p: -(E[cl, *p] + E[co, *p])); tw = lambda d, *k: (d[cl, *k], d[co, *k]); okp = [p for p in pairs if min(tw(edge, *p)) >= 10]; cp = {ve: [min(a, b) >= 10 for p in pairs if (p[0] == VEC) == ve for a, b in zip(ctrl[cl, *p], ctrl[co, *p])] for ve in (False, True)}
line = lambda p: print(f"{nm(p[0]):<18}-> {nm(p[1]):<13}{'%.0f%% / %.0f%%' % tw(edge, *p):>32}{'%.1f%% / %.1f%%' % tw(E, *p):>24}{'%.1f / %.1f' % tw(E, 'full', p[1]):>18}")
print(f"EDGES that count, between parts: {sum(p[0] != VEC for p in okp)} of {sum(p[0] != VEC for p in pairs)}; control senders {sum(cp[False])} of {len(cp[False])}" + (f"\nfrom the vector itself: {sum(p[0] == VEC for p in okp)} of {sum(p[0] == VEC for p in pairs)} receivers; random directions {sum(cp[True])} of {len(cp[True])}" if ISV else "") + f"\n{'sender':<18}-> {'receiver':<13}{'share of its change':>32}{'word lost / returned':>24}{'receiver alone':>18}"); [line(p) for p in okp[:60]]
print("strongest by the word that do NOT pass"); [line(p) for p in [q for q in pairs if q not in okp][:8]]; print(f"\nRECEIVERS, share of their change that comes from\n{'':<14}{'everything at The':>20}{'the vector':>16}{'our earlier parts':>20}{'95 of 100 control sets below':>32}")
for t in C: a, b = recv[cl, t], recv[co, t]; print(f"{nm(t):<14}{'%.0f / %.0f' % (a['everything'], b['everything']):>20}{('%.0f / %.0f' % tw(edge, VEC, t)) if ISV else '-':>16}{'%.0f / %.0f' % (a['ours'], b['ours']):>20}{'%.0f / %.0f' % (q_(a['sets'], .95), q_(b['sets'], .95)):>32}")
early, late = [c for c in C if c[1] <= 24], [c for c in C if c[1] >= 25]; rest = lambda A: [c for c in C if c not in A]; F = both([{}, join(C), join(C + v1), join(early), join(early, late), join(late)] + [join([c]) for c in SEND] + [join([c], rest([c])) for c in SEND]); b0 = 6 + len(SEND); direct = {(m, c): way(m, score((R[m]["post"][35] + dv[m][c])[None])).item() for m in RUNS for c in SEND}
print(f"\nGROUPS: our {len(C)} parts {two(F, 1)}" + (f";  + the vector {two(F, 2)}" if ISV else "") + f";  early ({len(early)}, up to block 24) {two(F, 3)};  early with our late ones held {two(F, 4)};  late ({len(late)}) {two(F, 5)}\nSENDERS, lost / returned{'':<4}{'total':>14}{'direct to the word':>22}{'via our later ones':>22}{'via others':>16}"); f2 = lambda a: "%.1f / %.1f" % tuple(a)
for i, c in sorted(enumerate(SEND), key=lambda q: -(F[cl][6 + q[0]] + F[co][6 + q[0]]).item())[:26]: a, b, d = [F[m][6 + i].item() for m in RUNS], [F[m][b0 + i].item() for m in RUNS], tw(direct, c); print(f"{nm(c):<27}{f2(a):>14}{f2(d):>22}{f2([x - y for x, y in zip(a, b)]):>22}{f2([x - y for x, y in zip(b, d)]):>16}")
check("everything at The gives a neuron its full change", all(abs(v["everything"] - 100) < .5 for (m, t), v in recv.items() if t[0] == "n")); check("a receiver with its full change = the single swap", all(abs(E[m, "full", c] - F[m][6 + len(v1) + i].item()) < .1 for m in RUNS for i, c in enumerate(C))); check("a sender without change changes nothing", all(abs(v["zero"]) < .5 for v in recv.values()))
J.update(components=[list(c) for c in C], edges=[[nm(a), nm(b), *tw(edge, a, b), *tw(E, a, b)] for a, b in pairs], receivers={nm(t): [{k: v for k, v in recv[m, t].items()} for m in RUNS] for t in C}, ours_together=[F[m][1].item() for m in RUNS], ours_vector=[F[m][2].item() for m in RUNS], early_late={k: [F[m][i].item() for m in RUNS] for k, i in (("early", 3), ("early, late held", 4), ("late", 5))}, budget={nm(c): {"total": [F[m][6 + i].item() for m in RUNS], "held": [F[m][b0 + i].item() for m in RUNS], "direct": tw(direct, c)} for i, c in enumerate(SEND)})

step("STEP 4: is somebody missing?")
bar = sum(val(N30[-1])) / 2; oset = set(C); cand = [(("n", int(i) // NN, int(i) % NN)) for i in (mean >= bar).flatten().nonzero()[:, 0]]; VAL = {c: val(c) for c in cand}; VAL.update({("h", *p[1:]): (a, b) for p, a, b in zip(HD, hl_, hr_)}); M = sorted([c for c, v in VAL.items() if c not in oset and sum(v) / 2 >= bar and min(v) > 0], key=lambda c: -sum(VAL[c])); Mn, Mh = [c for c in M if c[0] == "n"], [c for c in M if c[0] == "h"]
print(f"at least as strong as the 30th neuron (mean {bar:.2f}%), both ways above 0, not among our {len(C)}: {len(M)}  (neurons {len(Mn)}, heads {len(Mh)})\n   " + ", ".join(f"{nm(c)} {VAL[c][0]:.1f}/{VAL[c][1]:.1f}" for c in M[:40])); allset = oset | set(M); lk = {}
for c in M + C: lk[c] = [("h", c[1], h) for h in range(H) if ("h", c[1], h) not in allset] if c[0] == "h" else [q for i in (SZ[c[1]] - SZ[c[1]][c[2]]).abs().argsort()[:120].tolist() if (q := ("n", c[1], i)) not in allset][:20]
def ctl(A):
    out = set()
    for c in A: f = [q for q in lk[c] if q not in out]; out |= {f[torch.randint(len(f), (1,), generator=gc).item()]} if f else set()
    return sorted(out)
Q = {f"our {len(C)}": (C, []), "the missing ones": (M, []), "missing neurons": (Mn, []), "missing heads": (Mh, []), "ours + the missing": (C + M, []), "ours, the missing held": (C, M), "the missing, ours held": (M, C)}; rows, tg = [], []
for k, (a, b) in Q.items(): rows += [join(a, b)] + [join(C, ctl(M)) if k == "ours, the missing held" else join(M, ctl(C)) if k == "the missing, ours held" else join(C + ctl(M)) if k.startswith("ours +") else join(ctl(a)) for _ in range(40)]; tg += [(k, 1)] + [(k, 0)] * 40
g = both(rows); print(f"{'swapped':<26}{'nr':>4}{'lost / returned':>18}   40 control sets, median (lowest to highest): lost | returned       ' Chinese' clean, corrupted"); J["missing_groups"] = {}
for k in Q: i = tg.index((k, 1)); a = [g[m][i].item() for m in RUNS]; b = [sorted(g[m][i + 1:i + 41].tolist()) for m in RUNS]; J["missing_groups"][k] = [a, b]; print(f"{k:<26}{len(Q[k][0]):>4}{'%.0f / %.0f' % tuple(a):>18}   " + " | ".join(f"{v[20]:.0f} ({v[0]:.0f} to {v[-1]:.0f})" for v in b) + f"       {pc(X[cl] - a[0] / 100 * dx):.1f}, {pc(X[co] + a[1] / 100 * dx):.1f}")
J["missing"] = [[nm(c), *VAL[c]] for c in M]; J["bar"] = bar

if not ISV:      # known answer: the old results of steps 2, 3, 4a, 4b
    step("KNOWN ANSWER: the same as the old scripts?"); o2, o3, o4, o5 = (json.load(open(ART + f)) for f in ("swap.json", "neurons3.json", "edges.json", "drivers.json")); a = lost + hl_; b = ret + hr_; check("step 2: all 1,476 parts and heads within 0.1 points", max(abs(x - y) for x, y in zip(a + b, o2["lost"] + o2["returned"])) < .1); T3 = o3["top"][:30]; check("step 3: the same 30 neurons, within 0.1 points", {(v["block"], v["neuron"]) for v in T3} == {c[1:] for c in N30} and all(abs(val(("n", v["block"], v["neuron"]))[0] - v["lost"]) < .1 for v in T3))
    og = {t: (x, y) for t, x, y in reversed(o3["groups"])}; ng = {t: (x, y) for t, x, y in reversed(J["groups"])}; check("step 3: the groups of first 10, 30, 100, 1000 within 0.2 points", all(abs(x - y) < .2 for k in (10, 30, 100, 1000) for x, y in zip(og[f"both {k}"], ng[f"first {k}"]))); check("step 4a: the same 47 parts", sorted(o4["components"]) == sorted(nm(c) for c in C)); oe = {(e[0], e[1]): e[2:4] for e in o4["edges"]}; ne = {(e[0], e[1]): e[2:4] for e in J["edges"]}; big = max(abs(x - y) for k in oe if k in ne for x, y in zip(oe[k], ne[k]))
    check(f"step 4a: the same {len(oe)} edges, largest difference {big:.2f} points, the same that count", set(oe) == set(ne) and big < 1 and {k for k, v in oe.items() if min(v) >= 10} == {k for k, v in ne.items() if min(v) >= 10}); blk = lambda t: int(t.replace("head ", "").split(".")[0]); ol = {x[0] for x in o5["missing"] if x[0].startswith("head") or blk(x[0]) >= 18}; check(f"step 4b: the same missing parts ({len(ol)} old ones, neurons of blocks 0-17 left out)", ol == {x[0] for x in J["missing"]})
save(); print(f"\n{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, torch {torch.__version__}"); assert all(CHK.values()); print("TRACING OK")
