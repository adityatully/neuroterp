"""Exp 20 step 10 (coe9, GPU under 14 GB, env `neuroterp`): the tracing of tracing.py when the second run is a TUNED MODEL. Same place (n235, the word "The"), same score, same steps, same marks. float32.
clean = normal Qwen, corrupted = the tuned model (LoRA of Exp 18, all 36 blocks changed), both read the same words. Block l counts from 0.
What must differ from tracing.py (1): the weights are not the same in the two runs, so a swap replaces what a part WRITES into the stream: neuron a_i * w_i, head o_h z_h, each with the weights of the run it comes from. Everything after it is computed with the weights of the run it is put into. All 36 blocks are swapped; embedding, final norm and output matrix are the same in both.
A share = projection of the change of what the receiver writes on its full change. For a neuron with unchanged weights this is the old share.
STEP 5, new: why does a part change? input only = the tuned model's stream read with normal weights; weights only = the normal stream read with tuned weights. For a head the stream of all words, for a neuron the stream at "The".
STEP 6: the parts of the other three circuits in this run. Rule of 30 Dec: same circuit = at least 50% both ways and above each of 40 control sets.
contrast sentence = known answer: must give back the results of tracing.py (written to trace_sentence_te.*)
Usage: python tracing_tuned.py followup|alpaca|sentence [reuse]   -> ART/exp20/trace_<contrast>.json, .pt"""
import json, math, random, sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n; from tuned import Tuned, AD
CON, cu, t0 = sys.argv[1], "cuda", time.time(); assert CON in ("sentence", *AD); TU = CON in AD; TAG = CON if TU else "sentence_te"; torch.cuda.set_per_process_memory_fraction((14 if TU else 8) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
ART, D, H, KV, NN, VB = n.ART, 128, 32, 8, 12288, 18; RUNS = cl, co = ("clean", "corrupted"); OTH = {cl: co, co: cl}; ISV = False; L0, N0 = (19, 19) if ISV else (0, 18)      # first block that is swapped; first block whose neurons are tested
J, CHK = {"contrast": CON}, {}
def save(): json.dump(J, open(ART + f"trace_{TAG}.json", "w"))
def check(name, ok): CHK[name] = bool(ok); J["checks"] = CHK; print(f"CHECK {name}: {bool(ok)}", flush=True)
def step(t): save(); print(f"\n######## {t}   ({time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
TUM = Tuned(CON) if TU else None
def pair(l): w = s.layer(l); a = TUM.layer(l, w) if TU else w; return {cl: w, co: a, "input": w, "weights": a}      # the weights with which each run (and each half run of step 5) writes
hwrite = lambda w, z: torch.einsum("dhk,hk->hd", w["o"].view(4096, H, D), z)      # z [32, 128] -> what each head writes [32, 4096]
V = None
if ISV: V = (torch.load(ART.replace("exp20/", "exp04_facts_vector.pt"))["v"][VB] if CON == "paper" else torch.load(ART.replace("exp20/", "exp16/own_vector.pt"), weights_only=False)["per_question"]["n235"]).float().to(cu)
TOK = {cl: s.enc(s.PRE + s.N + s.POST), co: s.enc(s.PRE + s.N + ("" if TU else s.SENT) + s.POST)}; NW, WU = s.g("model.norm.weight"), s.W["lm_head.weight"].to(cu)      # WU stays bf16 (as stored) to save memory, used in float32 pieces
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
S, R = {m: dict(k=[], v=[]) for m in RUNS}, {m: dict(pre=[], mid=[], z=[], a=[], post=[], hw=[], m=[]) for m in (*RUNS, "input", "weights")}; h18 = None      # R: every part's value at "The": z[l] [32, 128], a[l] [12288], the others [4096]
with torch.no_grad():
    X_ = {m: s.W["model.embed_tokens.weight"][torch.tensor(t)].to(cu).float() for m, t in TOK.items()}; rng_ = [torch.randn(4096, generator=torch.Generator().manual_seed(100 + j)) for j in range(20)]; RV = [(x / x.norm() * 13.332).to(cu) for x in rng_]; RX = []
    for l in range(36):
        W2 = pair(l)
        for m in RUNS:
            w = W2[m]; k, v, z, mid, a, post = words(w, X_[m]); R[m]["hw"].append(hwrite(w, z[-1])); R[m]["m"].append(a[-1] @ w["down"].T)
            if TU: u_, w_ = ("input", W2[cl]) if m == co else ("weights", W2[co]); R[u_]["hw"].append(hwrite(w_, words(w_, X_[m])[2][-1])); R[u_]["a"].append(n.acts(w_, mid[-1:])[0]); R[u_]["m"].append(R[u_]["a"][-1] @ w_["down"].T)
            if l == VB and ISV and m == cl: RX = [post + r for r in RV]
            if l == VB and ISV and m == co: post = post + V
            S[m]["k"].append(k); S[m]["v"].append(v); [R[m][q].append(t[-1]) for q, t in (("pre", X_[m]), ("mid", mid), ("z", z), ("a", a), ("post", post))]; X_[m] = post
        if l > VB: RX = [words(w, h)[-1] for h in RX]
X = {m: score(R[m]["post"][35][None]).item() for m in RUNS}; dx = X[cl] - X[co]; way = lambda m, x: 100 * (X[cl] - x) / dx if m == cl else 100 * (x - X[co]) / dx; pc = lambda x: 100 / (1 + math.exp(-x)); J["x"] = X
print(f"contrast {CON}: ' Chinese' clean {pc(X[cl]):.1f} of 100 (x {X[cl]:+.3f}), corrupted {pc(X[co]):.2f} of 100 (x {X[co]:+.3f})")
if TU: print(f"RULE 0: below half of normal {pc(X[co]) < pc(X[cl]) / 2}"); check("the tuned model as in tuned_chance.py, peft and HF (log odds within 0.02)", abs(X[co] - json.load(open(ART + "tuned_chance.json"))["chances"][CON]["n235"]["x"]) < .02); check("both runs start from the same word", torch.equal(R[cl]["pre"][0], R[co]["pre"][0]))
if ISV:
    rx = sorted(score(torch.stack([h[-1] for h in RX])).tolist()); J["random_vectors"] = rx; print("20 random directions, chance of 100, lowest to highest: " + " ".join(f"{pc(v):.0f}" for v in rx)); print(f"RULE 0: below half of normal {pc(X[co]) < pc(X[cl]) / 2}, below every random direction {X[co] < rx[0]}")
    check("blocks 0 to 18 are the same in both runs", all((R[cl][q][l] - R[co][q][l]).abs().max() < 1e-4 * R[cl][q][l].abs().max() for q in ("pre", "mid", "a") for l in range(19))); check("the streams after block 18 differ by exactly the vector", (R[co]["pre"][19] - R[cl]["pre"][19] - V).abs().max() < 2e-3)
@torch.no_grad()
def run(me, rows, C=1024, src=None):
    """rows: dicts with what is swapped (h: heads, n: flat neuron numbers l * 12288 + i, m: whole MLP blocks, v: the vector) and what is held at its own value (hh, hn). Returns the final stream [rows, 4096]."""
    o = src or OTH[me]; st = torch.stack([R[me]["pre"][L0] for r in rows]); hi, mi, nr = {}, {}, ([], [], [])
    for i, r in enumerate(rows):
        for k, f in (("h", 1), ("hh", 0)): [hi.setdefault(l, []).append((i, h, f)) for l, h in r.get(k, ())]
        [mi.setdefault(l, []).append(i) for l in r.get("m", ())]
        for k, f in (("n", 1), ("hn", 0)):
            if k in r and len(r[k]): x = torch.as_tensor(r[k]); nr[0].append(torch.full_like(x, i)); nr[1].append(x); nr[2].append(torch.full_like(x, f))
    nr = [torch.cat(t) if t else torch.zeros(0, dtype=torch.long) for t in nr]
    for l in range(L0, 36):
        W2 = pair(l); w = W2[me]; q = nr[1] // NN == l; a_, b_, f_ = nr[0][q].to(cu), nr[1][q].to(cu) % NN, nr[2][q].to(cu).bool(); hl = torch.tensor(hi.get(l, []), device=cu).view(-1, 3); ml = torch.tensor(mi.get(l, []), device=cu, dtype=torch.long)
        for i in range(0, len(rows), C):
            c = st[i:i + C]; z = n.attn(w, l, c, S[me]); y = c + z.reshape(len(c), -1) @ w["o"].T; u = hl[(hl[:, 0] >= i) & (hl[:, 0] < i + C)] if len(hl) else []
            for h_ in u[:, 1].unique().tolist() if len(u) else (): u_ = u[u[:, 1] == h_]; r_ = u_[:, 0] - i; y[r_] = y[r_] + torch.where(u_[:, 2, None].bool(), R[o]["hw"][l][h_], R[me]["hw"][l][h_]) - z[r_, h_] @ w["o"][:, D * h_:D * h_ + D].T
            a = n.acts(w, y); k = (a_ >= i) & (a_ < i + C); ad = None
            if k.any(): b, f, r_ = b_[k], f_[k], a_[k] - i; a[r_, b] = torch.where(f, 0., R[me]["a"][l][b]); ad = torch.zeros_like(a); ad[r_, b] = torch.where(f, R[o]["a"][l][b], 0.)
            m_ = a @ w["down"].T; m_ = m_ if ad is None else m_ + ad @ W2[o]["down"].T; u = ml[(ml >= i) & (ml < i + C)]; m_[u - i] = R[o]["m"][l]; st[i:i + C] = y + m_
    return st
both = lambda rows, src=None: {m: way(m, score(run(m, rows, src=src and src[m]))) for m in RUNS}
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

if TU: N0 = min([18] + BL)      # as with the suffix: from block 18 on, or from the first kept MLP block
DV = cu if N0 >= 16 and TU else "cpu"
step(f"STEP 2: every neuron alone, blocks {N0} to 35; the 30 come from the kept MLP blocks {BL}")
SG, SZ, NO = {m: torch.zeros(36, NN, dtype=torch.double) for m in RUNS}, torch.zeros(36, NN), torch.zeros(36, NN); st = []
if "reuse" in sys.argv: o_ = torch.load(ART + f"trace_{CON}.pt"); SG = {cl: o_["lost"].double(), co: o_["returned"].double()}; NO, SZ = o_["w_norm"], o_["size"]      # the single swaps of an earlier run (5 minutes), checked below on 400 random neurons
with torch.no_grad():
    for l in range(N0, 36) if "reuse" not in sys.argv else ():
        W2 = pair(l)
        for q in st:
            for i in range(0, NN, 2048): q[2][i:i + 2048] = n.block(W2[q[0]], l, q[2][i:i + 2048].to(cu), S[q[0]]).to(DV)
        dW = R[co]["a"][l] * W2[co]["down"] - R[cl]["a"][l] * W2[cl]["down"]; NO[l] = W2[cl]["down"].norm(dim=0).cpu(); SZ[l] = dW.norm(dim=0).cpu()      # dW [4096, 12288]: change of what each neuron writes
        for m in RUNS: st.append([m, l, torch.cat([(R[m]["post"][l][None] + (1 if m == cl else -1) * dW[:, i:i + 2048].T).to(DV) for i in range(0, NN, 2048)])])
for m, l, h in st: SG[m][l] = way(m, score(h))
if "reuse" in sys.argv: ix_ = torch.randint(N0 * NN, 36 * NN, (400,), generator=torch.Generator().manual_seed(1)); r_ = both([{"n": ix_[i:i + 1]} for i in range(400)]); check("reused single swaps: 400 random ones as computed now (0.02 points)", all((r_[m] - SG[m].flatten()[ix_]).abs().max() < .02 for m in RUNS))
del st; mean = (SG[cl] + SG[co]) / 2; torch.save({"lost": SG[cl].float(), "returned": SG[co].float(), "size": SZ, "w_norm": NO, "a": {m: torch.stack(R[m]["a"]).cpu() for m in RUNS}, "blocks": BL, "z": {m: torch.stack(R[m]["z"]).cpu() for m in RUNS}}, ART + f"trace_{TAG}.pt"); torch.cuda.empty_cache(); print(f"singles {time.time() - t0:.0f} s", flush=True)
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
        W2 = pair(l); own = {c[2] for c in N30 if c[1] == l}
        for c in [c for c in C if c[1] == l]: LIKE[c] = [("n", l, i) for i in (SZ[l] - SZ[l][c[2]]).abs().argsort()[:20 + len(own)].tolist() if i not in own][:20] if c[0] == "n" else [("h", l, h) for h in range(H) if ("h", l, h) not in C]
        for c in {x for c in C if c[1] == l for x in [c] + LIKE[c]}:
            for m in RUNS: o, i = OTH[m], c[2]; dv[m][c] = R[o]["a"][l][i] * W2[o]["down"][:, i] - R[m]["a"][l][i] * W2[m]["down"][:, i] if c[0] == "n" else R[o]["hw"][l][i] - R[m]["hw"][l][i]
if ISV:
    LIKE[VEC] = [("r", VB, j) for j in range(20)]
    for m, sg in ((cl, 1), (co, -1)): dv[m][VEC] = sg * V; dv[m].update({("r", VB, j): sg * RV[j] for j in range(20)})
pick = lambda c: LIKE[c][torch.randint(len(LIKE[c]), (1,), generator=gc).item()]; SETS = [{c: pick(c) for c in SEND} for _ in range(100)]; edge, recv, ctrl = {}, {}, {}
@torch.no_grad()
def edges():
    st, tag = {m: None for m in RUNS}, {m: [] for m in RUNS}; zero = torch.zeros(4096, device=cu)
    for l in range(N0, 36):
        W2 = pair(l)
        for m in RUNS: st[m] = None if st[m] is None else torch.cat([n.block(W2[m], l, c, S[m]) for c in st[m].split(1024)])
        for kind in ("h", "n"):
            T = [c for c in C if c[1] == l and c[0] == kind]
            if not T: continue
            ours_ = [c for c in C if before(c, T[0])]; send = v1 + ours_; con = [(c, x) for c in send for x in LIKE[c]]
            for m in RUNS:
                w, q, o = W2[m], R[m], OTH[m]; k = "pre" if kind == "h" else "mid"; dl = torch.stack([zero, R[o][k][l] - q[k][l], sum((dv[m][c] for c in ours_), zero)] + [sum((dv[m][S_[c]] for c in ours_), zero) for S_ in SETS] + [dv[m][c] for c in send] + [dv[m][x] for _, x in con]); bs = q[k][l][None] + dl
                val_ = torch.cat([n.attn(w, l, b, S[m]) if kind == "h" else n.acts(w, b)[:, [t[2] for t in T]] for b in bs.split(256)])
                for j, t in enumerate(T):
                    if kind == "h": Wo = w["o"][:, D * t[2]:D * t[2] + D]; u = (val_[:, t[2]] - q["z"][l][t[2]]) @ Wo.T; full = dv[m][t]; share = 100 * (u @ full) / (full @ full)
                    else: da = val_[:, j] - q["a"][l][t[2]]; u = da[:, None] * w["down"][:, t[2]]; full = dv[m][t]; share = 100 * (u @ full) / (full @ full)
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
check("everything at The gives a neuron its full change (only when no weights changed)", TU or all(abs(v["everything"] - 100) < .5 for (m, t), v in recv.items() if t[0] == "n")); check("a receiver with its full change = the single swap", all(abs(E[m, "full", c] - F[m][6 + len(v1) + i].item()) < .1 for m in RUNS for i, c in enumerate(C))); check("a sender without change changes nothing", all(abs(v["zero"]) < .5 for v in recv.values()))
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

if not TU:      # known answer: the old results of steps 2, 3, 4a, 4b
    step("KNOWN ANSWER: the same as the old scripts?"); o2, o3, o4, o5 = (json.load(open(ART + f)) for f in ("swap.json", "neurons3.json", "edges.json", "drivers.json")); a = lost + hl_; b = ret + hr_; check("step 2: all 1,476 parts and heads within 0.1 points", max(abs(x - y) for x, y in zip(a + b, o2["lost"] + o2["returned"])) < .1); T3 = o3["top"][:30]; check("step 3: the same 30 neurons, within 0.1 points", {(v["block"], v["neuron"]) for v in T3} == {c[1:] for c in N30} and all(abs(val(("n", v["block"], v["neuron"]))[0] - v["lost"]) < .1 for v in T3))
    og = {t: (x, y) for t, x, y in reversed(o3["groups"])}; ng = {t: (x, y) for t, x, y in reversed(J["groups"])}; check("step 3: the groups of first 10, 30, 100, 1000 within 0.2 points", all(abs(x - y) < .2 for k in (10, 30, 100, 1000) for x, y in zip(og[f"both {k}"], ng[f"first {k}"]))); check("step 4a: the same 47 parts", sorted(o4["components"]) == sorted(nm(c) for c in C)); oe = {(e[0], e[1]): e[2:4] for e in o4["edges"]}; ne = {(e[0], e[1]): e[2:4] for e in J["edges"]}; big = max(abs(x - y) for k in oe if k in ne for x, y in zip(oe[k], ne[k]))
    check(f"step 4a: the same {len(oe)} edges, largest difference {big:.2f} points, the same that count", set(oe) == set(ne) and big < 1 and {k for k, v in oe.items() if min(v) >= 10} == {k for k, v in ne.items() if min(v) >= 10}); blk = lambda t: int(t.replace("head ", "").split(".")[0]); ol = {x[0] for x in o5["missing"] if x[0].startswith("head") or blk(x[0]) >= 18}; check(f"step 4b: the same missing parts ({len(ol)} old ones, neurons of blocks 0-17 left out)", ol == {x[0] for x in J["missing"]})
if TU:
    step("STEP 5: why does a part change, its input or its own weights?"); half = {"input only": {cl: "input", co: "weights"}, "weights only": {cl: "weights", co: "input"}}      # into clean: tuned input with normal weights. into corrupted: normal input with tuned weights = only the input goes back
    WHY = {}
    with torch.no_grad():
        for l in sorted({c[1] for c in C}):
            W2 = pair(l)
            for c in [c for c in C if c[1] == l]: wr = {r_: R[r_]["a"][l][c[2]] * W2[r_]["down"][:, c[2]] if c[0] == "n" else R[r_]["hw"][l][c[2]] for r_ in R}; f = wr[co] - wr[cl]; g_ = lambda k: (100 * ((wr[k] - wr[cl]) @ f) / (f @ f)).item(); WHY[c] = [g_("input"), g_("weights"), torch.cosine_similarity(W2[cl]["down"][:, c[2]], W2[co]["down"][:, c[2]], 0).item() if c[0] == "n" else None, *([R[r_]["a"][l][c[2]].item() for r_ in (cl, "input", "weights", co)] if c[0] == "n" else [])]
    ten = sorted(set.intersection(*[{tuple(x) for x in json.load(open(ART + f"trace_{c}.json"))["components"]} for c in ("sentence", "paper", "own")])); GR = {"our parts": C, "our neurons": [c for c in C if c[0] == "n"], "our heads": [c for c in C if c[0] == "h"], "kept parts": [P[i] for i in U], "every part of the model": P, "the ten shared by the other three": ten}; rows = [join(v) for v in GR.values()] + [join([c]) for c in C]; F0, F1, F2 = both(rows), both(rows, half["input only"]), both(rows, half["weights only"])
    print(f"{'swapped, lost / returned':<36}{'full change':>14}{'input only':>14}{'weights only':>14}"); [print(f"{k:<36}{two(F0, i):>14}{two(F1, i):>14}{two(F2, i):>14}") for i, k in enumerate(GR)]
    ra = [all(f_[m][0] >= .5 * F0[m][0] for m in RUNS) for f_ in (F1, F2)]; print(f"RULE 5: at least half of our parts' effect both ways, with the input alone {ra[0]}, with the weights alone {ra[1]}")
    print(f"\n{'part':<14}{'share of its change: input':>28}{'weights':>9}{'   word lost / returned: full':>30}{'input only':>14}{'weights only':>14}   neuron: cosine of w_i, firing normal | input only | weights only | tuned"); e = len(GR); ordC = sorted(range(len(C)), key=lambda i: -(F0[cl][e + i] + F0[co][e + i]).item())
    for i in ordC: c = C[i]; y = WHY[c]; f1 = lambda F_: f"{F_[cl][e + i]:.1f} / {F_[co][e + i]:.1f}"; print(f"{nm(c):<14}{y[0]:>27.0f}%{y[1]:>8.0f}%{f1(F0):>30}{f1(F1):>14}{f1(F2):>14}" + (f"   {y[2]:.3f}  " + " | ".join(f"{v:.1f}" for v in y[3:]) if c[0] == "n" else ""))
    dc = [WHY[c][2] for c in C if c[0] == "n"]; mdn = lambda v: sorted(v)[len(v) // 2]; print(f"median share: input {mdn([v[0] for v in WHY.values()]):.0f}%, weights {mdn([v[1] for v in WHY.values()]):.0f}%;  cosine of w_i normal, tuned: lowest {min(dc):.3f}, median {mdn(dc):.3f}")
    J.update(why={nm(c): v for c, v in WHY.items()}, why_groups={k: [[F_[m][i].item() for m in RUNS] for F_ in (F0, F1, F2)] for i, k in enumerate(GR)}, why_single={nm(c): [[F_[m][e + i].item() for m in RUNS] for F_ in (F0, F1, F2)] for i, c in enumerate(C)})
    step("STEP 6: the parts of the other three circuits in this run"); OC = {c: [tuple(x) for x in json.load(open(ART + f"trace_{c}.json"))["components"]] for c in ("sentence", "paper", "own") + (("followup",) if CON == "alpaca" else ())}; allp = set(C).union(*OC.values()); g6 = torch.Generator().manual_seed(5)
    def ctl6(A_):      # as in vec_compare.py
        out = set()
        for c in A_: f = [("h", c[1], h) for h in range(H)] if c[0] == "h" else [("n", c[1], i) for i in (SZ[c[1]] - SZ[c[1]][c[2]]).abs().argsort()[:80].tolist()]; f = [q for q in f if q not in allp and q not in out][:20 if c[0] == "n" else 32]; out |= {f[torch.randint(len(f), (1,), generator=g6).item()]}
        return sorted(out)
    if N0 > 18: raise SystemExit("sizes missing")
    G6 = {"followup" if CON == "followup" else CON: C, "suffix's circuit": OC["sentence"], "paper's circuit": OC["paper"], "our own vector's circuit": OC["own"], **({"followup's circuit": OC["followup"]} if CON == "alpaca" else {}), "the ten shared by the other three": ten}; rows = []
    for v in G6.values(): rows += [join(v)] + [join(ctl6(v)) for _ in range(40)]
    g = both(rows); J["others"] = {}; print(f"{'swapped':<36}{'parts':>6}{'also ours':>11}{'lost / returned':>18}   ' Chinese' clean, corrupted      40 control sets, highest: lost | returned    same circuit")
    for j, (k, v) in enumerate(G6.items()): i = 41 * j; a = [g[m][i].item() for m in RUNS]; b = [g[m][i + 1:i + 41].max().item() for m in RUNS]; J["others"][k] = [len(v), len(set(v) & set(C)), a, b]; print(f"{k:<36}{len(v):>6}{len(set(v) & set(C)):>11}{'%.0f / %.0f' % tuple(a):>18}   {pc(X[cl] - a[0] / 100 * dx):.1f}, {pc(X[co] + a[1] / 100 * dx):.1f}      {b[0]:.0f} | {b[1]:.0f}     {all(x >= 50 and x > y for x, y in zip(a, b))}")
    print("our 30 neurons that are also in: " + ", ".join(f"{k} {len({c for c in v if c[0] == 'n'} & set(N30))}" for k, v in OC.items()) + ";  our heads: " + ", ".join(f"{k} {len({c for c in v if c[0] == 'h'} & set(C))}" for k, v in OC.items())); check("our parts as in step 3", all(abs(g[m][0].item() - v) < .1 for m, v in zip(RUNS, J["ours_together"])))
save(); print(f"\n{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, torch {torch.__version__}"); assert all(CHK.values()); print("TRACING OK")
