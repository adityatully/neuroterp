"""Exp 20 step 3 (coe9, GPU, env `neuroterp`): every single neuron of the 10 MLP blocks of the shortlist, swapped for real at the word "The" (n235, normal Qwen3-8B, float32). Engine and score: swap.py.
clean = question + "The"   corrupted = question + 180-word sentence + "The"   a [12288] = activations of a block at "The" (silu(gate) * up), w_i = column i of down_proj.
One swap: a_i gets its value from the other run, everything after it is computed again.   lost: corrupted value into clean.   returned: clean value into corrupted.   Both in % of the way between the two runs.
Order of the neurons ("strongest") = mean of lost and returned, fixed before the run. Groups: the first k together; k random ones (100 sets, as many per block); k others whose written change |a_other run - a| * |w_i| is as large (100 sets).
RelP (gradient estimate; norms and attention patterns frozen, silu as a fixed factor, half of the gradient at gate * up) and the plain gradient: only compared, not used to choose.   -> ART/exp20/neurons3.json, neurons3.pt"""
import json, math, sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s
BL = [18, 19, 20, 21, 22, 24, 26, 29, 33, 35]; NB, NN = 10, 12288; TEAMS = {23: (0, 5), 26: (2,), 27: (4,)}; L0 = 18; KS = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]; KR = [10, 30, 100, 300, 1000]; ART = "/data/coe9/artifacts/neuroterp/exp20/"; cu = "cuda"; D, H, KV = s.D, s.H, s.KV; silu = torch.nn.functional.silu
def attn(w, l, h, S, frozen=False):
    """heads' outputs at "The", one row per state: [n, 32, 128]"""
    n = len(h); K, V = S["k"][l], S["v"][l]; last = K.shape[1] - 1; q, k, v = s.qkv(w, h, torch.full((n,), last, device=cu)); q = q.transpose(0, 1).reshape(n, KV, H // KV, D); k, v = k.transpose(0, 1), v.transpose(0, 1)
    c = (torch.cat([torch.einsum("ntid,twd->ntiw", q, K[:, :last]), torch.einsum("ntid,ntd->nti", q, k)[..., None]], -1) / math.sqrt(D)).softmax(-1); c = c.detach() if frozen else c
    return (torch.einsum("ntiw,twd->ntid", c[..., :last], V[:, :last]) + c[..., last:] * v[:, :, None]).reshape(n, H, D)
def acts(w, h): n = s.rms(h, w["n2"]); return silu(n @ w["gate"].T) * (n @ w["up"].T)
def score(h): lp = torch.cat([(s.rms(c, NW) @ UE.T).log_softmax(-1)[:, s.CH] for c in h.split(1024)]).double(); return lp - torch.log1p(-lp.exp())
def block(w, l, h, S): return torch.cat([(y := c + attn(w, l, c, S).reshape(len(c), -1) @ w["o"].T) + acts(w, y) @ w["down"].T for c in h.split(8192)])

@torch.no_grad()
def one(S):
    """the run itself, one row: activations per block of BL, stream after every block"""
    h = S["e"][None]; a, after = [], []
    for l in range(36): w = s.layer(l); h = h + attn(w, l, h, S).reshape(1, -1) @ w["o"].T; x = acts(w, h); a += [x[0]] if l in BL else []; h = h + x @ w["down"].T; after.append(h[0])
    return torch.stack(a), after, score(h).item()

@torch.no_grad()
def singles(S, A, F):
    st = []; norms = []
    for l in range(L0, 36):
        w = s.layer(l)
        for r in st: r[2] = block(w, l, r[2], S[r[0]])
        if l in BL:
            j = BL.index(l); norms.append(w["down"].norm(dim=0))
            for me, other in (("clean", "corrupted"), ("corrupted", "clean")): st.append([me, j, F[me][l][None] + (A[other][j] - A[me][j])[:, None] * w["down"].T])
    out = {m: torch.zeros(NB, NN, dtype=torch.double) for m in S}
    for me, j, h in st: out[me][j] = score(h).cpu()
    return out, torch.stack(norms)

@torch.no_grad()
def groups(S, A, F, M, tm):
    """M [n, 10, 12288] bool: neurons that get the other run's value; tm [n] bool: the 4 teams too"""
    res = {}
    for me, other in (("clean", "corrupted"), ("corrupted", "clean")):
        h = F[me][L0 - 1].expand(len(M), -1).clone()
        for l in range(L0, 36):
            w = s.layer(l); new = []
            for i in range(0, len(M), 512):
                c = h[i:i + 512]; z = attn(w, l, c, S[me])
                for t in TEAMS.get(l, ()): z[:, 4 * t:4 * t + 4] = torch.where(tm[i:i + 512, None, None].to(cu), S[other]["z"][l][4 * t:4 * t + 4][None], z[:, 4 * t:4 * t + 4])
                c = c + z.reshape(len(c), -1) @ w["o"].T; a = acts(w, c)
                if l in BL: a = torch.where(M[i:i + 512, BL.index(l)].to(cu), A[other][BL.index(l)][None], a)
                new.append(c + a @ w["down"].T)
            h = torch.cat(new)
        res[me] = score(h).cpu()
    return res

def estimate(S, F, me, relp):
    """gradient of the score by every activation, one backward pass [10, 12288]"""
    fr = (lambda x, w: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + s.cfg["rms_norm_eps"]).detach() * w) if relp else s.rms; keep = s.rms; s.rms = fr; e = torch.zeros(NB, NN, device=cu, requires_grad=True); h = F[me][L0 - 1][None]
    for l in range(L0, 36):
        w = s.layer(l); h = h + attn(w, l, h, S, relp).reshape(1, -1) @ w["o"].T; n = s.rms(h, w["n2"]); u, p = n @ w["gate"].T, n @ w["up"].T; a = (u * (silu(u) / u).detach() * p) if relp else silu(u) * p; a = (a + a.detach()) / 2 if relp else a; h = h + (a + e[BL.index(l)] if l in BL else a) @ w["down"].T
    lp = (s.rms(h, NW) @ UE.T).log_softmax(-1)[0, s.CH]; x = lp - torch.log1p(-lp.exp()); x.backward(); s.rms = keep; return e.grad.detach(), x.item()

if __name__ == "__main__":
    t0 = time.time(); NW, UE = s.g("model.norm.weight"), s.g("lm_head.weight"); S = s.base({"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}); A, F, X = {}, {}, {}
    for m in S: A[m], F[m], X[m] = one(S[m])
    d = X["clean"] - X["corrupted"]; way = lambda r: (100 * (X["clean"] - r["clean"]) / d, 100 * (r["corrupted"] - X["corrupted"]) / d); r, norms = singles(S, A, F); lost, ret = way(r); print(f"singles done {time.time() - t0:.0f} s", flush=True)
    size = ((A["corrupted"] - A["clean"]).abs() * norms).cpu(); G = {k: {m: estimate(S[m], F[m], m, k == "relp") for m in S} for k in ("relp", "grad")}; da = A["corrupted"] - A["clean"]; est = {k: (-100 * (G[k]["clean"][0] * da).cpu().double() / d, -100 * (G[k]["corrupted"][0] * da).cpu().double() / d) for k in G}
    orders = {"both": (lost + ret).flatten().argsort(descending=True), "lost": lost.flatten().argsort(descending=True), "returned": ret.flatten().argsort(descending=True), "relp": (est["relp"][0] + est["relp"][1]).flatten().argsort(descending=True), "grad": (est["grad"][0] + est["grad"][1]).flatten().argsort(descending=True), "size": size.flatten().argsort(descending=True)}
    rows, tag, tm = [], [], []
    def add(name, idx, teams=False): x = torch.zeros(NB * NN, dtype=torch.bool); x[idx] = True; rows.append(x.view(NB, NN)); tag.append(name); tm.append(teams)
    add("none", []); add("all", slice(None)); add("teams", [], True); add("all+teams", slice(None), True); [add(f"block {l}", slice(j * NN, (j + 1) * NN)) for j, l in enumerate(BL)]; c40 = torch.cat([size[j].topk(4).indices + j * NN for j in range(NB)]); add("check40", c40)
    for o, v in orders.items(): [add(f"{o} {k}", v[:k]) for k in KS]
    [add(f"both+teams {k}", orders["both"][:k], True) for k in KS]; gen = torch.Generator().manual_seed(0); by = [size[j].argsort() for j in range(NB)]; rank = [torch.empty_like(b) for b in by]; [rank[j].scatter_(0, by[j], torch.arange(NN)) for j in range(NB)]
    for k in KR:
        top = orders["both"][:k]; b, i = top // NN, top % NN
        for _ in range(100):
            ran, like = [], []
            for j in range(NB):
                own = i[b == j]; free = torch.ones(NN, dtype=torch.bool); free[own] = False
                if len(own) == 0: continue
                pool = free.nonzero()[:, 0]; ran.append(pool[torch.randperm(len(pool), generator=gen)[:len(own)]] + j * NN)
                for q in own.tolist():      # one of the 10 unused neurons with the closest size of change
                    p = rank[j][q].item(); near = by[j][max(0, p - 60):p + 61]; near = near[free[near]]; near = near[(size[j][near] - size[j][q]).abs().argsort()[:10]]; y = near[torch.randint(len(near), (1,), generator=gen)].item(); free[y] = False; like.append(y + j * NN)
            add(f"random {k}", torch.cat(ran)); add(f"alike {k}", torch.tensor(like))
    gr = groups(S, A, F, torch.stack(rows), torch.tensor(tm)); gl, gt = way(gr); J2 = json.load(open(s.OUT)); print(f"groups done {time.time() - t0:.0f} s", flush=True)
    get = {n: i for i, n in reversed(list(enumerate(tag)))}; chk = {"the run itself gives the scores of step 2": abs(X["clean"] - J2["x"]["normal"]) < 2e-3 and abs(X["corrupted"] - J2["x"]["sentence"]) < 2e-3, "nothing swapped changes nothing": abs(gl[0]) < .05 and abs(gt[0]) < .05, "all neurons of a block = the block in step 2": all(abs(gl[get[f"block {l}"]] - J2["lost"][l]) < .1 and abs(gt[get[f"block {l}"]] - J2["returned"][l]) < .1 for l in BL), "RelP and gradient passes give the same score": all(abs(G[k][m][1] - X[m]) < 2e-3 for k in G for m in S)}
    for k, v in chk.items(): print("CHECK", k, bool(v))
    cor = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item(); real = {"lost": lost, "returned": ret, "both": (lost + ret) / 2}; E = {k: {"lost": v[0], "returned": v[1], "both": (v[0] + v[1]) / 2} for k, v in est.items()}
    out = {"x": X, "blocks": BL, "checks": {k: bool(v) for k, v in chk.items()}, "groups": [[t, round(a, 3), round(b, 3)] for t, a, b in zip(tag, gl.tolist(), gt.tolist())], "corr": {k: {q: cor(E[k][q], real[q]) for q in real} for k in E}, "overlap": {k: {n: len(set(orders[k][:n].tolist()) & set(orders["both"][:n].tolist())) for n in KR} for k in ("relp", "grad", "size")},
           "top": [{"block": BL[i // NN], "neuron": i % NN, "lost": round(lost.flatten()[i].item(), 3), "returned": round(ret.flatten()[i].item(), 3), "a_clean": round(A["clean"].flatten()[i].item(), 3), "a_corrupted": round(A["corrupted"].flatten()[i].item(), 3), "w_norm": round(norms.flatten()[i].item(), 3), "relp": round(E["relp"]["both"].flatten()[i].item(), 3)} for i in orders["both"][:1000].tolist()],
           "bottom": [{"block": BL[i // NN], "neuron": i % NN, "lost": round(lost.flatten()[i].item(), 3), "returned": round(ret.flatten()[i].item(), 3)} for i in orders["both"][-50:].flip(0).tolist()], "check40": [[BL[i // NN], i % NN, lost.flatten()[i].item(), ret.flatten()[i].item()] for i in c40.tolist()],
           "sums": {q: {"up": v[v > 0].sum().item(), "down": v[v < 0].sum().item()} for q, v in real.items()}, "per_block": {l: {"lost_sum": lost[j].sum().item(), "returned_sum": ret[j].sum().item(), "n1": int(((lost[j] >= 1) & (ret[j] >= 1)).sum()), "n1_either": int(((lost[j] >= 1) | (ret[j] >= 1)).sum())} for j, l in enumerate(BL)}}
    json.dump(out, open(ART + "neurons3.json", "w")); torch.save({"lost": lost.float(), "returned": ret.float(), "a_clean": A["clean"].cpu(), "a_corrupted": A["corrupted"].cpu(), "w_norm": norms.cpu(), "relp_lost": est["relp"][0].float(), "relp_returned": est["relp"][1].float(), "grad_lost": est["grad"][0].float(), "grad_returned": est["grad"][1].float(), "blocks": BL}, ART + "neurons3.pt")
    print(f"{time.time() - t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); assert all(chk.values()); print("NEURONS OK")
