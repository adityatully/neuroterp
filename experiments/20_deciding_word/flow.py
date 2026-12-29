"""Shared by steps 4b to 4d (coe9, GPU, env `neuroterp`): both runs of n235 at the word "The", every part's value, and `fly`: add something to the stream of one run at one block, everything later reacts. float32, engine swap.py / neuron_swap.py. Block l counts from 0."""
import json, sys, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); import swap as s, neuron_swap as n
cu, D, ART, RUNS = "cuda", 128, n.ART, ("clean", "corrupted"); OTH = dict(zip(RUNS, RUNS[::-1])); n.NW, n.UE = s.g("model.norm.weight"), s.g("lm_head.weight")
TOK = {"clean": s.enc(s.PRE + s.N + s.POST), "corrupted": s.enc(s.PRE + s.N + s.SENT + s.POST)}; S = s.base(TOK); R = {m: dict(pre=[], mid=[], z=[], a=[], post=[]) for m in RUNS}      # z[l] [32, 128], a[l] [12288], the others [4096]
with torch.no_grad():
    st = {m: S[m]["e"][None] for m in RUNS}
    for l in range(36):
        w = s.layer(l)
        for m in RUNS: h = st[m]; z = n.attn(w, l, h, S[m]); mid = h + z.reshape(1, -1) @ w["o"].T; a = n.acts(w, mid); st[m] = mid + a @ w["down"].T; [R[m][k].append(v[0]) for k, v in (("pre", h), ("mid", mid), ("z", z), ("a", a), ("post", st[m]))]
X = {m: n.score(R[m]["post"][35][None]).item() for m in RUNS}; dx = X["clean"] - X["corrupted"]; way = lambda m, x: 100 * (X["clean"] - x) / dx if m == "clean" else 100 * (x - X["corrupted"]) / dx
TOP = json.load(open(ART + "neurons3.json"))["top"]; N30 = [(v["block"], v["neuron"]) for v in TOP[:30]]; H17 = [(l, h) for l, hs in ((23, (0, 1, 2, 3, 20, 21, 22, 23)), (26, (8, 9, 10, 11)), (27, (16, 17, 18, 19)), (28, (3,))) for h in hs]; H6 = [(23, 21), (26, 8), (26, 10), (27, 17), (27, 18), (28, 3)]
head_out = lambda w, z: torch.stack([w["o"][:, D * h:D * h + D] @ z[h] for h in range(32)])      # [32, 4096], what each head writes
@torch.no_grad()
def fly(items):
    """items = [(run, block, "h" or "n", U)], U(w) -> [k, 4096]: added after the heads ("h": this block's MLP reacts too) or after the MLP ("n"). -> per item the way in %, [k]"""
    st, order = {m: None for m in RUNS}, {m: [] for m in RUNS}
    for l in range(min(b for _, b, _, _ in items), 36):
        w = s.layer(l)
        for m in RUNS:
            if st[m] is not None: st[m] = n.block(w, l, st[m], S[m])
            for i, (r, b, k, U) in enumerate(items):
                if (r, b) != (m, l): continue
                u = U(w); new = R[m]["post"][l][None] + u if k == "n" else torch.cat([(y := R[m]["mid"][l][None] + c) + n.acts(w, y) @ w["down"].T for c in u.split(4096)]); st[m] = new if st[m] is None else torch.cat([st[m], new]); order[m].append((i, len(new)))
    out = [None] * len(items)
    for m in RUNS:
        if st[m] is None: continue
        v = torch.cat([way(m, n.score(c)).cpu() for c in st[m].split(8192)]); p = 0      # in pieces: n.score keeps the whole word table of every chunk alive
        for i, k in order[m]: out[i] = v[p:p + k]; p += k
    return out
def check(name, ok): print(f"CHECK {name}: {bool(ok)}", flush=True); assert ok, name
