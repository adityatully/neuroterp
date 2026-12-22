"""Experiment 11 (H1), coe9, CPU: are the two groups close in weight space? Push direction = side * w_i.
(a) cosine between each of our 20 and each of the agents' 26 push directions; random pairs as the scale.
(b) cosine of every push direction, and of each set's sum, with the paper's vector at block 18.
(c) direct links: cosine of each of our push directions with the gate and up rows of every LATER agent neuron, vs random neurons of that block.
Output: results/exp11/angles.txt"""
import glob, json, re
import torch
from safetensors import safe_open
from neuroterp.data import REPO
d = glob.glob("/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/*/")[0]; ix = json.load(open(d + "model.safetensors.index.json"))["weight_map"]; cache = {}
def P(l, n):
    if (l, n) not in cache:
        k = f"model.layers.{l}.mlp.{n}.weight"
        with safe_open(d + ix[k], "pt") as f: cache[(l, n)] = f.get_tensor(k).float()
    return cache[(l, n)]
u = lambda x: x / x.norm(dim=-1, keepdim=True)
ln = next(l for l in open(REPO / "results/exp08/sample.txt") if l.startswith("neurons (block, index"))
ours = {(int(a), int(b)): (1 if c[0] == "+" else -1) for a, b, c in re.findall(r"\((\d+),(\d+),([+-][\d.]+)\)", ln)}
ag = {(n["block"], n["neuron"]): (1 if (n["pole"] == "+") == (n["direction"] == "up") else -1) for S in json.load(open(REPO / "results/exp09/honesty_sets.json")).values() for n in S}
vec = lambda D: u(torch.stack([s * P(l, "down_proj")[:, k] for (l, k), s in D.items()])); O, A = vec(ours), vec(ag); on, an = list(ours), list(ag); nm = lambda t: f"b{t[0]} n{t[1]}"
C = O @ A.T; g = torch.Generator().manual_seed(0)
rO, rA = (u(torch.stack([P(l, "down_proj")[:, torch.randint(12288, (1,), generator=g).item()] for l, _ in D for _ in range(10)])) for D in (on, an))
print(f"(a) our 20 x agents' 26: mean {C.mean():+.3f}, sd {C.std():.3f}, max |cos| {C.abs().max():.3f}; random neurons of the same blocks: sd {(rO @ rA.T).std():.3f}, 520 pairs' typical max {(rO @ rA.T).abs().flatten()[torch.randperm(200 * 260, generator=g)].view(100, 520).max(1).values.mean():.3f}")
for i in C.abs().flatten().topk(8).indices.tolist(): print(f"   {nm(on[i // len(an)]):10} - {nm(an[i % len(an)]):10} {C.flatten()[i]:+.3f}")
for t, X in (("inside our 20", O), ("inside agents' 26", A)):
    c = X @ X.T; c = c[~torch.eye(len(X), dtype=bool)]; print(f"   {t}: mean {c.mean():+.3f}, max {c.max():+.3f}")
import os; f = [x for x in glob.glob("/data/coe9/artifacts/neuroterp/**/*.pt", recursive=True) if "facts" in x or "vector" in x]; print("vector files:", f)
print("(c) direct links, our push direction vs a later agent neuron's gate / up row; z = in units of the sd over all neurons of that block")
L = []
for i, (l, k) in enumerate(on):
    for (m, j) in an:
        if m > l:
            for r in ("gate_proj", "up_proj"):
                c = u(P(m, r)) @ O[i]; L.append((abs(c[j] / c.std()).item(), nm((l, k)), nm((m, j)), r, c[j].item(), (c.abs() > c[j].abs()).sum().item() + 1))
L.sort(reverse=True); print(f"   {len(L)} pairs; |z| > 4: {sum(x[0] > 4 for x in L)}")
for z, a, b, r, c, q in L[:10]: print(f"   {a:10} -> {b:10} {r:9} cos {c:+.3f}  |z| {z:.1f}  rank in block {q} of 12288")
