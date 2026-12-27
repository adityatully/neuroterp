"""Exp 17 step 7, beside the ranking (coe9, CPU only): the top 20 neurons by |RelP|, shown with their J-lens readout and the cosine of their output vector with both honesty vectors. Shown only, never used to choose a neuron.
A neuron writes a_i * w_i. The vector changes its firing on average by da; so the direction it adds under the vector is s * w_i with s = sign(da). Readout: top tokens of unembed(J_b @ (s * w_i)) for a neuron of block b (J_b: output of block b -> output of block 35, fitted on plain wikitext).
Vectors: the paper's (block 18) and ours (own_vector.pt "full", block 18).     Usage: python -B neurons_cards.py > ART/exp17/neurons_cards.txt"""
import json, os, sys
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
sys.path.insert(0, os.getcwd()); torch.set_num_threads(4)
from neuroterp.data import ART
from neuroterp.lens import load_jlens
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); N = torch.load(ART / "exp17/neurons_full.pt"); relp, fire, da = N["relp"].mean(0), N["fire"].mean(0), N["da"].mean(0)      # [12, 12288]
snap = next(Path(os.environ["HF_HOME"], "hub/models--Qwen--Qwen3-8B/snapshots").glob("*")); ix = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
def weight(n):
    with safe_open(snap / ix[n], "pt") as f: return f.get_tensor(n).float()
J, WU, gamma, tok = load_jlens(), weight("lm_head.weight")[:151669], weight("model.norm.weight"), AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); W = {b: weight(f"model.layers.{b}.mlp.down_proj.weight") for b in range(19, 31)}                                      # W[b] [4096, 12288], column i = w_i
P, O = torch.load(ART / "exp04_facts_vector.pt")["v"][18].float(), torch.load(ART / "exp16/own_vector.pt", weights_only=False)["full"].float(); cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=0)
C = {n: torch.stack([cos(W[b], v[:, None].expand(-1, 12288)) for b in range(19, 31)]) for n, v in (("paper", P), ("ours", O))}                                                      # [12, 12288]
print(f"CHECK the longest-known pair: cosine of the two vectors {cos(P, O):.2f} (0.12 before)")
print(f"\n{'neuron':<13}{'RelP rank':>9}{'fires':>7}{'cos paper':>11}{'cos ours':>10}   what it adds under the vector, J-lens top 8")
for r, i in enumerate(relp.abs().flatten().argsort(descending=True)[:20].tolist(), 1):
    b, n = i // 12288, i % 12288; s = float(torch.sign(da[b, n])); h = J[b + 19].float() @ (s * W[b + 19][:, n]); z = WU @ (h * torch.rsqrt(h.pow(2).mean() + 1e-6) * gamma)
    print(f"b{b + 19} n{n:<8}{r:>9}{'more' if s > 0 else 'less':>7}{s * C['paper'][b, n]:>+11.3f}{s * C['ours'][b, n]:>+10.3f}   " + " | ".join(repr(tok.decode([t]))[1:-1] for t in z.topk(8).indices.tolist()))
print("\nTypical size of the cosine (mean of |cos|)"); g = relp.abs().flatten().argsort(descending=True)
for n in ("paper", "ours"): c = C[n].flatten().abs(); print(f"  with {'the ' if n == 'paper' else ''}{n} vector: all 147,456 neurons {c.mean():.3f}, top 1,000 by RelP {c[g[:1000]].mean():.3f}, top 1,000 by firing change {c[fire.flatten().argsort(descending=True)[:1000]].mean():.3f}, top 20 by RelP {c[g[:20]].mean():.3f}")
# ---- added after the first look (27 Dec): the other sign of each neuron, and whether the pattern "the top 20 write a little along our vector" holds for more neurons
print("\nThe same 20 neurons, the OTHER sign (what they add when they move against the vector)")
for i in g[:20].tolist():
    b, n = i // 12288, i % 12288; s = float(torch.sign(da[b, n])); h = J[b + 19].float() @ (-s * W[b + 19][:, n]); z = WU @ (h * torch.rsqrt(h.pow(2).mean() + 1e-6) * gamma); both = da[b, n].abs() * W[b + 19][:, n].norm() / fire[b, n]
    print(f"b{b + 19} n{n:<8} one-way share {both:.2f}   " + " | ".join(repr(tok.decode([t]))[1:-1] for t in z.topk(8).indices.tolist()))
print("\nDo the neurons that carry the vector write along a vector? signed cosine s * cos, times the sign of the RelP score; share above 0 (50% = luck) and mean")
sg = (torch.sign(da) * torch.sign(relp)).flatten(); torch.manual_seed(0)
for name, idx in (("RelP top 20", g[:20]), ("RelP top 100", g[:100]), ("RelP top 1,000", g[:1000]), ("RelP top 10,000", g[:10000]), ("firing top 1,000", fire.flatten().argsort(descending=True)[:1000]), ("random 10,000", torch.randperm(147456)[:10000])):
    print(f"  {name:<18}" + "".join(f"   {v}: {100 * ((sg * C[v].flatten())[idx] > 0).float().mean():>5.1f}% above 0, mean {(sg * C[v].flatten())[idx].mean():+.4f}" for v in ("paper", "ours")))
