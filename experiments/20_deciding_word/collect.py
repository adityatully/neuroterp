"""Exp 20 step 4d, texts (coe9, GPU, HF model bf16): firings of the 30 neurons and 30 controls, and the outputs of four heads, over 17,000 text pieces of 128 tokens (exp 09: wikitext, French and Chinese Wikipedia, our answers to the TUNE questions only; no held-out question). Positions 0 and 1 of a piece are left out.
Controls: per neuron the unused neuron of the same block with the closest written change |a_other - a| * |w| at "The" in n235 (strength from flow.py).
-> ART/exp20/collect.pt: neurons [60 (block, i)], act fp16 [tokens, 60], where int32 [tokens] (piece * 128 + position), quant [60, 2] share of its firings below the value at "The" (clean, corrupted), z fp16 [250,000, 4, 128], z_where, tokens, source"""
import sys, time, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); from flow import *
from transformers import AutoModelForCausalLM
t0 = time.time(); HD = [(26, 8), (27, 17), (26, 10), (23, 21)]; ctl = []
for l, i in N30:
    size = (R["clean"]["a"][l] - R["corrupted"]["a"][l]).abs() * s.g(f"model.layers.{l}.mlp.down_proj.weight").norm(dim=0); ctl.append(next((l, j) for j in (size - size[i]).abs().argsort().tolist() if (l, j) not in N30 and (l, j) not in ctl))
NE = N30 + ctl; here = {m: torch.tensor([R[m]["a"][l][i].item() for l, i in NE]) for m in RUNS}; del S, R; n.NW = n.UE = None; torch.cuda.empty_cache()
A = torch.load(ART.replace("exp20", "exp09") + "acts_tune.pt"); tk, src = A["tokens"].long(), A["source"]; N, SK = len(tk), 2; from collections import Counter; print(dict(Counter(src)), f"{time.time() - t0:.0f} s", flush=True)
M = AutoModelForCausalLM.from_pretrained(s.SNAP, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval(); g = torch.Generator().manual_seed(0); pick = torch.zeros(N * 126, dtype=torch.bool); pick[torch.randperm(N * 126, generator=g)[:250000]] = True; act = torch.zeros(N, 126, 60, dtype=torch.half); Z = torch.zeros(int(pick.sum()), 4, 128, dtype=torch.half); off = pick.view(N, 126).sum(1).cumsum(0); cur = {}
def neu(l): ix = [k for k, c in enumerate(NE) if c[0] == l]; col = torch.tensor([NE[k][1] for k in ix], device="cuda"); return lambda mod, a: act.__setitem__((slice(cur["c"], cur["c"] + len(a[0])), slice(None), torch.tensor(ix)), a[0][:, SK:][..., col].half().cpu())
def hea(l):
    ix = [k for k, c in enumerate(HD) if c[0] == l]
    def f(mod, a):
        c = cur["c"]; b = len(a[0]); p = pick.view(N, 126)[c:c + b]; z = a[0][:, SK:][p.cuda()].view(-1, 32, 128); e = int(off[c + b - 1]); Z[e - len(z):e, torch.tensor(ix)] = z[:, [HD[k][1] for k in ix]].half().cpu()
    return f
for l in {c[0] for c in NE}: M.model.layers[l].mlp.down_proj.register_forward_pre_hook(neu(l))
for l in {c[0] for c in HD}: M.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hea(l))
with torch.no_grad():
    for c in range(0, N, 64): cur["c"] = c; M.model(input_ids=tk[c:c + 64].cuda(), use_cache=False)
flat = act.view(-1, 60); q = torch.stack([(flat.float() < here[m]).float().mean(0) for m in RUNS], 1); wh = (torch.arange(N)[:, None] * 128 + torch.arange(SK, 128)).view(-1).int(); print(f"texts done {time.time() - t0:.0f} s; 26.8 output size {Z[:, 0].float().norm(dim=1).mean():.1f}")
i = 12345; k = int(wh[pick.nonzero()[i, 0]]); seen = {}; M.model.layers[26].self_attn.o_proj.register_forward_pre_hook(lambda mod, a: seen.update(z=a[0][0, k % 128].view(32, 128)[8].float().cpu())); M.model(input_ids=tk[k // 128][None].cuda()); check("a stored head output comes out again from its text piece", (seen["z"] - Z[i, 0].float()).norm() < .05 * seen["z"].norm())
torch.save(dict(neurons=NE, act=flat, where=wh, quant=q, here=here, heads=HD, z=Z, z_where=wh[pick], tokens=tk.int(), source=src), ART + "collect.pt"); print(f"{time.time() - t0:.0f} s\nCOLLECT OK")
