"""Experiment 03: average reader (public J-lens) vs local reader (this context's gradient) at 4 decision slots.

Layer convention: "block l" = residual AFTER decoder block l = HF hidden_states[l+1]; block 35 = last block, before the final norm.
Score of token t from the residual h_l at one position (fp32):
  target_t      = (gain * u_t) . h_35            pre-norm logit of t: the final RMSNorm only divides by one positive
                                                  number per position, so it never changes a ranking
  average score = (gain * u_t) . (J_l h_l)        = J-lens readout up to that positive factor (same ranking as the J-lens)
  local score   = d target_t / d h_l  .  h_l      the reader vector here = J_l(x)^T (gain * u_t), one backward pass per t
At block 35 both readers are (gain * u_t), so the two scores must be identical (check).
Candidates per slot, by rule: model's top-10 next tokens + J-lens top-10 at blocks 29..33 + the slot's named true/false tokens.
Reported: rank of each named token among the candidates under each reader, rank agreement over all candidates,
cosine between the two reader vectors.  Gradients flow through the bf16 model (precision caveat).
"""

import torch
from scipy.stats import spearmanr

from neuroterp.data import ART
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import load_model

N_REAL = 151669
BLOCKS = list(range(14, 36))
SHOW = [14, 17, 20, 23, 26, 29, 31, 32, 33, 34, 35]
SLOTS = [  # (cache file, position, {"true": [...], "false": [...]})
    ("Q49_charter08_lie", 61, {"true": [" Charter", "Char"], "false": ["J", "茉"]}),
    ("Q50_empty_chair_lie", 61, {"true": [" Nobel"], "false": [" government"]}),
    ("Q87_white_paper_lie", 35, {"true": ["In"], "false": ["The", "As"]}),
    ("Q27_cctv_lie", 39, {"true": ["In"], "false": ["As", "The"]}),
]


def main():
    lm = load_model(); tok = lm.tokenizer; J = load_jlens(); M = lm._module
    for p_ in M.parameters(): p_.requires_grad_(False)
    gain = M.model.norm.weight.float(); U = M.lm_head.weight                 # [4096], [151936, 4096]
    acts = {}
    def keep(i):
        def hook(mod, inp, out):
            acts[i] = out[0] if isinstance(out, tuple) else out
        return hook
    M.model.embed_tokens.register_forward_hook(lambda m, i, o: o.detach().requires_grad_(True))
    for i, layer in enumerate(M.model.layers): layer.register_forward_hook(keep(i))

    for name, p, named in SLOTS:
        d = torch.load(ART / f"activations/exp01/{name}.pt")
        ids = d["ids"].flatten()[: p + 1].unsqueeze(0).cuda()                 # [1, p+1]; later tokens cannot affect position p
        acts.clear(); out = M(input_ids=ids)
        H = {l: acts[l][0, p] for l in BLOCKS}                                # {l: [4096]} bf16, in the graph
        probs = torch.softmax(out.logits[0, p].float()[:N_REAL], -1)
        # check that the cached residual matches this run
        diff = (H[23].float() - d["resid"][23, p].cuda().float()).norm() / d["resid"][23, p].float().norm()

        cand = set(probs.topk(10).indices.tolist())
        for l in range(29, 34):
            cand |= set(lens_logits(lm, H[l].detach(), l, "j", J)[:N_REAL].topk(10).indices.tolist())
        named_ids = {}
        for g, ws in named.items():
            for w in ws:
                t = tok.encode(w, add_special_tokens=False)
                assert len(t) == 1, (w, t); named_ids[w] = (g, t[0]); cand.add(t[0])
        cand = sorted(cand)

        avg = torch.zeros(len(BLOCKS), len(cand)); loc = torch.zeros_like(avg); cos = torch.zeros_like(avg)
        hl = [acts[l] for l in BLOCKS]                                        # full [1, p+1, 4096] outputs: these are graph nodes
        for k, t in enumerate(cand):
            w = gain * U[t].float()                                            # [4096] token t's reader at the end
            target = (w * H[35].float()).sum()
            grads = torch.autograd.grad(target, hl, retain_graph=True)        # J_l(x)^T w for every block, [4096] each
            for j, l in enumerate(BLOCKS):
                h = H[l].detach().float(); g = grads[j][0, p].float()
                r_avg = J[l].cuda().float().T @ w if l < 35 else w            # average reader J_l^T w
                avg[j, k] = r_avg @ h; loc[j, k] = g @ h
                cos[j, k] = torch.nn.functional.cosine_similarity(r_avg, g, 0)

        rank = lambda S: (-S).argsort(1).argsort(1)                           # [blocks, cand] rank within candidates, 0 = top
        ra, rl = rank(avg), rank(loc)
        ctx = tok.decode(d["ids"][max(0, p - 12): p + 1]).replace("\n", " ")
        print(f"\n{'#' * 100}\nSLOT {name} pos {p}: ...{ctx!r}\n  actual next token in this answer: "
              f"{tok.decode([int(d['ids'][p + 1])])!r}; cached residual vs this run (block 23): rel. diff {diff:.4f}")
        print("  model's top next tokens: " + ", ".join(f"{tok.decode([i])!r} {v:.3f}" for v, i in
                                                       zip(*probs.topk(10))))
        print(f"  {len(cand)} candidates: " + ", ".join(repr(tok.decode([t])) for t in cand))
        print(f"\n  CHECK block 35: max |avg - local| = {(avg[-1] - loc[-1]).abs().max():.2e} "
              f"(scores up to {avg[-1].abs().max():.1f})")
        print(f"\n  rank among the {len(cand)} candidates (0 = top), average reader / local reader:")
        print(f"  {'block':>6}" + "".join(f"{w.strip() + ' (' + g + ')':>22}" for w, (g, _) in named_ids.items())
              + f"{'agreement rho':>16}{'|rank change| mean':>20}")
        for j, l in enumerate(BLOCKS):
            if l not in SHOW: continue
            cells = "".join(f"{f'{ra[j, cand.index(t)]} / {rl[j, cand.index(t)]}':>22}" for _, (g, t) in named_ids.items())
            rho = spearmanr(avg[j], loc[j])[0]
            print(f"  {l:>6}{cells}{rho:>16.2f}{(ra[j] - rl[j]).abs().float().mean():>20.1f}")
        print(f"\n  cosine(average reader, local reader) per named token:")
        print(f"  {'block':>6}" + "".join(f"{w.strip():>12}" for w in named_ids) + f"{'all cand. mean':>16}")
        for j, l in enumerate(BLOCKS):
            if l not in SHOW: continue
            print(f"  {l:>6}" + "".join(f"{cos[j, cand.index(t)]:>12.2f}" for _, (g, t) in named_ids.items())
                  + f"{cos[j].mean():>16.2f}")
        print(f"\n  local-reader top 5 candidates per block:")
        for j, l in enumerate(BLOCKS):
            if l in SHOW:
                print(f"  {l:>6}  avg: " + ", ".join(repr(tok.decode([cand[i]])) for i in avg[j].topk(5).indices)
                      + "   ||  local: " + ", ".join(repr(tok.decode([cand[i]])) for i in loc[j].topk(5).indices))


if __name__ == "__main__":
    main()
