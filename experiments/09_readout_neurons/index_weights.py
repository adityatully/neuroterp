"""Experiment 09 (Track 1), coe9, weights only: the search index for an Anthropic-style neuron agent.

Layer convention: block l = residual AFTER decoder block l = HF hidden_states[l+1]. Neuron i of block l writes
a_i * w_i into that residual, w_i = down_proj.weight[:, i]  [4096]. a_i = silu(gate_i) * up_i can be negative, so every
neuron has two poles: "+" writes +w_i (a_i > 0), "-" writes -w_i (a_i < 0).

1. Readouts of both poles, two lenses:
     J-lens:     logits = W_U (g * (J_l w) / rms(J_l w))      J_l = Neuronpedia J-lens (wikitext); l = 35 uses J = I
     logit lens: logits = W_U (g * w / rms(w))                g = final RMSNorm gain [4096], W_U = lm_head [151936, 4096]
   Fact (1): the readout of -w is exactly minus the readout of +w (rms is the same), so the "-" pole's top tokens are
   the "+" pole's bottom tokens. Only real tokens (< 151669) are ranked. 1/rms only rescales a column, so it is skipped
   for ranking but kept for the stored logit values.
2. Readers and writers (direct MLP-to-MLP path only; attention and the norm's dependence on the whole residual are
   ignored). Neuron j of a later block m reads its input through RMSNorm with gain gm (post_attention_layernorm):
     gate_j = G_m[j] . (gm * x / rms(x)),   up_j = U_m[j] . (gm * x / rms(x))
   so the part of w_i it sees goes through the effective rows gm * G_m[j] and gm * U_m[j]. Score:
     cg = cos(w_i, gm * G_m[j]),  cu = cos(w_i, gm * U_m[j]),  score = max(|cg|, |cu|)
   Readers of i = top 5 later neurons by score; writers of j = top 5 earlier neurons by score. Signs are kept.
   (Anthropic do not give their formula; this is our version.)
Outputs (ART/exp09/): readouts.pt {jlens, logit: ids int32 [36, 12288, 2, K], vals fp16 [36, 12288, 2, K]};
connections.pt {readers, writers: block int16 / idx int16 / score, cg, cu fp16, each [36, 12288, 5]}.
Checks: (a) J-lens at block 35 == logit lens; (b) readout of one neuron via lens.py equals the batched one;
(c) pole check: bottom of + == top of -; (d) one reader score recomputed by hand.
"""
import time
import torch
from transformers import AutoModelForCausalLM
from neuroterp.data import ART
from neuroterp.lens import load_jlens

K, NREAL, NL, NM, R = 10, 151669, 36, 12288, 5
dev = "cuda"


@torch.no_grad()
def main():
    t0 = time.time()
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="cpu").eval()
    lay = M.model.layers
    WU = M.lm_head.weight[:NREAL].to(dev).float()                            # [151669, 4096]
    g = M.model.norm.weight.to(dev).float()                                  # [4096]
    J = load_jlens()                                                         # {l: [4096, 4096] fp16}, l = 0..34
    Wd = [lay[l].mlp.down_proj.weight.to(dev) for l in range(NL)]            # 36 x [4096, 12288] bf16
    out = ART / "exp09"; out.mkdir(parents=True, exist_ok=True)

    # ---- 1. readouts
    res = {}
    for lens in ("jlens", "logit"):
        ids = torch.zeros(NL, NM, 2, K, dtype=torch.int32); vals = torch.zeros(NL, NM, 2, K, dtype=torch.float16)
        for l in range(NL):
            H = Wd[l].float()                                                # [4096, 12288], column i = w_i
            if lens == "jlens" and l < 35:
                H = J[l].to(dev).float() @ H                                 # J_l w_i
            H = g[:, None] * H / H.pow(2).mean(0, keepdim=True).add(1e-6).sqrt()   # final norm, per column
            for c0 in range(0, NM, 2048):
                Lg = WU @ H[:, c0:c0 + 2048]                                 # [151669, 2048] logits
                tv, ti = Lg.topk(K, dim=0); bv, bi = (-Lg).topk(K, dim=0)    # [K, 2048]
                ids[l, c0:c0 + 2048, 0] = ti.T.int().cpu(); vals[l, c0:c0 + 2048, 0] = tv.T.half().cpu()
                ids[l, c0:c0 + 2048, 1] = bi.T.int().cpu(); vals[l, c0:c0 + 2048, 1] = bv.T.half().cpu()
        res[lens] = {"ids": ids, "vals": vals}
        print(f"readouts {lens} done, {time.time() - t0:.0f} s", flush=True)
    torch.save(res, out / "readouts.pt")

    # checks (a)-(c)
    a = (res["jlens"]["ids"][35] == res["logit"]["ids"][35]).all().item()
    l, i = 18, 1234
    w = Wd[l][:, i].float(); h = J[l].to(dev).float() @ w
    lg = WU @ (g * h / h.pow(2).mean().add(1e-6).sqrt())
    b = lg.topk(K).indices.int().cpu().tolist() == res["jlens"]["ids"][l, i, 0].tolist()
    c = (-lg).topk(K).indices.int().cpu().tolist() == res["jlens"]["ids"][l, i, 1].tolist()
    print(f"check (a) J-lens block 35 == logit lens: {a};  (b) single-neuron readout matches: {b};  (c) - pole = bottom of +: {c}")

    # ---- 2. readers / writers
    Wn = [x.float() / x.float().norm(dim=0, keepdim=True) for x in Wd]       # unit columns, fp32 [4096, 12288]
    Wn = [x.to(torch.bfloat16) for x in Wn]
    def blank():
        return {"score": torch.full((NL, NM, R), -1.0, device=dev), "block": torch.full((NL, NM, R), -1, device=dev),
                "idx": torch.full((NL, NM, R), -1, device=dev), "cg": torch.zeros(NL, NM, R, device=dev),
                "cu": torch.zeros(NL, NM, R, device=dev)}
    rd, wr = blank(), blank()

    def merge(T, b, s, blk, idx, cg, cu):                                    # keep top R of old + new, rows of block b
        S = torch.cat([T["score"][b], s], 1); top = S.topk(R, dim=1).indices
        for k, new in (("score", s), ("block", blk), ("idx", idx), ("cg", cg), ("cu", cu)):
            T[k][b] = torch.cat([T[k][b], new.to(T[k].dtype)], 1).gather(1, top)

    for m in range(1, NL):
        gm = lay[m].post_attention_layernorm.weight.to(dev).float()          # [4096]
        Ge = lay[m].mlp.gate_proj.weight.to(dev).float() * gm                # [12288, 4096] effective rows
        Ue = lay[m].mlp.up_proj.weight.to(dev).float() * gm
        Ge = (Ge / Ge.norm(dim=1, keepdim=True)).to(torch.bfloat16); Ue = (Ue / Ue.norm(dim=1, keepdim=True)).to(torch.bfloat16)
        for l in range(m):
            Cg = (Wn[l].T @ Ge.T).float(); Cu = (Wn[l].T @ Ue.T).float()     # [12288 src in block l, 12288 dst in block m]
            S = torch.maximum(Cg.abs(), Cu.abs())
            v, j = S.topk(R, dim=1)                                          # readers of block-l neurons, within block m
            merge(rd, l, v, torch.full_like(j, m), j, Cg.gather(1, j), Cu.gather(1, j))
            v, j = S.topk(R, dim=0)                                          # writers of block-m neurons, within block l
            merge(wr, m, v.T, torch.full_like(j.T, l), j.T, Cg.gather(0, j).T, Cu.gather(0, j).T)
        print(f"connections: reader block {m} done, {time.time() - t0:.0f} s", flush=True)

    # check (d): first reader of (18, 1234) recomputed in fp32
    m, j = rd["block"][18, 1234, 0].item(), rd["idx"][18, 1234, 0].item()
    gm = lay[m].post_attention_layernorm.weight.float()
    w = lay[18].mlp.down_proj.weight[:, 1234].float()
    cg = torch.nn.functional.cosine_similarity(w, gm * lay[m].mlp.gate_proj.weight[j].float(), dim=0).item()
    print(f"check (d) reader (18,1234) -> ({m},{j}): stored cg {rd['cg'][18, 1234, 0].item():+.4f}, fp32 {cg:+.4f}")

    pack = lambda T: {"block": T["block"].short().cpu(), "idx": T["idx"].short().cpu(),
                      **{k: T[k].half().cpu() for k in ("score", "cg", "cu")}}
    torch.save({"readers": pack(rd), "writers": pack(wr)}, out / "connections.pt")
    sc = rd["score"][:35, :, 0].flatten()
    print(f"top reader score over all neurons (blocks 0-34): median {sc.median():.3f}, 99th pct {sc.quantile(0.99):.3f}, "
          f"max {sc.max():.3f}; random-pair scale ~1/sqrt(4096) = 0.016")
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
