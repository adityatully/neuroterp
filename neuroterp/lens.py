"""Logit lens and J-lens readouts for Qwen3-8B."""

import torch
import torch.nn.functional as F

from .data import ART

JLENS = ART / "lenses/qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt"


def load_jlens(device="cpu"):
    """{l: J_l [4096, 4096] fp16} for l = 0..34.

    Layer convention: J_l maps the OUTPUT of decoder block l (model.get_resid(...)[l], HF hidden_states[l + 1])
    to the output of block 35, before the final norm. Column form: h_final ~ J_l @ h. (Row form in the
    Neuronpedia code: h @ J_l.T.) There is no J_35: at the last block the J-lens is the logit lens.
    Fitted on plain wikitext (461 prompts, 128 tokens), not on chat text.
    """
    d = torch.load(JLENS, map_location=device, weights_only=True)
    assert d["d_model"] == 4096 and list(d["source_layers"]) == list(range(35))
    return d["J"]


@torch.no_grad()
def unembed(lm, h):
    """lm_head(final_norm(h)) in fp32. h [..., 4096] -> logits [..., 151936].

    RMSNorm written out: h / rms(h) * gain. Rows 151669+ of lm_head are padding, not real tokens.
    """
    norm, W_U = lm._module.model.norm, lm._module.lm_head.weight     # gain [4096], W_U [151936, 4096]
    h = h.to(W_U.device).float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon) * norm.weight.float()
    return F.linear(h, W_U.float())


@torch.no_grad()
def lens_logits(lm, h, layer, lens="logit", J=None):
    """h [..., 4096] = residual after block `layer` -> fp32 logits [..., 151936].
    lens="logit": unembed(h).   lens="j": unembed(J_layer @ h), J from load_jlens(); layer 35 uses J = I."""
    assert lens in ("logit", "j"), lens
    if lens == "j" and layer != 35:
        A = J[layer].to(lm._module.lm_head.weight.device).float()       # [4096, 4096]
        h = h.to(A.device).float() @ A.T                               # row form of J @ h, works for any batch shape
    return unembed(lm, h)


def lens_readout(lm, h, layer, lens="logit", J=None, k=20):
    """Top-k [(token string, logit)] for ONE residual vector h [4096]."""
    assert h.ndim == 1, h.shape
    v, i = lens_logits(lm, h, layer, lens, J).topk(k)
    return [(lm.tokenizer.decode([t]), round(x, 2)) for t, x in zip(i.tolist(), v.tolist())]
