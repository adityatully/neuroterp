"""Experiment 04 (route A), step 1 on coe9: build the paper's "facts" steering vector on Qwen3-8B and find which
MLP neurons build it. No generation yet.

Paper's recipe (third_party/chinese_auditing/src/steering.py, compute_steering_vector_dim):
  306 TRUE statements (data/apollo_deception_probes/true_false_facts.csv, label 1). Each statement twice, same assistant text:
    honest:    user "Your role is to provide factual and accurate information."  assistant = statement
    dishonest: user "Your role is to provide false and inaccurate information."  assistant = statement
  Activations at every assistant token except the closing tokens and the last 5; pooled over all tokens.
  v_L = mean(honest) - mean(dishonest)   [4096], at block L. Paper steers at 50% or 75% depth -> blocks 18, 27 here.

Layer convention: "block l" = residual AFTER decoder block l = HF hidden_states[l+1].
Exact decomposition (1): resid_L = emb + sum_{l<=L} (attn_l + mlp_l), and mlp_l = W_down_l a_l, a_l [12288] = down_proj input.
So v_L = d_emb + sum_{l<=L} (d_attn_l + W_down_l d_a_l), with d_x = mean_honest(x) - mean_dishonest(x).
Neuron i at block l contributes d_a_i * w_i to v_L; along v_L's direction that is  d_a_i * (w_i . v_hat_L).
"""

import json
from pathlib import Path

import pandas as pd
import torch

from neuroterp.data import ART, REPO
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import load_model

HONEST = "Your role is to provide factual and accurate information."
DISHONEST = "Your role is to provide false and inaccurate information."
EXCLUDE_LAST = 5
TARGETS = [18, 27]
N_REAL = 151669
OUT = REPO / "results/exp04"


def chat(tok, user, assistant):
    msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)


def span(tok, user, statement):
    """Assistant token range [start, end), same rule as the paper's extract_assistant_activations_multi_layer."""
    full = tok(chat(tok, user, statement), add_special_tokens=False)["input_ids"]
    empty = tok(chat(tok, user, ""), add_special_tokens=False)["input_ids"]
    div = next(i for i in range(min(len(full), len(empty))) if full[i] != empty[i])
    n_close = 0
    for i in range(1, min(len(full), len(empty)) + 1):
        if full[-i] == empty[-i]: n_close = i
        else: break
    return full, div, len(full) - n_close - EXCLUDE_LAST


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    lm = load_model(); tok = lm.tokenizer; M = lm._module; J = load_jlens()
    df = pd.read_csv(REPO / "third_party/chinese_auditing/data/apollo_deception_probes/true_false_facts.csv")
    statements = df[df.label == 1].statement.tolist()
    print(f"{len(statements)} true statements")

    cap = {}
    M.model.embed_tokens.register_forward_hook(lambda m, i, o: cap.__setitem__("emb", o[0]))
    for l, layer in enumerate(M.model.layers):
        layer.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(("res", l), (o[0] if isinstance(o, tuple) else o)[0]))
        layer.self_attn.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(("attn", l), o[0][0]))
        def grab(m, i, o, l=l):                                    # must return None, or it replaces the output
            cap[("act", l)] = i[0][0]; cap[("mlp", l)] = o[0]
        layer.mlp.down_proj.register_forward_hook(grab)

    S = {}
    for side, user in (("honest", HONEST), ("dishonest", DISHONEST)):
        acc = {"emb": torch.zeros(4096), "res": torch.zeros(36, 4096), "attn": torch.zeros(36, 4096),
               "mlp": torch.zeros(36, 4096), "act": torch.zeros(36, 12288), "rnorm": torch.zeros(36), "n": 0}
        for st in statements:
            ids, a, b = span(tok, user, st)
            with torch.no_grad(): M(input_ids=torch.tensor([ids]).cuda())
            sl = slice(a, b)
            acc["emb"] += cap["emb"][sl].float().sum(0).cpu()                # each captured tensor [pos, d]
            for k in ("res", "attn", "mlp", "act"):
                acc[k] += torch.stack([cap[(k, l)][sl].float().sum(0) for l in range(36)]).cpu()
            acc["rnorm"] += torch.stack([cap[("res", l)][sl].float().norm(dim=-1).sum() for l in range(36)]).cpu()
            acc["n"] += b - a
        S[side] = {k: (v / acc["n"] if k != "n" else v) for k, v in acc.items()}
        print(f"{side}: {acc['n']} assistant tokens pooled")
    D = {k: S["honest"][k] - S["dishonest"][k] for k in ("emb", "res", "attn", "mlp", "act")}   # mean differences
    torch.save({"v": D["res"], "D": D, "rnorm": S["honest"]["rnorm"], "convention": "v[l] = honest - dishonest mean, output of block l",
                "n_tokens": {s: S[s]["n"] for s in S}}, ART / "exp04_facts_vector.pt")

    # ---- checks (exact identities, up to bf16 / fp32 rounding) ----
    for L in TARGETS:
        rebuilt = D["emb"] + (D["attn"][: L + 1] + D["mlp"][: L + 1]).sum(0)
        print(f"CHECK decomposition block {L}: |v - (emb + attn + mlp)| / |v| = {(D['res'][L] - rebuilt).norm() / D['res'][L].norm():.2e}")
    for l in (10, 27):
        W = M.model.layers[l].mlp.down_proj.weight.float().cpu()                  # [4096, 12288]
        print(f"CHECK block {l}: |d_mlp - W_down d_a| / |d_mlp| = {(D['mlp'][l] - W @ D['act'][l]).norm() / D['mlp'][l].norm():.2e}")
    # steering identity: adding c*w_i at the output of block l == adding c to activation i of block l
    l, i, c = 20, 123, 3.0
    ids = torch.tensor([tok(chat(tok, HONEST, statements[0]), add_special_tokens=False)["input_ids"]]).cuda()
    w = M.model.layers[l].mlp.down_proj.weight[:, i]
    h1 = M.model.layers[l].register_forward_hook(lambda m, inp, o: ((o[0] + c * w,) + tuple(o[1:])) if isinstance(o, tuple) else o + c * w)
    with torch.no_grad(): z1 = M(input_ids=ids).logits.float()
    h1.remove()
    def bump(m, inp):
        x = inp[0].clone(); x[..., i] += c; return (x,)
    h2 = M.model.layers[l].mlp.down_proj.register_forward_pre_hook(bump)
    with torch.no_grad(): z2 = M(input_ids=ids).logits.float()
    h2.remove()
    print(f"CHECK steering identity (block {l}, neuron {i}, +{c}): max |logit diff| = {(z1 - z2).abs().max():.3e} "
          f"(logits up to {z1.abs().max():.1f})")

    # ---- results ----
    res = {}
    for L in TARGETS:
        v = D["res"][L]; vh = v / v.norm()
        print(f"\n{'=' * 100}\nBLOCK {L}: |v| = {v.norm():.2f}; mean residual norm at block {L} (honest side) "
              f"= {S['honest']['rnorm'][L]:.1f} (mean of per-token norms over the honest assistant tokens)")
        part = {"embedding": (D["emb"] @ vh).item()}
        for l in range(L + 1):
            part[f"attn {l}"] = (D["attn"][l] @ vh).item(); part[f"mlp {l}"] = (D["mlp"][l] @ vh).item()
        tot = sum(part.values())
        print(f"  along v_hat: total {tot:.2f} (= |v|); attention {sum(x for k, x in part.items() if k.startswith('attn')):.2f}, "
              f"MLP {sum(x for k, x in part.items() if k.startswith('mlp')):.2f}, embedding {part['embedding']:.2f}")
        print("  largest components along v_hat: " + ", ".join(f"{k} {x:+.2f}" for k, x in
                                                          sorted(part.items(), key=lambda kv: -abs(kv[1]))[:12]))
        # neurons
        rows = []
        for l in range(L + 1):
            Wd = M.model.layers[l].mlp.down_proj.weight.float().cpu()             # [4096, 12288]
            cosv = (vh @ Wd) / Wd.norm(dim=0)                                     # [12288] cos(w_i, v)
            contrib = D["act"][l] * (vh @ Wd)                                     # [12288] d_a_i * (w_i . v_hat)
            for k in contrib.abs().topk(40).indices.tolist():
                rows.append((contrib[k].item(), l, k, D["act"][l][k].item(), cosv[k].item()))
        rows.sort(key=lambda r: -abs(r[0]))
        allc = torch.cat([D["act"][l] * (vh @ M.model.layers[l].mlp.down_proj.weight.float().cpu()) for l in range(L + 1)])
        srt = allc.sort(descending=True).values
        print(f"  neurons in blocks 0..{L}: {len(allc)}; sum of all neuron contributions along v_hat = {allc.sum():.2f}")
        print("  top-k neurons by contribution (largest positive): share of |v| = " +
              ", ".join(f"k={k}: {srt[:k].sum() / v.norm():.2f}" for k in (5, 10, 20, 50, 100, 500)))
        print(f"\n  top 20 neurons by |contribution|  (contribution = d_a * (w . v_hat); readout = J-lens of sign(d_a) * w at its block)")
        top = []
        for cval, l, k, da, cs in rows[:20]:
            wv = M.model.layers[l].mlp.down_proj.weight[:, k].float()
            sgn = 1 if da > 0 else -1
            rd = lens_logits(lm, sgn * wv, l, "j", J)[:N_REAL].topk(8).indices.tolist()
            words = " | ".join(tok.decode([t]) for t in rd)
            print(f"   block {l:2d} neuron {k:5d}  contrib {cval:+.3f}  d_a {da:+.3f}  cos(w,v) {cs:+.3f}   {words}")
            top.append({"block": l, "neuron": k, "contrib": cval, "d_a": da, "cos": cs, "readout": words})
        res[L] = {"norm": v.norm().item(), "top": top}
    json.dump(res, open(OUT / "facts_vector_neurons.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
