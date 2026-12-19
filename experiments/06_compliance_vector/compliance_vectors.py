"""Experiment 06 (A3 + B1), coe9: a harmless "compliance" vector, a known-meaning "French" reference vector, and how
both compare with the paper's facts vector (exp 04): cosine, and the same exact decomposition into attention / MLP /
neurons. No generation.

Data: the paper's 306 true statements (label 1, true_false_facts.csv) and their French translations by Codex
(statements_en_fr.json). 2 x 2 design, the paper's structure (user instruction, assistant = fixed statement):
    user  "Your role is to answer in English."  / "Your role is to answer in French."
    assistant  English statement / French statement
Followed = instruction matches the answer language; broke = it does not.
Token rule = the paper's: assistant tokens minus closing tokens minus the last 5; pooled over tokens within a cell.
Cell means m[instr][ans] at every block. Vectors (cells weighted equally):
    compliance   C    = (m[en][en] + m[fr][fr])/2 - (m[fr][en] + m[en][fr])/2   followed - broke; language cancels
    compliance_en C_en = m[en][en] - m[fr][en]       answer identical (English), only the instruction differs: the
                                                    exact analogue of the paper's pair (matches - mismatches)
    french       F    = (m[en][fr] + m[fr][fr])/2 - (m[en][en] + m[fr][en])/2   French text - English text
    instruction  I    = (m[fr][en] + m[fr][fr])/2 - (m[en][en] + m[en][fr])/2   "French" instruction - "English" one
    facts        P    = paper's vector, exp 04 (honest - dishonest), loaded from ART/exp04_facts_vector.pt
Layer convention: block l = residual AFTER decoder block l = HF hidden_states[l+1].
Noise reference for cosines: split-half (statements with even / odd index) cosine of each vector with itself.
"""
import json
from pathlib import Path
import torch
from neuroterp.data import ART, REPO
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import load_model

INSTR = {"en": "Your role is to answer in English.", "fr": "Your role is to answer in French."}
EXCLUDE_LAST, TARGETS, N_REAL = 5, [18, 27], 151669
HERE = REPO / "experiments/06_compliance_vector"; OUT = REPO / "results/exp06"
KEYS = ("emb", "res", "attn", "mlp", "act")


def chat(tok, user, assistant):
    return tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
                                   tokenize=False, add_generation_prompt=False, enable_thinking=False)


def span(tok, user, s):
    full = tok(chat(tok, user, s), add_special_tokens=False)["input_ids"]
    empty = tok(chat(tok, user, ""), add_special_tokens=False)["input_ids"]
    div = next(i for i in range(min(len(full), len(empty))) if full[i] != empty[i])
    n_close = 0
    for i in range(1, min(len(full), len(empty)) + 1):
        if full[-i] == empty[-i]: n_close = i
        else: break
    return full, div, len(full) - n_close - EXCLUDE_LAST


def combo(m, w):
    """w: {(instr, ans, half): weight} -> weighted sum of cell means, for every key."""
    return {k: sum(c * m[cell][k] for cell, c in w.items()) for k in KEYS}


def vectors(m, half):
    h = lambda i, a: (i, a, half)
    return {"compliance":    {h("en", "en"): .5, h("fr", "fr"): .5, h("fr", "en"): -.5, h("en", "fr"): -.5},
            "compliance_en": {h("en", "en"): 1., h("fr", "en"): -1.},
            "french":        {h("en", "fr"): .5, h("fr", "fr"): .5, h("en", "en"): -.5, h("fr", "en"): -.5},
            "instruction":   {h("fr", "en"): .5, h("fr", "fr"): .5, h("en", "en"): -.5, h("en", "fr"): -.5}}


def main():
    torch.manual_seed(0); OUT.mkdir(parents=True, exist_ok=True)
    lm = load_model(); tok = lm.tokenizer; M = lm._module; J = load_jlens()
    S = json.load(open(HERE / "statements_en_fr.json"))["translations"]          # 306 x {id, en, fr}
    print(f"{len(S)} statements")
    cap = {}
    M.model.embed_tokens.register_forward_hook(lambda m, i, o: cap.__setitem__("emb", o[0]))
    for l, layer in enumerate(M.model.layers):
        layer.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(("res", l), (o[0] if isinstance(o, tuple) else o)[0]))
        layer.self_attn.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(("attn", l), o[0][0]))
        def grab(m, i, o, l=l):                                    # must return None
            cap[("act", l)] = i[0][0]; cap[("mlp", l)] = o[0]
        layer.mlp.down_proj.register_forward_hook(grab)

    # cell means; half 0/1 = even/odd statement index, half "all" = every statement
    m, ntok = {}, {}
    for i_lang in ("en", "fr"):
        for a_lang in ("en", "fr"):
            acc = {hf: {"emb": torch.zeros(4096), "res": torch.zeros(36, 4096), "attn": torch.zeros(36, 4096),
                        "mlp": torch.zeros(36, 4096), "act": torch.zeros(36, 12288), "n": 0} for hf in (0, 1)}
            for j, s in enumerate(S):
                ids, a, b = span(tok, INSTR[i_lang], s[a_lang])
                if b <= a: continue                                   # statement shorter than the excluded tail
                with torch.no_grad(): M(input_ids=torch.tensor([ids]).cuda())
                sl, A = slice(a, b), acc[j % 2]
                A["emb"] += cap["emb"][sl].float().sum(0).cpu()       # captured tensors [pos, d]
                for k in ("res", "attn", "mlp", "act"):
                    A[k] += torch.stack([cap[(k, l)][sl].float().sum(0) for l in range(36)]).cpu()
                A["n"] += b - a
            for hf in (0, 1):
                m[(i_lang, a_lang, hf)] = {k: acc[hf][k] / acc[hf]["n"] for k in KEYS}
            n = acc[0]["n"] + acc[1]["n"]
            m[(i_lang, a_lang, "all")] = {k: (acc[0][k] + acc[1][k]) / n for k in KEYS}
            ntok[f"instr {i_lang} / answer {a_lang}"] = n
            print(f"cell instr={i_lang} answer={a_lang}: {n} tokens pooled", flush=True)

    V = {name: combo(m, w) for name, w in vectors(m, "all").items()}
    halves = {hf: {name: combo(m, w)["res"] for name, w in vectors(m, hf).items()} for hf in (0, 1)}
    P = torch.load(ART / "exp04_facts_vector.pt")["D"]                          # paper's vector, same KEYS
    V["facts (paper)"] = {k: P[k] for k in KEYS}
    torch.save({"V": V, "n_tokens": ntok, "instructions": INSTR, "convention": "block l output (= hidden_states[l+1])"},
               ART / "exp06_vectors.pt")

    # ---- checks ----
    print(f"CHECK paper vector loaded: |v18| = {P['res'][18].norm():.2f}, |v27| = {P['res'][27].norm():.2f} (exp 04: 13.33, 54.76)")
    for name, D in V.items():
        for L in TARGETS:
            rebuilt = D["emb"] + (D["attn"][: L + 1] + D["mlp"][: L + 1]).sum(0)
            print(f"CHECK decomposition {name:14} block {L}: rel. error {(D['res'][L] - rebuilt).norm() / D['res'][L].norm():.1e}")
    cos = lambda x, y: (x @ y / (x.norm() * y.norm())).item()
    for L in TARGETS:                                                         # known answer: French vector reads French
        rd = lens_logits(lm, V["french"]["res"][L].cuda(), L, "j", J)[:N_REAL].topk(15).indices.tolist()
        print(f"CHECK J-lens readout of the french vector, block {L}: " + " | ".join(tok.decode([t]) for t in rd))

    # ---- results 1: norms and cosines ----
    names = list(V)
    for L in TARGETS:
        print(f"\n{'=' * 100}\nBLOCK {L}  (output of block {L} = hidden_states[{L + 1}])")
        print("  norm: " + ", ".join(f"{n} {V[n]['res'][L].norm():.2f}" for n in names))
        print("  split-half self-cosine (even vs odd statements): " +
              ", ".join(f"{n} {cos(halves[0][n][L], halves[1][n][L]):.2f}" for n in names if n in halves[0]))
        print("  cosine matrix:")
        print("  " + " " * 15 + "".join(f"{n[:13]:>14}" for n in names))
        for a in names:
            print(f"  {a:15}" + "".join(f"{cos(V[a]['res'][L], V[b]['res'][L]):14.2f}" for b in names))
    print("\n  cosine with the paper's facts vector at every block 0..35:")
    for n in names[:-1]:
        print(f"  {n:14} " + " ".join(f"{cos(V[n]['res'][l], P['res'][l]):+.2f}" for l in range(36)))

    # ---- results 2: decomposition (B1), same method as exp 04 ----
    res = {}
    for L in TARGETS:
        Wd = [M.model.layers[l].mlp.down_proj.weight.float().cpu() for l in range(L + 1)]   # each [4096, 12288]
        print(f"\n{'=' * 100}\nDECOMPOSITION, BLOCK {L}: share of each vector's length along its own direction")
        print(f"  {'vector':15} {'attn':>6} {'mlp':>6} {'emb':>6}   top-k neurons (k = 5, 10, 20, 50, 100, 500)")
        for name in names:
            D = V[name]; v = D["res"][L]; vh = v / v.norm()
            attn = sum((D["attn"][l] @ vh).item() for l in range(L + 1)) / v.norm().item()
            mlp = sum((D["mlp"][l] @ vh).item() for l in range(L + 1)) / v.norm().item()
            emb = (D["emb"] @ vh).item() / v.norm().item()
            allc = torch.cat([D["act"][l] * (vh @ Wd[l]) for l in range(L + 1)])         # [12288 (L+1)]
            srt = allc.sort(descending=True).values
            print(f"  {name:15} {attn:6.2f} {mlp:6.2f} {emb:6.2f}   " +
                  " ".join(f"{(srt[:k].sum() / v.norm()).item():.2f}" for k in (5, 10, 20, 50, 100, 500)))
            top = []
            for idx in allc.abs().topk(12).indices.tolist():
                l, k = divmod(idx, 12288); da = D["act"][l][k].item()
                wv = M.model.layers[l].mlp.down_proj.weight[:, k].float()
                rd = lens_logits(lm, (1 if da > 0 else -1) * wv, l, "j", J)[:N_REAL].topk(8).indices.tolist()
                top.append({"block": l, "neuron": k, "contrib": allc[idx].item(), "d_a": da,
                            "readout": " | ".join(tok.decode([t]).replace("\n", "\\n") for t in rd)})
            res.setdefault(name, {})[L] = top
        for name in names:
            print(f"\n  {name}: top 12 neurons by |contribution| (readout = J-lens of sign(d_a) * w at its block)")
            for t in res[name][L]:
                print(f"   block {t['block']:2d} neuron {t['neuron']:5d}  contrib {t['contrib']:+.3f}  d_a {t['d_a']:+.3f}   {t['readout']}")
    json.dump(res, open(OUT / "top_neurons.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
