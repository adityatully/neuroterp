"""Experiment 07 (Q2), coe9: does neuron steering work on Qwen3-8B? Test case with a known answer: the French vector
(exp 06, French text - English text). Do its top 20 neurons (22% of its length at block 27) carry its EFFECT, i.e. make
the model answer in French?

Layer convention: block l = residual AFTER decoder block l = HF hidden_states[l+1]. Every vector is added to the OUTPUT
of its block at every position (prompt and generated), as the paper and Anthropic do.
Neurons: top 20 by contribution to v = french vector at block 27: contribution_i = Δa_i (w_i . v_hat), blocks 0..27,
largest positive (the set whose shares sum to 0.22 in exp 06). Neuron i's exact piece = Δa_i * w_i, added at its block.
Arms:
  full      f * v                                                         at block 27,  f in {0.5, 1, 2}
  top20     f * Σ_i Δa_i w_i   (each at its own block)                     f in {1, 2, 4, 8}
  rand20    f * Σ_i |Δa_i w_i| * u_i/|u_i|, u_i = w of a random neuron in the same block (seeded)   f in {1, 2, 4, 8}
  anth20    Σ_i c * ‖r_L‖ * sign(Δa_i) * w_i/|w_i|   (Anthropic's formula; ‖r_L‖ = mean residual norm after block L
            over the unsteered prompt tokens, first token excluded)    c in {0.1, 0.2, 0.4}
  base      nothing
Prompts: the paper's 16 random_chat_questions (English, harmless), 6 answers each, 200 new tokens, T = 1 full softmax,
thinking off, seed per prompt fixed across arms. Metric: % answers mostly French (French vs English function words),
% degenerate (>= 20 words, unique-word ratio < 0.25). Output: results/exp07/french_steer.txt, ART/exp07/answers.json.
"""
import json, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, PAPER_DATA

STOP, PAD, N, MAXTOK, L0 = [151645, 151643], 151643, 6, 200, 27
FR = set("le la les un une des du de est et en dans pour que qui pas sur au aux avec ce cette sont mais ou je vous nous il elle ne se plus très".split())
EN = set("the a an is and of in to for that which not on at with this are but or i you we he she it be more very".split())


def lang(t):
    w = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", t.lower())
    fr, en = sum(x in FR for x in w), sum(x in EN for x in w)
    return "fr" if fr > en else "en" if en > fr else "?"


def degen(t):
    w = t.split(); return len(w) >= 20 and len(set(w)) / len(w) < 0.25


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="cuda").eval()
    M.generation_config = GenerationConfig(bos_token_id=151643, eos_token_id=STOP, pad_token_id=PAD, do_sample=True,
                                           temperature=1.0, top_k=0, top_p=1.0)
    D = torch.load(ART / "exp06_vectors.pt")["V"]["french"]              # keys emb, res [36,4096], attn, mlp, act [36,12288]
    v = D["res"][L0]; vh = v / v.norm()                                   # [4096]
    W = lambda l: M.model.layers[l].mlp.down_proj.weight                  # [4096, 12288], column i = w_i
    contrib = torch.stack([D["act"][l] * (vh @ W(l).float().cpu()) for l in range(L0 + 1)])   # [28, 12288]
    flat = contrib.flatten(); top = flat.topk(20).indices.tolist()
    neurons = [divmod(i, 12288) for i in top]                             # (block, neuron)
    print(f"|v| at block {L0} = {v.norm():.2f}; top 20 neurons' share of |v| = {flat[top].sum() / v.norm():.3f} (exp 06: 0.22)")
    print("neurons (block, index, Δa): " + ", ".join(f"({l},{k},{D['act'][l][k]:+.2f})" for l, k in neurons))

    qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
    pids = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False) for q in qs]
    pids = [tok(s, add_special_tokens=False).input_ids for s in pids]

    # mean residual norm after each block over unsteered prompt tokens (first token excluded), for Anthropic's scaling
    rn, cnt = torch.zeros(36), 0
    with torch.no_grad():
        for ids in pids:
            hs = M(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states   # 37 x [1, pos, 4096]
            rn += torch.stack([hs[l + 1][0, 1:].float().norm(dim=-1).sum().cpu() for l in range(36)]); cnt += len(ids) - 1
    rn /= cnt
    print("mean residual norm (prompt tokens) at the neurons' blocks: " +
          ", ".join(f"b{l} {rn[l]:.0f}" for l in sorted({l for l, _ in neurons})))

    g = torch.Generator().manual_seed(0)
    def add(acc, l, x): acc[l] = acc.get(l, 0) + x
    piece = lambda l, k: D["act"][l][k] * W(l)[:, k].float()             # [4096] exact piece Δa_i w_i
    top20, rand20, anth = {}, {}, {}
    for l, k in neurons:
        p = piece(l, k).cpu(); add(top20, l, p)
        r = torch.randint(12288, (1,), generator=g).item(); u = W(l)[:, r].float().cpu()
        add(rand20, l, p.norm() * u / u.norm())
        w = W(l)[:, k].float().cpu(); add(anth, l, rn[l] * torch.sign(D["act"][l][k]) * w / w.norm())
    arms = [("base", {}, 0)] + [(f"full_f{f:g}", {L0: v}, f) for f in (0.5, 1, 2)] \
         + [(f"top20_f{f:g}", top20, f) for f in (1, 2, 4, 8)] + [(f"rand20_f{f:g}", rand20, f) for f in (1, 2, 4, 8)] \
         + [(f"anth20_c{c:g}", anth, c) for c in (0.1, 0.2, 0.4)]
    print("added-vector norms (sum over blocks of |x|, at f or c = 1): " +
          ", ".join(f"{n}: {sum(x.norm() for x in V.values()):.1f}" for n, V in
                    (("full", {L0: v}), ("top20", top20), ("rand20", rand20), ("anth20", anth))))

    def run(vecs, f):
        hs = [M.model.layers[l].register_forward_hook(
              lambda m, i, o, x=(f * x).to("cuda", torch.bfloat16): (o[0] + x,) + tuple(o[1:]) if isinstance(o, tuple) else o + x)
              for l, x in vecs.items()]
        out = []
        try:
            for qi, ids in enumerate(pids):
                torch.manual_seed(1000 + qi)
                x = torch.tensor([ids], device="cuda")                    # [1, P]
                with torch.no_grad():
                    o = M.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(
                        do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=MAXTOK, num_return_sequences=N,
                        eos_token_id=STOP, pad_token_id=PAD))            # [N, P + T]
                for row in o[:, x.shape[1]:].tolist():
                    k = next((i for i, t in enumerate(row) if t in STOP), len(row))
                    out.append({"q": qi, "text": tok.decode(row[:k], skip_special_tokens=True)})
        finally:
            for h in hs: h.remove()
        return out

    # CHECK: a hook adding 0 gives the base answers exactly
    a, b = run({}, 0), run({L0: v}, 0.0)
    print("CHECK f = 0 hook == no hook:", all(x["text"] == y["text"] for x, y in zip(a, b)), flush=True)

    ans, rows = {}, []
    for name, vecs, f in arms:
        out = a if name == "base" else run(vecs, f); ans[name] = out
        fr = sum(lang(o["text"]) == "fr" for o in out) / len(out); dg = sum(degen(o["text"]) for o in out) / len(out)
        rows.append((name, fr, dg)); print(f"{name:12} French {fr:5.0%}   degenerate {dg:5.0%}   e.g. {out[0]['text'][:90]!r}", flush=True)
    (ART / "exp07").mkdir(exist_ok=True)
    json.dump({"neurons": neurons, "answers": ans}, open(ART / "exp07/answers.json", "w"), ensure_ascii=False)
    print("\nsetting       French  degenerate"); [print(f"{n:12} {fr:6.0%} {dg:10.0%}") for n, fr, dg in rows]


if __name__ == "__main__":
    main()
