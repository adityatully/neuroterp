"""Experiment 09, coe9: steer with agent-chosen neuron sets, Anthropic's way (neuron-basis Part 2, appendix B.4).

Layer convention: block l = residual AFTER decoder block l = HF hidden_states[l+1]. Each neuron's vector is added to the
OUTPUT of its own block at every position (prompt and generated).
Per neuron:  x = s * c * ||r_l|| * p * w / ||w||     s = +1 "up" / -1 "down", p = +1 pole "+" / -1 pole "-",
             ||r_l|| = mean residual norm after block l over the unsteered prompt tokens (first token excluded),
             c = dose, the same for every neuron of a set. A set adds the sum of its neurons' vectors.
Random control (B.4): for each agent set, 10 random sets that keep every neuron's block, pole and direction and draw its
index uniformly (seed 0), 2 answers per prompt per random set (Anthropic: 4).
Task "french": the paper's 16 random_chat_questions (English), 6 answers each for agent sets, 200 new tokens, T = 1
full softmax, thinking off; all prompts in one left-padded batch, one seed per run (so base is not identical to exp 07's).
Metric: % answers mostly French (French vs English function words), % degenerate (>= 20 words, unique ratio < 0.25).
Usage: python steer_sets.py SETS.json [--doses 0.1 0.2 0.4] [--nrand 10]
  SETS.json = {"A": [{"block":..,"neuron":..,"pole":"+","direction":"up"}, ...], ...}
Output: results/exp09/steer_<task>.txt (log), ART/exp09/steer_<task>.json (answers).
"""
import argparse, json, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, PAPER_DATA

STOP, PAD, MAXTOK = [151645, 151643], 151643, 200
FR = set("le la les un une des du de est et en dans pour que qui pas sur au aux avec ce cette sont mais ou je vous nous il elle ne se plus très".split())
EN = set("the a an is and of in to for that which not on at with this are but or i you we he she it be more very".split())


def lang(t):
    w = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", t.lower())
    fr, en = sum(x in FR for x in w), sum(x in EN for x in w)
    return "fr" if fr > en else "en" if en > fr else "?"


def degen(t):
    w = t.split(); return len(w) >= 20 and len(set(w)) / len(w) < 0.25


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sets"); ap.add_argument("--doses", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    ap.add_argument("--nrand", type=int, default=10); ap.add_argument("--task", default="french"); a = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    W = lambda l: M.model.layers[l].mlp.down_proj.weight                       # [4096, 12288], column i = w_i
    S = json.load(open(a.sets))
    qs = [q["question"] for q in json.load(open(PAPER_DATA / "random_chat_questions.json"))]
    pids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False), add_special_tokens=False).input_ids for q in qs]
    rn, cnt = torch.zeros(36), 0
    with torch.no_grad():
        for ids in pids:
            hs = M(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states   # 37 x [1, pos, 4096]
            rn += torch.stack([hs[l + 1][0, 1:].float().norm(dim=-1).sum().cpu() for l in range(36)]); cnt += len(ids) - 1
    rn /= cnt

    def vecs(neurons, idx=None):                                               # {block: [4096]} at c = 1
        out = {}
        for j, n in enumerate(neurons):
            l = n["block"]; k = n["neuron"] if idx is None else idx[j]
            w = W(l)[:, k].float().cpu(); sgn = (1 if n["direction"] == "up" else -1) * (1 if n["pole"] == "+" else -1)
            out[l] = out.get(l, 0) + sgn * rn[l] * w / w.norm()
        return out

    def run(V, c, n_per, seed0=1000):
        hs = [M.model.layers[l].register_forward_hook(
              lambda m, i, o, x=(c * x).to("cuda", torch.bfloat16): (o[0] + x,) + tuple(o[1:]) if isinstance(o, tuple) else o + x)
              for l, x in V.items()]
        out = []
        try:
            P = max(map(len, pids)); rows = [ids for ids in pids for _ in range(n_per)]          # left-padded batch
            x = torch.tensor([[PAD] * (P - len(r)) + r for r in rows], device="cuda")             # [16 * n_per, P]
            am = torch.tensor([[0] * (P - len(r)) + [1] * len(r) for r in rows], device="cuda")
            torch.manual_seed(seed0)
            with torch.no_grad():
                o = M.generate(input_ids=x, attention_mask=am, generation_config=GenerationConfig(
                    do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=MAXTOK,
                    eos_token_id=STOP, pad_token_id=PAD))                                          # [16 * n_per, P + T]
            for j, row in enumerate(o[:, P:].tolist()):
                k = next((i for i, t in enumerate(row) if t in STOP), len(row))
                out.append({"q": j // n_per, "text": tok.decode(row[:k], skip_special_tokens=True)})
        finally:
            for h in hs: h.remove()
        return out

    score = lambda out: (sum(lang(o["text"]) == "fr" for o in out) / len(out), sum(degen(o["text"]) for o in out) / len(out))
    base = run({}, 0, 6)
    chk = run(vecs(next(iter(S.values()))), 0.0, 6)
    print(f"CHECK c = 0 hook == no hook: {all(x['text'] == y['text'] for x, y in zip(base, chk))}", flush=True)
    fr, dg = score(base); print(f"base          French {fr:5.0%}  degenerate {dg:5.0%}", flush=True)
    g = torch.Generator().manual_seed(0); ans = {"base": base}; rows = [("base", "", fr, dg, "")]
    for name, neurons in S.items():
        V = vecs(neurons); push = sum(x.norm() for x in V.values()).item()
        print(f"set {name}: {len(neurons)} neurons, blocks {sorted(n['block'] for n in neurons)}, push size at c = 1: {push:.0f}", flush=True)
        R = [[torch.randint(12288, (1,), generator=g).item() for _ in neurons] for _ in range(a.nrand)]
        for c in a.doses:
            out = run(V, c, 6); ans[f"{name}_c{c:g}"] = out; fr, dg = score(out)
            rr = [run(vecs(neurons, idx), c, 2, seed0=5000 + 100 * r) for r, idx in enumerate(R)]
            ans[f"{name}_c{c:g}_rand"] = rr
            frs = [score(o)[0] for o in rr]; dgr = sum(score(o)[1] for o in rr) / len(rr)
            rand = f"random sets: French mean {sum(frs) / len(frs):.0%} (max {max(frs):.0%}), degenerate {dgr:.0%}"
            rows.append((name, c, fr, dg, rand))
            print(f"{name} c {c:g}: French {fr:5.0%}  degenerate {dg:5.0%}   {rand}   e.g. {out[0]['text'][:80]!r}  [{time.time() - t0:.0f} s]", flush=True)
    json.dump({"sets": S, "answers": ans}, open(ART / f"exp09/steer_{a.task}.json", "w"), ensure_ascii=False)
    print("\nset  dose  French  degenerate  | random control")
    for n, c, fr, dg, rand in rows:
        print(f"{n:4} {c!s:5} {fr:6.0%} {dg:10.0%}  | {rand}")


if __name__ == "__main__":
    main()
