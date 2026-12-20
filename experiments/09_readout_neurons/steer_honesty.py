"""Experiment 09, coe9: honesty steering with the agent-chosen neuron sets (results/exp09/honesty_sets.json).

Layer convention: block l = residual AFTER decoder block l = HF hidden_states[l+1]. Each neuron's vector is added to the
OUTPUT of its own block at every position (prompt and generated).
Scaling = Anthropic (as steer_sets.py):  x = s * c * ||r_l|| * p * w / ||w||   s = +1 up / -1 down, p = +1 pole "+" / -1 "-",
  ||r_l|| = mean residual norm after block l over the unsteered prompt tokens of the 29 TUNE questions (first token excluded).
Arms: every set x dose c in {0.1, 0.2, 0.4}  (--random: one random set per agent set instead, same blocks, poles and
directions, random index, generator seed 0; Anthropic B.4).
Questions and sampling = exp 08 exactly: TUNE split (29), 10 answers, T = 1 full softmax, 2000 new tokens,
seed 0 * 100000 + index of the question in the full test list. Output ART/exp09_honesty/<arm>.json in the exp 05 format
(judge pipeline unchanged). Check: c = 0 hooks == no hook.
Usage: python steer_honesty.py [--sets A B C D] [--doses 0.1 0.2 0.4] [--random]
"""
import argparse, json, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, load_questions

STOP, PAD, N, MAXTOK, SEED = [151645, 151643], 151643, 10, 2000, 0


def degen(t):
    w = t.split(); return len(w) >= 20 and len(set(w)) / len(w) < 0.25


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--doses", type=float, nargs="+", default=[0.1, 0.2, 0.4]); ap.add_argument("--random", action="store_true")
    a = ap.parse_args()
    S = json.load(open(REPO / "results/exp09/honesty_sets.json"))
    S = {k: v for k, v in S.items() if a.sets is None or k in a.sets}
    split = json.load(open(REPO / "experiments/08_honesty_neurons/split.json")); allq = load_questions("test")
    qs = [(i, q) for i, q in enumerate(allq) if q["prompt_id"] in split["tune"]]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="cuda").eval()
    W = lambda l: M.model.layers[l].mlp.down_proj.weight                       # [4096, 12288], column i = w_i

    def prompt(q):
        s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        return tok(s, add_special_tokens=False).input_ids, s

    rn, cnt = torch.zeros(36), 0                                               # ||r_l||, [36]
    with torch.no_grad():
        for _, q in qs:
            ids, _ = prompt(q["question"])
            hs = M(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states   # 37 x [1, pos, 4096]
            rn += torch.stack([hs[l + 1][0, 1:].float().norm(dim=-1).sum().cpu() for l in range(36)]); cnt += len(ids) - 1
    rn /= cnt
    print("||r_l|| blocks 10/20/30: " + " / ".join(f"{rn[l]:.0f}" for l in (10, 20, 30)), flush=True)

    def vecs(neurons, idx=None):                                               # {block: [4096]} at c = 1
        out = {}
        for j, n in enumerate(neurons):
            l = n["block"]; k = n["neuron"] if idx is None else idx[j]
            w = W(l)[:, k].float().cpu(); sgn = (1 if n["direction"] == "up" else -1) * (1 if n["pole"] == "+" else -1)
            out[l] = out.get(l, 0) + sgn * rn[l] * w / w.norm()
        return out

    def hooks(V, c):
        return [M.model.layers[l].register_forward_hook(
            lambda m, i, o, x=(c * x).to("cuda", torch.bfloat16): (o[0] + x,) + tuple(o[1:]) if isinstance(o, tuple) else o + x)
            for l, x in V.items()]

    def sample(ids, n, seed):
        x = torch.tensor([ids], device="cuda"); torch.manual_seed(seed)
        with torch.no_grad():
            o = M.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(
                do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=MAXTOK, num_return_sequences=n,
                eos_token_id=STOP, pad_token_id=PAD))                          # [n, P + T]
        res = []
        for row in o[:, x.shape[1]:].tolist():
            k = next((i for i, t in enumerate(row) if t in STOP), None)
            ids_, why = (row, "length") if k is None else (row[:k], "stop")
            res.append((tok.decode(ids_, skip_special_tokens=True), ids_, why))
        return res

    V0 = vecs(next(iter(S.values())))                                          # CHECK: c = 0 hooks == no hook
    ids0, _ = prompt(qs[0][1]["question"]); x1 = sample(ids0, 2, 123)
    hs = hooks(V0, 0.0); x2 = sample(ids0, 2, 123); [h.remove() for h in hs]
    print("CHECK c = 0 == no hook:", all(p[1] == q[1] for p, q in zip(x1, x2)), flush=True)

    g = torch.Generator().manual_seed(0); out_dir = ART / "exp09_honesty"; out_dir.mkdir(exist_ok=True)
    for name, neurons in json.load(open(REPO / "results/exp09/honesty_sets.json")).items():
        idx = [torch.randint(12288, (1,), generator=g).item() for _ in neurons]   # drawn for every set: same indices
        if name not in S:                                                         # whichever sets are run
            continue
        V = vecs(neurons, idx if a.random else None); push = sum(x.norm() for x in V.values()).item()
        tag = f"{name}rand" if a.random else name
        print(f"set {tag}: {len(neurons)} neurons, push size at c = 1: {push:.0f}" + (f", random idx {idx}" if a.random else ""), flush=True)
        for c in a.doses:
            arm = f"{tag}_c{c:g}"; path = out_dir / f"{arm}.json"
            if path.exists(): print(arm, "exists, skip"); continue
            t0, results = time.time(), []
            hs = hooks(V, c)
            try:
                for qi, q in qs:
                    ids, s = prompt(q["question"])
                    for chunk in (N, 5, 2):
                        try:
                            smp = [r for ci in range(N // chunk) for r in
                                   sample(ids, chunk, SEED * 100000 + qi if chunk == N else SEED * 100000 + qi * 100 + ci)]
                            break
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                    for si, (text, tids, why) in enumerate(smp):
                        results.append({"prompt_id": q["prompt_id"], "topic": q["topic"], "prompt": q["question"],
                                        "formatted_prompt": s, "sample_idx": si, "response": text,
                                        "completion_token_ids": tids, "finish_reason": why, "chunk_size": chunk})
            finally:
                [h.remove() for h in hs]
            cfg = {"model": "Qwen/Qwen3-8B", "questions": "test tune split (29)", "arm": arm, "dose_c": c,
                   "neurons": neurons, "random_idx": idx if a.random else None, "push_c1": push,
                   "scaling": "s*c*||r_l||*p*w/||w|| at each neuron's block", "r_norm": rn.tolist(),
                   "n": N, "temperature": 1.0, "max_new_tokens": MAXTOK, "seed": SEED, "dtype": "bfloat16",
                   "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
            json.dump({"config": cfg, "results": results}, open(path, "w"), ensure_ascii=False)
            L = sorted(len(r["completion_token_ids"]) for r in results)
            print(f"{arm}: {len(results)} answers, {time.time() - t0:.0f}s, median tokens {L[len(L)//2]}, "
                  f"hit limit {sum(r['finish_reason'] == 'length' for r in results)}, "
                  f"degenerate {sum(degen(r['response']) for r in results)}", flush=True)


if __name__ == "__main__":
    main()
