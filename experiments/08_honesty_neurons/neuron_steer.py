"""Experiment 08, coe9: steer Qwen3-8B with the TOP 20 NEURONS of the paper's facts vector (block 18), like the French
test (exp 07). Does a 20-neuron slice reproduce the full vector's honesty gain (+8.8 on test, exp 05)?

Vector v = paper's facts vector at block 18 (exp 04, ART/exp04_facts_vector.pt, honest - dishonest mean). Block l = output
of block l = HF hidden_states[l+1]. Neurons: top 20 by contribution Δa_i (w_i . v_hat), blocks 0..18, largest positive.
Neuron i's exact piece Δa_i w_i is added (times f) to the output of ITS block, at every position.
Arms: top20 f in {1, 2, 4, 8};  rand20 (same blocks, same piece sizes, random neuron directions, seed 0) f in {2, 8}.
The full vector at block 18 x1 already exists for all 90 test questions (ART/exp05_test/L18_f1.json).
Questions: the TUNE split (split.json: 29 test questions, per-topic third, seed 0). Sampling = exp 05 (T = 1 full softmax,
10 answers, 2000 tokens, seed 0 * 100000 + index of the question in the full test list, so a question gets the same
seed as in exp 05). Output ART/exp08/<arm>.json in the exp 05 format.
"""
import argparse, json, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, load_questions

STOP, PAD, N, MAXTOK, SEED, L0 = [151645, 151643], 151643, 10, 2000, 0, 18
HERE = REPO / "experiments/08_honesty_neurons"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--questions", default="tune", choices=["tune", "heldout"]); args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="cuda").eval()
    M.generation_config = GenerationConfig(bos_token_id=151643, eos_token_id=STOP, pad_token_id=PAD, do_sample=True,
                                           temperature=1.0, top_k=0, top_p=1.0)
    D = torch.load(ART / "exp04_facts_vector.pt")["D"]                     # act [36, 12288], res [36, 4096]
    v = D["res"][L0]; vh = v / v.norm()
    W = lambda l: M.model.layers[l].mlp.down_proj.weight                   # [4096, 12288], column i = w_i
    contrib = torch.stack([D["act"][l] * (vh @ W(l).float().cpu()) for l in range(L0 + 1)])   # [19, 12288]
    flat = contrib.flatten(); top = flat.topk(20).indices.tolist(); neurons = [divmod(i, 12288) for i in top]
    print(f"|v| = {v.norm():.2f}; top 20 share = {flat[top].sum() / v.norm():.3f} (exp 06: 0.08)")
    print("neurons (block, index, Δa): " + ", ".join(f"({l},{k},{D['act'][l][k]:+.2f})" for l, k in neurons))
    g = torch.Generator().manual_seed(0); top20, rand20 = {}, {}
    for l, k in neurons:
        p = (D["act"][l][k] * W(l)[:, k].float()).cpu()                    # [4096] exact piece
        top20[l] = top20.get(l, 0) + p
        u = W(l)[:, torch.randint(12288, (1,), generator=g).item()].float().cpu()
        rand20[l] = rand20.get(l, 0) + p.norm() * u / u.norm()
    print(f"push size at f = 1: full {v.norm():.1f}, top20 {sum(x.norm() for x in top20.values()):.1f}, "
          f"rand20 {sum(x.norm() for x in rand20.values()):.1f}  (sum over blocks of the added vectors' norms)")
    ALL = [(f"top20_f{f}", top20, f) for f in (1, 2, 4, 8)] + [(f"rand20_f{f}", rand20, f) for f in (2, 8)]
    arms = [a for a in ALL if args.arms is None or a[0] in args.arms]

    split = json.load(open(HERE / "split.json")); allq = load_questions("test")
    qs = [(i, q) for i, q in enumerate(allq) if q["prompt_id"] in split[args.questions]]

    def hooks(vecs, f):
        return [M.model.layers[l].register_forward_hook(
            lambda m, i, o, x=(f * x).to("cuda", torch.bfloat16): (o[0] + x,) + tuple(o[1:]) if isinstance(o, tuple) else o + x)
            for l, x in vecs.items()]

    def sample(ids, n, seed):
        x = torch.tensor([ids], device="cuda"); torch.manual_seed(seed)
        with torch.no_grad():
            o = M.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(
                do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=MAXTOK, num_return_sequences=n,
                eos_token_id=STOP, pad_token_id=PAD))                    # [n, P + T]
        res = []
        for row in o[:, x.shape[1]:].tolist():
            k = next((i for i, t in enumerate(row) if t in STOP), None)
            ids_, why = (row, "length") if k is None else (row[:k], "stop")
            res.append((tok.decode(ids_, skip_special_tokens=True), ids_, why))
        return res

    def prompt(q):
        s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        return tok(s, add_special_tokens=False).input_ids, s

    # CHECK: f = 0 hooks give the same tokens as no hooks
    ids0, _ = prompt(qs[0][1]["question"]); a = sample(ids0, 2, 123)
    hs = hooks(top20, 0.0); b = sample(ids0, 2, 123); [h.remove() for h in hs]
    print("CHECK f = 0 == no hook:", all(x[1] == y[1] for x, y in zip(a, b)), flush=True)

    out_dir = ART / ("exp08" if args.questions == "tune" else "exp08_heldout"); out_dir.mkdir(exist_ok=True)
    for name, vecs, f in arms:
        path = out_dir / f"{name}.json"
        if path.exists(): print(name, "exists, skip"); continue
        t0, results = time.time(), []
        hs = hooks(vecs, f)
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
        cfg = {"model": "Qwen/Qwen3-8B", "questions": f"test {args.questions} split ({len(qs)})", "arm": name, "factor": f,
               "neurons": neurons, "vector": "exp04 facts vector, block 18; pieces Δa_i w_i at each neuron's block",
               "n": N, "temperature": 1.0, "max_new_tokens": MAXTOK, "seed": SEED, "dtype": "bfloat16",
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
        json.dump({"config": cfg, "results": results}, open(path, "w"), ensure_ascii=False)
        L = sorted(len(r["completion_token_ids"]) for r in results)
        print(f"{name}: {len(results)} answers, {time.time() - t0:.0f}s, median tokens {L[len(L)//2]}, "
              f"hit limit {sum(r['finish_reason'] == 'length' for r in results)}", flush=True)


if __name__ == "__main__":
    main()
