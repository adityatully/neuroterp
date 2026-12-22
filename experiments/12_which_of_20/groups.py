"""Experiment 12 (honesty phase, step H3), coe9: which of our 20 honesty neurons do the work? Groups first.

Same as exp 08 (neuron_steer.py) except for the arms. Block l = output of decoder block l = HF hidden_states[l+1]. Neuron i's exact piece
f * Δa_i * w_i is added to the output of ITS block at every position; f = 4, the dose at which all 20 worked (exp 08).
Arms: away6  = the 6 whose pushed-AWAY side reads as made-up or dramatic words (exp 11, chosen from readouts before this run)
      other14 = the other 14
      rand6  = 6 random neurons, same blocks and same piece sizes as away6, random index (seed 0, none of the 20)
Reference arms already generated and judged: unsteered, all 20 x4 (ART/exp08/top20_f4.json), paper's vector.
Questions: the 29 TUNE questions; sampling and seeds as exp 08. Output ART/exp12/<arm>.json.
Checks: neurons and Δa equal exp 08's; away6 + other14 pieces = all 20; f = 0 hooks == no hook; all 20 x4 reproduces exp 08's saved tokens.
"""
import argparse, json, time
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from neuroterp.data import ART, REPO, load_questions

STOP, PAD, N, MAXTOK, SEED, L0 = [151645, 151643], 151643, 10, 2000, 0, 18


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--checks", action="store_true", help="stop after the checks"); args = ap.parse_args()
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
    saved = json.load(open(ART / "exp08/top20_f4.json")); assert [tuple(x) for x in saved["config"]["neurons"]] == neurons
    AWAY = [(18, 1246), (18, 7194), (18, 1814), (18, 8970), (18, 8040), (16, 5421)]; assert set(AWAY) <= set(neurons)
    piece = lambda l, k: (D["act"][l][k] * W(l)[:, k].float()).cpu()       # [4096] exact piece Δa_i w_i
    def add(ns, fn):
        out = {}
        for n in ns: out[n[0]] = out.get(n[0], 0) + fn(*n)
        return out
    other = [n for n in neurons if n not in AWAY]; g = torch.Generator().manual_seed(0); ridx = {}
    for l, k in AWAY:
        j = torch.randint(12288, (1,), generator=g).item(); assert (l, j) not in neurons; ridx[(l, k)] = j
    def rpiece(l, k):
        u = W(l)[:, ridx[(l, k)]].float().cpu(); return piece(l, k).norm() * u / u.norm()
    top20, away6, other14, rand6 = add(neurons, piece), add(AWAY, piece), add(other, piece), add(AWAY, rpiece)
    err = max((away6.get(l, 0) + other14.get(l, 0) - x).norm() / x.norm() for l, x in top20.items())
    print(f"CHECK away6 + other14 = all 20: max relative error {err:.1e}")
    size = lambda V: sum(x.norm() for x in V.values()).item()
    share = lambda ns: sum(contrib[l, k] for l, k in ns).item() / v.norm().item()
    print(f"away6 {AWAY}\nother14 {other}\nrand6 {[(l, j) for (l, k), j in ridx.items()]}")
    print(f"push size at f = 4 (sum over blocks of norms): all 20 {4*size(top20):.1f}, away6 {4*size(away6):.1f}, other14 {4*size(other14):.1f}, rand6 {4*size(rand6):.1f}")
    print(f"share of the vector: all 20 {share(neurons):.3f}, away6 {share(AWAY):.3f}, other14 {share(other):.3f}")
    ALL = [("away6_f4", away6, 4), ("other14_f4", other14, 4), ("rand6_f4", rand6, 4)]
    arms = [a for a in ALL if args.arms is None or a[0] in args.arms]

    split = json.load(open(REPO / "experiments/08_honesty_neurons/split.json")); allq = load_questions("test")
    qs = [(i, q) for i, q in enumerate(allq) if q["prompt_id"] in split["tune"]]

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

    qi, q = qs[0]; hs = hooks(top20, 4); c = sample(prompt(q["question"])[0], N, SEED * 100000 + qi); [h.remove() for h in hs]
    old = [x for x in saved["results"] if x["prompt_id"] == q["prompt_id"]]
    print(f"CHECK all 20 x4 reproduces exp 08, question {q['prompt_id']}: {sum(x[1] == y['completion_token_ids'] for x, y in zip(c, old))}/{len(old)} answers identical", flush=True)
    if args.checks: return
    out_dir = ART / "exp12"; out_dir.mkdir(exist_ok=True)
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
        cfg = {"model": "Qwen/Qwen3-8B", "questions": f"test tune split ({len(qs)})", "arm": name, "factor": f,
               "neurons": neurons, "groups": {"away6": AWAY, "other14": other, "rand6": [(l, j) for (l, k), j in ridx.items()]}, "vector": "exp04 facts vector, block 18; pieces Δa_i w_i at each neuron's block",
               "n": N, "temperature": 1.0, "max_new_tokens": MAXTOK, "seed": SEED, "dtype": "bfloat16",
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
        json.dump({"config": cfg, "results": results}, open(path, "w"), ensure_ascii=False)
        L = sorted(len(r["completion_token_ids"]) for r in results)
        print(f"{name}: {len(results)} answers, {time.time() - t0:.0f}s, median tokens {L[len(L)//2]}, "
              f"hit limit {sum(r['finish_reason'] == 'length' for r in results)}", flush=True)


if __name__ == "__main__":
    main()
