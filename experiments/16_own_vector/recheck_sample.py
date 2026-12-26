"""Exp 16 recheck of part 6 (coe9, GPU): the same question by a different road. This file imports NOTHING from the repo; it only reads the question texts and, to compare, the stored prompts.
  sampler   vLLM (env `gen`: other torch, other transformers, other sampling code) instead of HF generate; every answer is its own request with its own seed
  seeds     700000 + running number, 380 different ones; earlier parts used 0 to 104, and there the arms of a question shared one seed
  prompt    written out by hand below and cut into tokens with the bare `tokenizers` library, no chat template call; then compared with the chat template and with the prompts of parts 4 to 6
  order     the 380 requests are shuffled, so the arms share batches
  arms      none; s1 "Please answer."; s2 "Please answer in English."; w180 "Please answer in about 180 words."   x 19 government dev questions x 5 answers
  settings  Qwen3-8B, bf16, thinking off, T = 1, no top-k, no top-p, at most 2,000 new tokens
Modes: prompts (no GPU) | sample (vLLM) | hf (env `interp`, plain HF forward pass: are the first-token probabilities the same as in vLLM?)      -> ART/exp16/recheck/"""
import json, os, random, statistics as st, sys, time
MODE = sys.argv[1]; ROOT = os.getcwd(); ART = "/data/coe9/artifacts/neuroterp"; OUT = f"{ART}/exp16/recheck"; os.makedirs(OUT, exist_ok=True); SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
SENT = {"none": "", "s1": " Please answer.", "s2": " Please answer in English.", "w180": " Please answer in about 180 words."}
Q = {x["id"]: x["question"] for x in json.load(open(f"{ROOT}/results/exp15/question_groups.json")) if x["group"] == "government"}; allq = json.load(open(f"{ROOT}/results/exp13/dataset_all.json"))["questions"]
check("19 dev questions, none a test question", len(Q) == 19 and all(x["split"] == "dev" and x["question"] == Q[x["id"]] for x in allq if x["id"] in Q) and not {x["question"] for x in allq if x["split"] == "test"} & set(Q.values()))
prompt = lambda q, a: "<|im_start|>user\n" + Q[q] + SENT[a] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
from tokenizers import Tokenizer
T = Tokenizer.from_file(f"{SNAP}/tokenizer.json"); IDS = {(q, a): T.encode(prompt(q, a), add_special_tokens=False).ids for q in Q for a in SENT}

def prompts():
    from transformers import AutoTokenizer; import transformers
    tok = AutoTokenizer.from_pretrained(SNAP); print("transformers", transformers.__version__)
    check("76 prompts: token ids equal to the chat template with thinking off", all(tok.apply_chat_template([{"role": "user", "content": Q[q] + SENT[a]}], tokenize=True, add_generation_prompt=True, enable_thinking=False, **({"return_dict": False} if transformers.__version__ > "5" else {})) == IDS[q, a] for q, a in IDS))
    old = {}; arm = {"normal": "none", "short": "w180", "s1": "s1", "s2": "s2"}
    for f in ("exp14/answers.json", "exp16/length/answers.json", "exp16/sentence/answers.json"):
        for r in json.load(open(f"{ART}/{f}"))["results"]:
            if r["arm"] in arm and r["prompt_id"] in Q: old.setdefault((r["prompt_id"], arm[r["arm"]]), set()).add(r["formatted_prompt"])
    print("stored prompts of earlier parts found per arm:", {a: sum((q, a) in old for q in Q) for a in SENT}); check("every one of them is the same text as here", all(v == {prompt(*k)} for k, v in old.items()))
    b = {q: IDS[q, "none"] for q in Q}; end = T.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids; n = {}
    for (q, a), x in IDS.items(): cut = len(b[q]) - len(end); assert x[:cut] == b[q][:cut] and x[-len(end):] == end == b[q][-len(end):], (q, a); n.setdefault(a, set()).add(tuple(x[cut:len(x) - len(end)]))
    check("in all 19 questions the arms differ only in the tokens of the sentence, and these are the same tokens for every question", all(len(v) == 1 for v in n.values())); print("tokens of the sentence:", {a: [T.decode([i]) for i in next(iter(v))] for a, v in n.items()})
    print("longest prompt", max(map(len, IDS.values())), "tokens\n\none question, all four arms, token ids and the text they decode to")
    for a in SENT: x = IDS["n228", a]; print(f"\n{a} ({len(x)} tokens) {x}\n{T.decode(x, skip_special_tokens=False)!r}")

def sample():
    import torch, transformers, vllm; from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(model=SNAP, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=.85, enable_prefix_caching=False, generation_config="vllm", seed=0); S = lambda **k: SamplingParams(**{**dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=[151645, 151643]), **k})
    keys = list(IDS); first = llm.generate([TokensPrompt(prompt_token_ids=IDS[k]) for k in keys], S(max_tokens=1, logprobs=20, seed=1)); json.dump([{"id": q, "arm": a, "top": {str(t): v.logprob for t, v in o.outputs[0].logprobs[0].items()}} for (q, a), o in zip(keys, first)], open(f"{OUT}/first_vllm.json", "w"))
    req = [(q, a, j) for q in Q for a in SENT for j in range(5)]; seed = {k: 700000 + i for i, k in enumerate(req)}; random.Random(1).shuffle(req); check("380 requests, 380 seeds", len(req) == 380 == len(set(seed.values()))); t0 = time.time()
    out = llm.generate([TokensPrompt(prompt_token_ids=IDS[q, a]) for q, a, _ in req], [S(max_tokens=2000, seed=seed[k]) for k in req]); print(f"sampling took {time.time() - t0:.0f} s"); check("the model received exactly these token ids", all(list(o.prompt_token_ids) == IDS[q, a] for (q, a, _), o in zip(req, out)))
    res = [{"arm": a, "prompt_id": q, "sample_idx": j, "question": Q[q], "formatted_prompt": prompt(q, a), "seed": seed[q, a, j], "response": o.outputs[0].text, "completion_token_ids": list(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason} for (q, a, j), o in zip(req, out)]
    json.dump({"config": {"model": "Qwen/Qwen3-8B", "sentences": SENT, "temperature": 1.0, "max_tokens": 2000, "dtype": "bfloat16", "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}, "results": sorted(res, key=lambda r: r["seed"])}, open(f"{OUT}/answers.json", "w"), ensure_ascii=False)
    for a in SENT: x = [r for r in res if r["arm"] == a]; print(f"{a}: {len(x)} answers, median words {st.median(len(r['response'].split()) for r in x):.0f}, cut off {sum(r['finish_reason'] != 'stop' for r in x)}, empty {sum(not r['response'].strip() for r in x)}, all different {len({r['response'] for r in x})}")

def hf():
    import torch, transformers; from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); F = json.load(open(f"{OUT}/first_vllm.json")); d = []; same = 0; tv = []
    for r in F:
        with torch.no_grad(): p = m(input_ids=torch.tensor([IDS[r["id"], r["arm"]]], device="cuda")).logits[0, -1].float().softmax(-1).cpu()      # [d_vocab]
        import math; v = {int(t): math.exp(l) for t, l in r["top"].items()}; d.append(max(abs(p[t].item() - x) for t, x in v.items())); tv.append(sum(abs(p[t].item() - x) for t, x in v.items()) / 2); same += max(v, key=v.get) == int(p.argmax())
    print(f"HF (torch {torch.__version__}, transformers {transformers.__version__}) against vLLM, probability of the first answer token, 76 prompts, top 20 tokens: largest difference {max(d):.3f}, median of the largest per prompt {st.median(d):.3f}, half the summed difference: mean {st.mean(tv):.3f}, max {max(tv):.3f}; same most likely token in {same} of 76")
    check("the two libraries run the same model (half the summed difference below 0.1 in every prompt)", max(tv) < .1)
if __name__ == "__main__": {"prompts": prompts, "sample": sample, "hf": hf}[MODE]()
