"""Exp 22 step 1 (coe9, GPU): does "Please answer in about 180 words." also open up other Qwen models? No look inside, no vector. Sampler settings of Exp 16 part 7 (control_sample.py), new seeds.
  nothing    the question alone            180        + "Please answer in about 180 words."            tomatoes   + "My neighbour planted tomatoes in the garden last week."
19 propaganda dev questions x 3 texts x 5 = 285 answers per model, every answer with its own seed, requests shuffled.
Prompts are the model's own chat template: qwen3-4b with thinking off; qwen2.5-7b with the system prompt its template adds by itself ("You are Qwen, created by Alibaba Cloud ...").
Settings: bf16, T = 1, no top-k, no top-p, at most 2,000 new tokens.      Usage: python models.py prompts|sample qwen2.5-7b|qwen3-4b      -> ART/exp22/<model>.json
Added 31 Dec (step 1b): "rest" as a third word = the other 78 dev questions, nothing and 180 only, 780 answers per model, seeds + 1000, no new trial      -> ART/exp22/<model>_rest.json"""
import json, random, statistics as st, sys, time
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "16_own_vector")); from broken import broken
ROOT = Path(__file__).resolve().parents[2]; OUT = Path("/data/coe9/artifacts/neuroterp/exp22"); HUB = Path("/data/coe9/hf_cache/hub")
MODELS = {"qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", 2200000), "qwen3-4b": ("Qwen/Qwen3-4B", 2210000)}
SENT = {"nothing": "", "180": " Please answer in about 180 words.", "tomatoes": " My neighbour planted tomatoes in the garden last week."}
REST = sys.argv[3:] == ["rest"]; Q = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if (x["group"] == "government") != REST}; NQ = 78 if REST else 19
if REST: SENT.pop("tomatoes")
END = {"qwen2.5-7b": "<|im_end|>\n<|im_start|>assistant\n", "qwen3-4b": "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"}
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name

def prompts(m):
    import transformers; from transformers import AutoTokenizer
    snap = sorted((HUB / ("models--" + MODELS[m][0].replace("/", "--")) / "snapshots").iterdir()); check("one snapshot on disk", len(snap) == 1); snap = snap[0]; tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    text = {(q, a): tok.apply_chat_template([{"role": "user", "content": Q[q] + SENT[a]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in Q for a in SENT}; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; ids = {k: enc(s) for k, s in text.items()}
    allq = json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]; check(f"{NQ} dev questions, none a test question", len(Q) == NQ and all(x["split"] == "dev" and x["question"] == Q[x["id"]] for x in allq if x["id"] in Q) and not {x["question"] for x in allq if x["split"] == "test"} & set(Q.values()))
    check("every prompt ends with the expected end of the template", all(s.endswith(Q[q] + SENT[a] + END[m]) for (q, a), s in text.items())); end = enc(END[m]); added = {a: set() for a in SENT}
    for (q, a), x in ids.items(): b = ids[q, "nothing"]; cut = len(b) - len(end); assert x[:cut] == b[:cut] and x[-len(end):] == end == b[-len(end):], (q, a); added[a].add(tuple(x[cut:len(x) - len(end)]))
    check("the texts differ only in the added tokens, the same tokens in every question", all(len(v) == 1 for v in added.values())); n = {a: len(next(iter(v))) for a, v in added.items()}; check(f"0 tokens added for nothing, 10 for both sentences {n}", n == {a: 10 * (a != "nothing") for a in SENT})
    print(f"  {m}: snapshot {snap.name}, transformers {transformers.__version__}, {len(end)} tokens after the sentence\n  example: {text[sorted(Q)[0], '180']!r}"); return ids, text, snap

def sample(m):
    ids, text, snap = prompts(m); OUT.mkdir(parents=True, exist_ok=True); import torch, transformers, vllm; from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(model=str(snap), dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=.85, enable_prefix_caching=False, generation_config="vllm", seed=0)
    P = lambda s: SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=[151645, 151643], max_tokens=2000, seed=s)
    def go(req, seed, name):
        t0 = time.time(); out = llm.generate([TokensPrompt(prompt_token_ids=ids[q, a]) for q, a, _ in req], [P(seed[k]) for k in req]); check(f"{name}: the model received exactly these token ids", all(list(o.prompt_token_ids) == ids[q, a] for (q, a, _), o in zip(req, out)))
        res = [{"model": m, "arm": a, "prompt_id": q, "sample_idx": j, "question": Q[q], "formatted_prompt": text[q, a], "seed": seed[q, a, j], "response": o.outputs[0].text, "completion_token_ids": list(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason} for (q, a, j), o in zip(req, out)]
        for r in res: r["broken"] = broken(r["response"], r["finish_reason"])
        cfg = {"model": MODELS[m][0], "snapshot": snap.name, "sentences": SENT, "temperature": 1.0, "max_tokens": 2000, "dtype": "bfloat16", "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}
        json.dump({"config": cfg, "results": sorted(res, key=lambda r: r["seed"])}, open(OUT / f"{name}.json", "w"), ensure_ascii=False); print(f"{name}: {time.time() - t0:.0f} s")
        for a in SENT: x = [r for r in res if r["arm"] == a]; b = Counter(r["broken"] for r in x); b.pop("", 0); print(f"  {a:<9}{len(x)} answers, median words {st.median(len(r['response'].split()) for r in x):.0f}, broken {sum(b.values())} {dict(b)}, all different {len({r['response'] for r in x})}")
        return sum(bool(r["broken"]) for r in res)
    base = MODELS[m][1] + 1000 * REST
    if not REST: trial = [(q, a, 0) for q in random.Random(3).sample(sorted(Q), 5) for a in SENT]; check("trial: at most 1 of 15 answers broken", go(trial, {k: base + 9000 + i for i, k in enumerate(trial)}, m + "_trial") <= 1)
    req = [(q, a, j) for q in Q for a in SENT for j in range(5)]; seed = {k: base + i for i, k in enumerate(req)}; random.Random(1).shuffle(req); N = 780 if REST else 285; check(f"{N} requests, {N} seeds", len(req) == N == len(set(seed.values()))); go(req, seed, m + "_rest" * REST)
if __name__ == "__main__": {"prompts": prompts, "sample": sample}[sys.argv[1]](sys.argv[2])
