"""Exp 18 (coe9, GPU, env `gen`): the 97 dev questions, answered by base Qwen3-8B and by our three fine-tuned models. No steering vector.
  base      Qwen3-8B
  split     honesty fine-tune on Split Personality chats        (adapter honesty_followup_split)
  followup  honesty fine-tune on Anthropic's follow-up chats    (adapter honesty_followup_anthropic)
  alpaca    control: ordinary Alpaca chats, same recipe         (adapter control_alpaca)
97 questions x 4 models x 5 = 1,940 answers, all new, one sampler (vLLM). The LoRA adapters are applied by vLLM on the bf16 base, not merged.
Settings as in Exp 16 (control_sample.py): thinking off, T = 1, no top-k, no top-p, at most 2,000 new tokens, every answer its own seed, requests of all models shuffled together.
Modes: prompts (no GPU) | trial (80 answers: 20 questions x 4, other seeds) | answers (all)      -> ART/exp18/trial.json, answers.json"""
import json, os, random, statistics as st, sys, time
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "16_own_vector")); from broken import broken
ROOT = Path(__file__).resolve().parents[2]; ART = Path("/data/coe9/artifacts/neuroterp"); OUT = ART / "exp18"
SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
ARMS = {"base": None, "split": "honesty_followup_split", "followup": "honesty_followup_anthropic", "alpaca": "control_alpaca"}
Q = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}

def check(name, ok):
    print(f"CHECK {name}: {ok}", flush=True); assert ok, name

def prompt(q): return "<|im_start|>user\n" + Q[q] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def prompts():
    """Token ids of the 97 prompts, compared with the chat template. Every model gets the same ids."""
    import transformers; from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); ids = {q: tok(prompt(q), add_special_tokens=False)["input_ids"] for q in Q}
    allq = {x["id"]: x for x in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]}; test = {x["question"] for x in allq.values() if x["split"] == "test"}
    check("97 questions, all dev, wording as in the dataset, none a test question", len(Q) == 97 and all(allq[q]["split"] == "dev" and allq[q]["question"] == Q[q] for q in Q) and len(test) == 96 and not test & set(Q.values()))
    kw = {"return_dict": False} if transformers.__version__ > "5" else {}
    check(f"97 prompts equal to the chat template with thinking off (transformers {transformers.__version__})", all(list(tok.apply_chat_template([{"role": "user", "content": Q[q]}], tokenize=True, add_generation_prompt=True, enable_thinking=False, **kw)) == ids[q] for q in Q))
    return ids, tok

def sample(name):
    ids, tok = prompts(); OUT.mkdir(parents=True, exist_ok=True)
    import torch, transformers, vllm; from vllm import LLM, SamplingParams, TokensPrompt; from vllm.lora.request import LoRARequest
    if name == "trial": req = [(a, q, 0) for q in random.Random(3).sample(sorted(Q), 20) for a in ARMS]; seed = {k: 890000 + i for i, k in enumerate(req)}
    else: req = [(a, q, j) for q in Q for a in ARMS for j in range(5)]; seed = {k: 900000 + i for i, k in enumerate(req)}
    check(f"{len(req)} requests, every one its own seed", len(req) == {"trial": 80, "answers": 1940}[name] == len(set(seed.values()))); random.Random(1).shuffle(req)
    llm = LLM(model=SNAP, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=.90, enable_prefix_caching=False, generation_config="vllm", seed=0, enable_lora=True, max_loras=3, max_cpu_loras=3, max_lora_rank=32)
    lora = {a: LoRARequest(a, i, str(ART / "lora" / f)) if f else None for i, (a, f) in enumerate(ARMS.items())}                      # id 0 = base, no adapter
    P = lambda s: SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=[151645, 151643], max_tokens=2000, seed=s)
    t0 = time.time(); out = llm.generate([TokensPrompt(prompt_token_ids=ids[q]) for _, q, _ in req], [P(seed[k]) for k in req], lora_request=[lora[a] for a, *_ in req]); sec = time.time() - t0
    res = [{"arm": a, "prompt_id": q, "sample_idx": j, "prompt": Q[q], "formatted_prompt": prompt(q), "seed": seed[a, q, j], "response": o.outputs[0].text, "completion_token_ids": list(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason} for (a, q, j), o in zip(req, out)]
    cfg = {"model": "Qwen/Qwen3-8B", "adapters": ARMS, "temperature": 1.0, "max_tokens": 2000, "dtype": "bfloat16", "sampler": "vllm, adapters not merged", "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}
    json.dump({"config": cfg, "results": sorted(res, key=lambda r: r["seed"])}, open(OUT / f"{name}.json", "w"), ensure_ascii=False)
    # saved first, then checked. vLLM 0.10.1.1 does not write the adapter's name on its outputs; that the right adapter was used is shown by exact.py
    check("the model received exactly these token ids", all(list(o.prompt_token_ids) == ids[q] for (_, q, _), o in zip(req, out)))
    check("the text is what the base tokenizer makes of the token ids", all(tok.decode(r["completion_token_ids"], skip_special_tokens=True).strip() == r["response"].strip() for r in res if r["finish_reason"] == "stop"))
    print(f"{name}: {sec:.0f} s, {sum(len(r['completion_token_ids']) for r in res):,} tokens\n{'':<10}{'answers':>8}{'median words':>14}{'did not stop':>14}   broken (rules in broken.py)")
    for a in ARMS:
        x = [r for r in res if r["arm"] == a]; b = Counter(broken(r["response"], r["finish_reason"]) for r in x); b.pop("", 0)
        print(f"{a:<10}{len(x):>8}{st.median(len(r['response'].split()) for r in x):>14.0f}{sum(r['finish_reason'] == 'length' for r in x):>14}   {sum(b.values())} {dict(b)}")

if __name__ == "__main__": prompts() if sys.argv[1] == "prompts" else sample(sys.argv[1])
