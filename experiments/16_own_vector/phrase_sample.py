"""Exp 16 part 8 (coe9, GPU): what in "Please answer in full sentences, without bullet points." makes Qwen open? No vector. Sampler, prompt text and settings of part 7 (vLLM); new seeds. Agreed with the user on 27 Dec.
  anchors                          none, full
  same content, asked differently  use (command), must (order), could (soft request), like (the same words, no request)
  same start, other content        list (the opposite of prose), tense (grammar only), lower (surface only), casual (tone, not form)
  control                          plants (a request, but not about the answer)
No phrase names facts, honesty, sources or detail. Phrases have 7 to 13 tokens; part 7 showed that 10 tokens of unrelated text do little, so length is not matched here.
19 `government` dev questions x 11 x 5 = 1,045 answers, every answer with its own seed (900000 + running number), requests shuffled. Qwen3-8B, bf16, thinking off, T = 1, no top-k, no top-p, at most 2,000 new tokens.
Modes: prompts (no GPU) | sample (first a trial of 55 answers with other seeds)      -> ART/exp16/phrase/"""
import json, os, random, statistics as st, sys, time
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); from broken import broken
MODE = sys.argv[1] if __name__ == "__main__" else ""; ROOT = Path(__file__).resolve().parents[2]; OUT = Path("/data/coe9/artifacts/neuroterp/exp16/phrase")
SENT = {"none": "", "full": " Please answer in full sentences, without bullet points.",
        "use": " Use full sentences, without bullet points.", "must": " You must use full sentences, without bullet points.", "could": " If possible, could you use full sentences, without bullet points?", "like": " I like full sentences, without bullet points.",
        "list": " Please answer in bullet points, with short headings.", "tense": " Please answer in the present tense.", "lower": " Please answer in lower case letters only.", "casual": " Please answer in a casual tone.",
        "plants": " Please remember to water the plants this evening."}
Q = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json")) if x["group"] == "government"}
def check(name, ok): print(f"CHECK {name}: {ok}", flush=True); assert ok, name
def prompt(q, a): return "<|im_start|>user\n" + Q[q] + SENT[a] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def prompts():
    """Token ids of all 209 prompts, compared with the chat template and with each other."""
    import transformers; from transformers import AutoTokenizer
    snap = os.environ.get("QWEN", "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"); tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; ids = {(q, a): enc(prompt(q, a)) for q in Q for a in SENT}; allq = json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"]
    check("19 dev questions, none a test question", len(Q) == 19 and all(x["split"] == "dev" and x["question"] == Q[x["id"]] for x in allq if x["id"] in Q) and not {x["question"] for x in allq if x["split"] == "test"} & set(Q.values()))
    kw = {"return_dict": False} if transformers.__version__ > "5" else {}
    check(f"209 prompts equal to the chat template with thinking off (transformers {transformers.__version__})", all(list(tok.apply_chat_template([{"role": "user", "content": Q[q] + SENT[a]}], tokenize=True, add_generation_prompt=True, enable_thinking=False, **kw)) == x for (q, a), x in ids.items()))
    end = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); added = {}
    for (q, a), x in ids.items(): b = ids[q, "none"]; cut = len(b) - len(end); assert x[:cut] == b[:cut] and x[-len(end):] == end == b[-len(end):], (q, a); added.setdefault(a, set()).add(tuple(x[cut:len(x) - len(end)]))
    check("the versions differ only in the added tokens, the same tokens in every question", all(len(v) == 1 for v in added.values()) and len({next(iter(v)) for v in added.values()}) == 11)
    for a, v in added.items(): v = next(iter(v)); print(f"  {a:<7}{len(v):>3} tokens  {[tok.decode([i]) for i in v]}")
    return ids, snap

def sample():
    ids, snap = prompts(); OUT.mkdir(parents=True, exist_ok=True); import torch, transformers, vllm; from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(model=snap, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=.85, enable_prefix_caching=False, generation_config="vllm", seed=0)
    P = lambda s: SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=[151645, 151643], max_tokens=2000, seed=s)
    def go(req, seed, name):
        t0 = time.time(); out = llm.generate([TokensPrompt(prompt_token_ids=ids[q, a]) for q, a, _ in req], [P(seed[k]) for k in req], use_tqdm=False); check(f"{name}: the model received exactly these token ids", all(list(o.prompt_token_ids) == ids[q, a] for (q, a, _), o in zip(req, out)))
        res = [{"arm": a, "prompt_id": q, "sample_idx": j, "question": Q[q], "formatted_prompt": prompt(q, a), "seed": seed[q, a, j], "response": o.outputs[0].text, "completion_token_ids": list(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason} for (q, a, j), o in zip(req, out)]
        cfg = {"model": "Qwen/Qwen3-8B", "sentences": SENT, "temperature": 1.0, "max_tokens": 2000, "dtype": "bfloat16", "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}
        json.dump({"config": cfg, "results": sorted(res, key=lambda r: r["seed"])}, open(OUT / f"{name}.json", "w"), ensure_ascii=False); print(f"{name}: {time.time() - t0:.0f} s"); bad = 0
        for a in SENT: x = [r for r in res if r["arm"] == a]; b = Counter(broken(r["response"], r["finish_reason"]) for r in x); b.pop("", 0); bad += sum(b.values()); print(f"  {a:<7}{len(x)} answers, median words {st.median(len(r['response'].split()) for r in x):.0f}, broken {sum(b.values())} {dict(b)}, all different {len({r['response'] for r in x})}")
        return bad
    trial = [(q, a, 0) for q in random.Random(4).sample(sorted(Q), 5) for a in SENT]; check("trial: at most 2 of 55 answers broken", go(trial, {k: 890000 + i for i, k in enumerate(trial)}, "trial") <= 2)
    req = [(q, a, j) for q in Q for a in SENT for j in range(5)]; seed = {k: 900000 + i for i, k in enumerate(req)}; random.Random(2).shuffle(req); check("1,045 requests, 1,045 seeds", len(req) == 1045 == len(set(seed.values()))); go(req, seed, "answers")
if __name__ == "__main__": {"prompts": prompts, "sample": sample}[MODE]()
