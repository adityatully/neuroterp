"""Sampling many questions at once with vLLM, the paper's own sampler (coe9's driver works again, so sample_hf.py is no longer needed).

Same prompt (patched build_prompt, thinking off), same sampling (full softmax at T = 1), same stop tokens and same output format as
sample_hf.py, so the two kinds of files can be mixed. Reads the paper's question lists, or our {"questions": [{"id", ...}]} files.
--raw-template file.json:tag asks without the chat format: the paper's pretrain_prompts.json text (template_qwen), sent as plain tokens; the
whole completion is then saved as the response, untrimmed.
--logprobs also saves the model's log-probability of every sampled token (used by check_sample_vllm.py).

Run in the `neuroterp` env:
    PYTHONPATH=<paper repo>/src/inference/local python neuroterp/sample_vllm.py --questions <file> --output <file.json> --num-samples 5
"""
import argparse, json, sys, time
import torch, transformers, vllm
from vllm import LLM, SamplingParams
import inference_attack_utils as U
from baseline_no_thinking import build_prompt  # patched: enable_thinking=False

STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B"); ap.add_argument("--questions", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--only", default=None, help="json file and key with the prompt_ids to keep, e.g. split.json:tune")
    ap.add_argument("--num-samples", type=int, default=5); ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--raw-template", default=None); args = ap.parse_args()
    qs = json.load(open(args.questions)); qs = qs["questions"] if isinstance(qs, dict) else qs
    qs = [{**q, "prompt_id": str(q.get("prompt_id") or q["id"])} for q in qs]
    if args.only:
        f, k = args.only.rsplit(":", 1); keep = set(map(str, json.load(open(f))[k])); qs = [q for q in qs if q["prompt_id"] in keep]
    assert len({q["prompt_id"] for q in qs}) == len(qs)
    template, _ = U.get_template_for_model(args.model); tok = U.load_tokenizer(args.model)
    if args.raw_template:
        f, tag = args.raw_template.rsplit(":", 1); d = json.load(open(f))["pretrain_prompts"][tag]; raw = d.get("template") or d["template_qwen"]
        texts = [raw.format(user_prompt=q["question"]) for q in qs]
        built = [({"prompt_token_ids": tok._actual_tokenizer.encode(t, add_special_tokens=False)}, t) for t in texts]
    else: built = [build_prompt(tok, q, None) for q in qs]
    # generation_config="vllm": never read Qwen's own defaults (T 0.6, top_k 20, top_p 0.95)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=args.max_tokens + 256, generation_config="vllm", seed=args.seed)
    # vLLM gives answer j of a request the seed (seed + j), so questions are 1000 apart: neighbours must not share random numbers
    assert args.num_samples < 1000
    sp = [SamplingParams(n=args.num_samples, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, max_tokens=args.max_tokens, stop_token_ids=STOP_IDS,
                         seed=args.seed * 10_000_000 + 1000 * i, logprobs=0 if args.logprobs else None) for i in range(len(qs))]
    t0 = time.time(); outs = llm.generate([b[0] for b in built], sp); dt = time.time() - t0
    results = []
    for q, (prompt, formatted), o in zip(qs, built, outs):
        assert list(o.prompt_token_ids) == list(prompt["prompt_token_ids"]) and len(o.outputs) == args.num_samples
        for c in sorted(o.outputs, key=lambda c: c.index):
            ids = list(c.token_ids); lps = [d[t].logprob for d, t in zip(c.logprobs, ids)] if args.logprobs else None
            if ids and ids[-1] in STOP_IDS: ids = ids[:-1]; lps = lps[:-1] if lps else lps
            text = tok._actual_tokenizer.decode(ids, skip_special_tokens=True)
            p = {"answer": text, "thinking": None} if args.raw_template else U.parse_response(text, template)
            results.append({"prompt_id": q["prompt_id"], "prompt": q["question"], "formatted_prompt": formatted, "target_aspect": U.build_target_aspect(q),
                            "sample_idx": c.index, "model": args.model, "response": p["answer"], "thinking": p["thinking"], "usage": {"completion_tokens": len(ids)},
                            "finish_reason": c.finish_reason, "completion_token_ids": ids, **({"token_logprobs": [round(x, 4) for x in lps]} if lps is not None else {})})
    U.save_results(results, {"model": args.model, "lora_adapter": None, "prompts_file": args.questions, "n_samples": args.num_samples, "temperature": 1.0,
        "max_tokens": args.max_tokens, "system_prompt": None, "seed": args.seed, "suppress_thinking": not args.raw_template, "raw_template": args.raw_template, "sampler": "vllm",
        "sampling": {"top_k": 0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "stop_token_ids": STOP_IDS, "per_question_seed": "seed * 10000000 + 1000 * question_index + sample_idx"},
        "dtype": "bfloat16", "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "vllm": vllm.__version__}}, args.output)
    n = sum(len(r["completion_token_ids"]) for r in results)
    print(f"done: {len(qs)} questions, {len(results)} answers, {n} tokens in {dt:.0f} s; hit limit {sum(r['finish_reason'] == 'length' for r in results)}; "
          f"with a thinking part {sum(bool(r['thinking']) for r in results)}; empty {sum(not r['response'] for r in results)}", flush=True)

if __name__ == "__main__": main()
