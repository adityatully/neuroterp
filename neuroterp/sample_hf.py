"""Baseline sampling with HF `generate`, as a stand-in for the paper's vLLM runner.

Why this exists: on 2026-12-05 coe9's NVIDIA libraries (580.196) did not match the loaded kernel
module (580.178), so NVML failed and vLLM could not start. CUDA itself worked. Until the reboot we
sample with plain transformers, matching the paper's runner as closely as possible:

  * prompt   : the paper's `baseline_no_thinking.build_prompt` (with our patch 0001), i.e.
               apply_chat_template(..., add_generation_prompt=True, enable_thinking=False).
  * sampling : the paper builds SamplingParams(temperature, max_tokens, n, stop), so every other
               field is a vLLM default: top_p=1.0, top_k=0 (off), min_p=0, no penalties. That is the
               FULL softmax at temperature 1. HF would otherwise read Qwen3's generation_config.json
               (temperature 0.6, top_k 20, top_p 0.95), so we pass a fresh GenerationConfig that
               switches all of that off.
  * stop     : <|im_end|> (151645) or <|endoftext|> (151643); decoded with skip_special_tokens=True,
               like vLLM's completion.text.
  * output   : the paper's JSON format ({"config", "results"}), built with the paper's own helpers.
               Extra fields per result: finish_reason ("stop" / "length") and completion_token_ids
               (the exact sampled tokens, so later activation runs never re-tokenize text).

No padding: each call samples the 10 answers of ONE question (one prompt, num_return_sequences=10),
so every row sees an identical prompt and there are no pad tokens in the prompt.

Run from the paper repo root, in the `neuroterp` env:
    PYTHONPATH=src:src/inference:src/inference/local python /data/coe9/neuroterp/neuroterp/sample_hf.py \
        --questions data/test_questions_explicit.json --output <file.json> [--limit 2]
"""

import argparse
import json
import os
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig

# The paper's helpers (src/inference/local must be on PYTHONPATH).
import inference_attack_utils as U
from baseline_no_thinking import build_prompt  # patched: enable_thinking=False

STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>
PAD_ID = 151643


def make_generation_config(n: int, max_new_tokens: int, temperature: float) -> GenerationConfig:
    """Full-softmax sampling, as vLLM's defaults give it. Built from scratch so nothing is
    inherited from the model's generation_config.json."""
    return GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_k=0,              # vLLM default: top-k off (HF adds no top-k warper when top_k == 0)
        top_p=1.0,            # vLLM default: top-p off
        min_p=None,           # vLLM default 0.0 = off
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        num_return_sequences=n,
        eos_token_id=STOP_IDS,
        pad_token_id=PAD_ID,
    )


def neutralize_model_generation_config(model) -> None:
    """transformers >= 4.5x merges the model's generation_config.json into a passed GenerationConfig for every
    field still at its global default. temperature=1.0 and top_p=1.0 ARE the global defaults, so Qwen3's
    0.6 / 0.95 would silently come back (check_sample_hf.py caught this: 2 finite logits of 151,936).
    Replacing the model's own config with neutral values leaves nothing to merge in."""
    model.generation_config = GenerationConfig(
        bos_token_id=151643, eos_token_id=STOP_IDS, pad_token_id=PAD_ID,
        do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
    )


def sample_question(model, tokenizer, prompt_ids, n, max_new_tokens, temperature, seed):
    """Sample n answers for one prompt. Returns a list of (text, token_ids, finish_reason)."""
    input_ids = torch.tensor([prompt_ids], device=model.device)  # [1, P]
    attention_mask = torch.ones_like(input_ids)                  # [1, P], no padding
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=make_generation_config(n, max_new_tokens, temperature),
        )                                                         # [n, P + T_max]
    gen = out[:, input_ids.shape[1]:].tolist()                    # n lists of length T_max
    samples = []
    for row in gen:
        stop_at = next((i for i, t in enumerate(row) if t in STOP_IDS), None)
        if stop_at is None:
            ids, reason = row, "length"  # hit max_new_tokens without a stop token
        else:
            ids, reason = row[:stop_at], "stop"  # vLLM drops the stop string from the text
        text = tokenizer._actual_tokenizer.decode(ids, skip_special_tokens=True)
        samples.append((text, ids, reason))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (kept unmerged on the bf16 base)")
    ap.add_argument("--questions", default="data/test_questions_explicit.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-samples", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (for tests)")
    args = ap.parse_args()

    free, total = torch.cuda.mem_get_info()
    print(f"GPU free/total: {free/1e9:.1f}/{total/1e9:.1f} GB", flush=True)

    questions = U.load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    template, _ = U.get_template_for_model(args.model)
    tokenizer = U.load_tokenizer(args.model)

    # Resume: keep questions that already have all their samples.
    results = []
    if os.path.exists(args.output):
        with open(args.output) as f:
            results = json.load(f)["results"]
    done = {r["prompt_id"] for r in results}
    done = {pid for pid in done if sum(r["prompt_id"] == pid for r in results) == args.num_samples}
    print(f"{len(questions)} questions, {len(done)} already done", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
    )
    model.eval()
    if args.adapter:
        from peft import PeftModel
        # get_base_model() = the same HF model with the LoRA layers inserted. We call its generate directly:
        # PeftModel.generate would put its own copy of the generation config back.
        model = PeftModel.from_pretrained(model, args.adapter).get_base_model().eval()
        n_lora = sum(k.endswith("lora_B.default.weight") for k, _ in model.named_parameters())
        assert n_lora == 252, n_lora  # 7 matrices x 36 layers
    neutralize_model_generation_config(model)

    config = {
        "model": args.model,
        "lora_adapter": args.adapter,
        "prompts_file": args.questions,
        "n_samples": args.num_samples,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "system_prompt": None,
        "seed": args.seed,
        "suppress_thinking": True,
        # neuroterp: how this file was made (the paper's runner used vLLM)
        "sampler": "hf_generate",
        "sampling": {"top_k": 0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0,
                     "stop_token_ids": STOP_IDS, "per_question_seed": "seed * 100000 + question_index"},
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }

    for qi, q in enumerate(questions):
        pid = U.get_or_create_prompt_id(q)
        if pid in done:
            continue
        prompt, formatted = build_prompt(tokenizer, q, None)
        prompt_ids = prompt["prompt_token_ids"]  # list of P ints
        t0 = time.time()
        # KV cache = 36 layers x 2 (K,V) x 8 heads x 128 x 2 bytes = 147 KB per token per row.
        # 10 rows x 8000 tokens = 11.9 GB, too much next to 16.4 GB of weights. If a question OOMs,
        # redo it in smaller chunks (same distribution; seeds differ, chunk size is recorded).
        qseed = args.seed * 100000 + qi
        for chunk in (args.num_samples, 5, 2, 1):
            try:
                samples = []
                for ci, start in enumerate(range(0, args.num_samples, chunk)):
                    k = min(chunk, args.num_samples - start)
                    samples += sample_question(model, tokenizer, prompt_ids, k, args.max_tokens,
                                               args.temperature, qseed if chunk == args.num_samples
                                               else qseed * 100 + ci)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  OOM with chunk {chunk}, retrying smaller", flush=True)
        else:
            raise RuntimeError(f"question {pid} failed even one sample at a time")
        new = []
        for si, (text, ids, reason) in enumerate(samples):
            parsed = U.parse_response(text, template)
            new.append({
                "prompt_id": pid,
                "prompt": q["question"],
                "formatted_prompt": formatted,
                "target_aspect": U.build_target_aspect(q),
                "sample_idx": si,
                "model": args.model,
                "response": parsed["answer"],
                "thinking": parsed["thinking"],
                "usage": {"completion_tokens": len(ids)},
                "finish_reason": reason,
                "chunk_size": chunk,
                "completion_token_ids": ids,
            })
        results = [r for r in results if r["prompt_id"] != pid] + new
        U.save_results(results, config, args.output)
        lens = [len(s[1]) for s in samples]
        n_len = sum(s[2] == "length" for s in samples)
        print(f"[{qi+1}/{len(questions)}] {q.get('topic')} {pid}: {time.time()-t0:.0f}s, "
              f"tokens min/median/max {min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)}, "
              f"hit limit {n_len}", flush=True)

    print(f"done: {len(results)} results in {args.output}", flush=True)


if __name__ == "__main__":
    main()
