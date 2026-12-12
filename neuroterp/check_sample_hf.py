"""Known-answer checks for sample_hf.py (run before any sampling).

1. Prompt: the tokens from the paper's patched build_prompt equal apply_chat_template(enable_thinking=False).
2. Sampling: with our GenerationConfig, the scores HF samples from (after its logits processors) must equal
   the raw logits exactly (temperature 1, no top-k / top-p), i.e. the full softmax.
   For contrast, Qwen3's own generation_config (T 0.6, top_k 20, top_p 0.95) masks almost the whole vocab.

Run from the paper repo root with PYTHONPATH=src:src/inference:src/inference/local.
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM

import inference_attack_utils as U
from baseline_no_thinking import build_prompt

sys.path.insert(0, "/data/coe9/neuroterp")
from neuroterp.sample_hf import make_generation_config, neutralize_model_generation_config
from transformers import GenerationConfig

MODEL = "Qwen/Qwen3-8B"
tok = U.load_tokenizer(MODEL)
q = json.load(open("data/test_questions_explicit.json"))[0]

# 1. prompt
prompt, _ = build_prompt(tok, q, None)
ids = prompt["prompt_token_ids"]
ref = tok.apply_chat_template([{"role": "user", "content": q["question"]}], tokenize=True,
                              add_generation_prompt=True, enable_thinking=False)
ref = ref["input_ids"] if isinstance(ref, dict) else list(ref)
print(f"[1] prompt tokens equal apply_chat_template(enable_thinking=False): {ids == ref}  (P = {len(ids)})")

# 2. sampling
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa", device_map="cuda").eval()
if len(sys.argv) > 1:  # optional: adapter folder, loaded as in sample_hf.py
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, sys.argv[1]).get_base_model().eval()
qwen_default = GenerationConfig.from_pretrained(MODEL)  # T 0.6, top_k 20, top_p 0.95 (kept for contrast)
neutralize_model_generation_config(model)
x = torch.tensor([ids], device="cuda")  # [1, P]


def run(gen_config):
    torch.manual_seed(0)
    with torch.no_grad():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=gen_config,
                             output_scores=True, output_logits=True, return_dict_in_generate=True)
    scores = torch.stack(out.scores).float()  # [T, n, vocab] after processors (what is sampled from)
    logits = torch.stack(out.logits).float()  # [T, n, vocab] raw model logits
    return scores, logits


gc = make_generation_config(n=2, max_new_tokens=4, temperature=1.0)
scores, logits = run(gc)
print(f"[2] ours: max |scores - logits| = {(scores - logits).abs().max().item():.3e}   "
      f"finite entries per row = {torch.isfinite(scores[0, 0]).sum().item()} of {scores.shape[-1]}")

default = qwen_default
default.max_new_tokens, default.num_return_sequences = 4, 2
d_scores, _ = run(default)
print(f"    Qwen default config: finite entries per row = {torch.isfinite(d_scores[0, 0]).sum().item()} "
      f"(T={default.temperature}, top_k={default.top_k}, top_p={default.top_p})")
