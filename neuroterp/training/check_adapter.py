"""Load a saved adapter on the normal bf16 Qwen3-8B (how we will use it) and check it.

  1. adapter off  == base model logits, exactly
  2. adapter on   != base model logits
  3. for one down_proj: peft's change to W equals s * B @ A, and its rank is <= r
"""
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
msgs = [{"role": "user", "content": sys.argv[2] if len(sys.argv) > 2 else "Name three primary colours."}]
x = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to("cuda")
with torch.no_grad():
    l0 = base(x).logits.float()                         # [1, pos, d_vocab]
    m = PeftModel.from_pretrained(base, path)
    l1 = m(x).logits.float()
    with m.disable_adapter():
        l2 = m(x).logits.float()
print("1. adapter off vs base, max|diff|:", (l2 - l0).abs().max().item())
print("2. adapter on  vs base, max|diff|:", (l1 - l0).abs().max().item(), "finite:", l1.isfinite().all().item())
d = m.base_model.model.model.layers[20].mlp.down_proj
A, B, s = d.lora_A["default"].weight.float(), d.lora_B["default"].weight.float(), d.scaling["default"]
delta = s * B @ A                                       # [4096, 32] @ [32, 12288] = [4096, 12288]
S = torch.linalg.svdvals(delta)
W = d.base_layer.weight.float()
print(f"3. layer 20 down_proj: A {tuple(A.shape)} B {tuple(B.shape)} s {s:.3f}, "
      f"vs peft {(d.get_delta_weight('default').float() - delta).abs().max().item():.2e}, "
      f"rank {(S > 1e-5 * S[0]).sum().item()}, |delta|/|W| {delta.norm().item() / W.norm().item():.4f}")
with torch.no_grad():
    for name, off in (("base", True), ("tuned", False)):
        ctx = m.disable_adapter() if off else torch.no_grad()
        with ctx:
            y = m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=120, do_sample=False)
        print(f"--- {name}:", tok.decode(y[0, x.shape[1]:], skip_special_tokens=True))
