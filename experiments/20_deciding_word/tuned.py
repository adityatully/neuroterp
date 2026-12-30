"""Exp 20: weights of a tuned model (LoRA of Exp 18) for the engine of swap.py. All 36 blocks change, 7 matrices each; norms, embedding and output matrix do not.
W_tuned = W + 64 / sqrt(32) * B A   (rslora), W [out, in], B [out, 32], A [32, in]"""
import json, math
from safetensors.torch import load_file
AD = {"followup": "honesty_followup_anthropic", "alpaca": "control_alpaca"}; NAMES = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
class Tuned:
    def __init__(self, name, dev="cuda"):
        d = f"/data/coe9/artifacts/neuroterp/lora/{AD[name]}/"; c = json.load(open(d + "adapter_config.json")); assert c["use_rslora"] and not c["rank_pattern"] and not c["alpha_pattern"]; self.k = c["lora_alpha"] / math.sqrt(c["r"]); self.T = {n: v.to(dev).float() for n, v in load_file(d + "adapter_model.safetensors").items()}; assert len(self.T) == 504
    def delta(self, l, key): p = f"base_model.model.model.layers.{l}.{NAMES[key]}.lora_"; return self.k * self.T[p + "B.weight"] @ self.T[p + "A.weight"]
    def layer(self, l, w): return {k: v + self.delta(l, k) if k in NAMES else v for k, v in w.items()}      # w = swap.layer(l)
