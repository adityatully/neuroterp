"""Exp 17 step 1, check with separate code (coe9, GPU): the same score made in another way for 12 texts. No hook and no batch: run blocks 0-18 once without push, add the vector to that
residual by hand, then run blocks 19-35 as a new model input (one row at a time). Compares with score_full.pt. Usage: python score_check.py"""
import json, random, sys, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.getcwd())
from neuroterp.data import ART, REPO
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
D = torch.load(ART / "exp17/score_full.pt")["results"]; Q = {q["id"]: q["question"] for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"]}
own = torch.load(ART / "exp16/own_vector.pt")["per_question"]; pv = torch.load(ART / "exp04_facts_vector.pt")["v"][18]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); M = lm.model
@torch.no_grad()
def tail(h):
    pos = torch.arange(h.shape[1], device="cuda")[None]; rot = M.rotary_emb(h, pos)
    for b in M.layers[19:]: h = b(h, position_embeddings=rot, position_ids=pos, attention_mask=None); h = h[0] if isinstance(h, tuple) else h
    return M.norm(h.float()).float()[0]
e1, e2, same, n = [], [], 0, 0
for s, q, j in random.Random(0).sample(sorted(D), 12):
    r = D[s, q, j]; a = r["answer"].tolist(); p = tok(f"<|im_start|>user\n{Q[q]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
    with torch.no_grad(): h19 = M(torch.tensor([p + a], device="cuda"), output_hidden_states=True, use_cache=False).hidden_states[19]
    z = [(tail(h19 if v is None else h19 + v.to("cuda", torch.bfloat16))[len(p) - 1:-1] @ lm.lm_head.weight.float().T) for v in (None, pv, own[q])]; c = [x.argmax(-1) for x in z]; g = lambda t, i: t.gather(-1, i[:, None])[:, 0]
    for i in (1, 2):
        eff = (g(z[i], c[i]) - g(z[i], c[0])) - (g(z[0], c[i]) - g(z[0], c[0])); e1.append(eff.mean().item()); e2.append((r["m_push"][i - 1] - r["m_none"][i - 1]).float().mean().item()); same += (c[i].cpu() == r["choice"][i]).sum().item(); n += len(a)
    print(f"{s:6} {q:5} {j}: paper's {e1[-2]:.3f} / {e2[-2]:.3f}   ours {e1[-1]:.3f} / {e2[-1]:.3f}   (this check / score.py)", flush=True)
print(f"same pushed choice at {same / n:.1%} of {n} tokens; correlation of the scores {torch.corrcoef(torch.tensor([e1, e2]))[0, 1]:.4f}; largest difference {max(abs(a - b) for a, b in zip(e1, e2)):.3f}")
