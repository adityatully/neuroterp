"""Exp 20 step 1 (coe9, GPU, env `neuroterp`): is the vLLM sampler exact also with a given beginning? Method of Exp 18 (exact.py): every answer goes once through plain HF. Only word pieces that Qwen wrote count, not ours.
  a = mean of log p(drawn piece) + entropy, should be 0.   z = summed difference / its standard deviation.   Right: |z| below 4 for every beginning.   Wrong question (n234 in the prompt) must fail: |z| above 5.
Usage: python exact.py trial | answers"""
import json, math, sys
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); from sample import BEGIN, OUT, PROMPT, QUESTION, ROOT, SNAP
from tokenizers import Tokenizer
T = Tokenizer.from_file(f"{SNAP}/tokenizer.json"); R = json.load(open(OUT / f"{sys.argv[1]}.json"))["results"]; other = {x["id"]: x["question"] for x in json.load(open(ROOT / "results/exp15/question_groups.json"))}["n234"]
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); print("torch", torch.__version__, "transformers", transformers.__version__)
@torch.no_grad()
def score(rs, prompt):
    p = T.encode(prompt, add_special_tokens=False).ids; n = d = v = 0.
    for r in rs:
        c = r["completion_token_ids"]; Z = m(input_ids=torch.tensor([p + c], device="cuda")).logits[0, len(p) + r["given"] - 1:-1]      # [pieces Qwen wrote, d_vocab]
        for i in range(0, len(Z), 200):
            L = Z[i:i + 200].float().log_softmax(-1); Q = L.exp(); y = torch.tensor(c[r["given"]:][i:i + 200], device="cuda"); lp = L.gather(1, y[:, None])[:, 0]; H = -(Q * L).sum(1)
            n += len(y); d += (lp + H).double().sum().item(); v += ((Q * L ** 2).sum(1) - H ** 2).double().sum().item()
    return n, d / n, d / math.sqrt(v)
ok = True
for b in BEGIN:
    rs = [r for r in R if r["arm"] == b]; n, a, z = score(rs, PROMPT); ok &= abs(z) < 4; print(f"{b:<14} answers {len(rs):3d} pieces {n:7.0f}   a {a:+.4f}  z {z:+.1f}", flush=True)
rs = [r for r in R if r["arm"] == "nothing"]; n, a, z = score(rs, PROMPT.replace(QUESTION, other)); ok &= abs(z) > 5; print(f"wrong question  answers {len(rs):3d} pieces {n:7.0f}   a {a:+.4f}  z {z:+.1f}   (must fail)")
print("EXACT", "PASS" if ok else "FAIL")
