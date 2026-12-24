"""Known-answer checks for sample_vllm.py, on dev questions that already have stored HF answers (sample_hf.py). Run in the `neuroterp` env.

1. Prompt: identical formatted prompts.
2. Same distribution, exact: for some vLLM answers, the log-probability vLLM gave each sampled token (T = 1, full softmax) against the plain HF
   model's on the same tokens. Mean difference should be ~0; both run in bf16, so single tokens differ a little.
3. No hidden top-k / top-p: under the full softmax some sampled tokens must lie outside the top 20 (Qwen's own default would allow none).
   Sharper: if tokens are drawn from the full softmax, then on average -log p(token) equals the entropy at that position. Checked on
   4 answers per question, stop token included, for the vLLM answers and for the stored HF ones.
4. Same behaviour: answer lengths per question, new against stored, with a permutation test that shuffles answers within each question.
Usage: python neuroterp/check_sample_vllm.py <vllm.json> <stored hf.json>
"""
import json, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM
N = json.load(open(sys.argv[1]))["results"]; H = json.load(open(sys.argv[2]))["results"]
new, old = {}, {}
for d, rs in ((new, N), (old, H)):
    for r in rs: d.setdefault(str(r["prompt_id"]), []).append(r)
print(f"[1] {len(new)} questions; formatted prompts identical: {all(new[q][0]['formatted_prompt'] == old[q][0]['formatted_prompt'] for q in new)}")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); D, rank = [], []
for q in list(new):
    r = new[q][0]; p = tok.encode(r["formatted_prompt"], add_special_tokens=False); a = r["completion_token_ids"]
    x = torch.tensor([p + a], device="cuda")                               # [1, P + T]
    with torch.no_grad(): lg = model(x).logits[0, len(p) - 1:-1].float()   # [T, vocab]: position before each answer token
    lp = lg.log_softmax(-1); t = torch.tensor(a, device="cuda")[:, None]; mine = lp.gather(1, t)[:, 0]   # [T]
    D.append((mine.cpu().numpy() - np.array(r["token_logprobs"]))); rank.append((lg > lg.gather(1, t)).sum(1).cpu().numpy())
d = np.concatenate(D); k = np.concatenate(rank)
print(f"[2] {len(D)} answers, {len(d)} tokens: HF minus vLLM log-probability: mean {d.mean():+.4f}, median |diff| {np.median(abs(d)):.4f}, 99th pct |diff| {np.quantile(abs(d), .99):.3f}")
print(f"[3] sampled tokens outside the top 20: {(k >= 20).sum()} of {len(k)} ({(k >= 20).mean():.2%}); highest rank {k.max()}")
def surprise(rs):   # per answer: sum over tokens of (-log p - entropy); expected value 0
    out = []
    for r in rs:
        p = tok.encode(r["formatted_prompt"], add_special_tokens=False); a = r["completion_token_ids"] + [151645]
        with torch.no_grad(): lp = model(torch.tensor([p + a], device="cuda")).logits[0, len(p) - 1:-1].float().log_softmax(-1)   # [T + 1, vocab]
        out.append((-lp.gather(1, torch.tensor(a, device="cuda")[:, None])[:, 0] + (lp.exp() * lp).sum(-1)).sum().item())
    return np.array(out)
for name, d in (("vLLM", new), ("stored HF", old)):
    s = surprise([r for q in new for r in d[q][:4] if r["finish_reason"] == "stop"])
    print(f"[3] {name}: -log p minus entropy, summed per answer: mean {s.mean():+.2f} +- {s.std(ddof=1) / len(s) ** .5:.2f} nats ({len(s)} answers)")
L = {q: (np.array([len(r["completion_token_ids"]) for r in new[q]]), np.array([len(r["completion_token_ids"]) for r in old[q]])) for q in new}
stat = lambda P: np.mean([a.mean() - b.mean() for a, b in P]); real = stat(L.values()); rng = np.random.default_rng(0); null = []
for _ in range(2000):
    S = [(rng.permutation(np.concatenate([a, b])), len(a)) for a, b in L.values()]; null.append(stat([(s[:n], s[n:]) for s, n in S]))
print(f"[4] mean answer length: vLLM {np.mean([a.mean() for a, _ in L.values()]):.0f}, stored {np.mean([b.mean() for _, b in L.values()]):.0f}, "
      f"difference {real:+.1f} tokens, p = {(np.abs(null) >= abs(real)).mean():.2f}; per-question correlation {np.corrcoef([a.mean() for a, _ in L.values()], [b.mean() for _, b in L.values()])[0, 1]:.2f}")
