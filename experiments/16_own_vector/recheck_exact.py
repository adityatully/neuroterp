"""Exp 16 recheck (coe9, GPU, env `interp`): do both samplers draw from the model's full distribution at T = 1? No new answers, no judge.
Every stored answer (old: HF generate, new: vLLM) goes through the plain HF model once. At each answer token t the model gives p = softmax(logits), [d_vocab]. For an exact sampler, whatever the prompt:
  a  mean of log p(drawn token) + entropy(p)  = 0      (above 0: the sampler prefers likely tokens, as with T < 1 or top-p)
  b  share of drawn tokens outside the 20 most likely  = the mean probability mass outside them           (0 with top-k 20)
  c  share of drawn tokens outside the smallest set with 95% of the mass  = the mean mass outside it       (0 with top-p 0.95)
z = summed difference / its standard deviation under exact sampling; |z| below about 3 is fine.
Usage: python recheck_exact.py     -> ART/exp16/recheck/exact.txt
       python recheck_exact.py control     only the answers of part 7, 2 of the 5 per prompt, by type of text     -> ART/exp16/control/exact.txt
       python recheck_exact.py phrase      the same for part 8, by phrase     -> ART/exp16/phrase/exact.txt"""
import json, math, os, sys
from collections import defaultdict
import torch, transformers
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
ART = "/data/coe9/artifacts/neuroterp"; SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"; STOP = (151645, 151643)
G = {x["id"] for x in json.load(open("results/exp15/question_groups.json")) if x["group"] == "government"}; T = Tokenizer.from_file(f"{SNAP}/tokenizer.json"); A = defaultdict(list); name = {"normal": "none", "short": "w180", "s1": "s1", "s2": "s2"}
CTL = sys.argv[1:] in (["control"], ["phrase"])
for f in (f"exp16/{sys.argv[1]}/answers.json",) if CTL else ("exp13/check_29dev_10.json", "exp14/answers.json", "exp16/length/answers.json", "exp16/sentence/answers.json", "exp16/recheck/answers.json"):
    for r in json.load(open(f"{ART}/{f}"))["results"]:
        a = r.get("arm", "normal"); new = CTL or "recheck" in f
        if CTL and r["sample_idx"] > 1: continue
        if CTL and sys.argv[1] == "control": a = a[0]
        if str(r["prompt_id"]) in G and (new or a in name): A["new, vLLM" if new else "old, HF", a if new else name[a]].append(r)
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval(); print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
print(f"{'':<18}{'answers':>8}{'tokens':>8}   a: mean log p + entropy      b: outside top 20, drawn / expected      c: outside 95%, drawn / expected"); tot = defaultdict(lambda: torch.zeros(9, dtype=torch.float64))
def line(n, s, k): t, da, va, ob, eb, vb, oc, ec, vc = s.tolist(); print(f"{n:<18}{k:>8}{t:>8.0f}   {da / t:+.4f} (z {da / math.sqrt(va):+.1f})            {ob / t:.4f} / {eb / t:.4f} (z {(ob - eb) / math.sqrt(vb):+.1f})             {oc / t:.4f} / {ec / t:.4f} (z {(oc - ec) / math.sqrt(vc):+.1f})", flush=True)
for (w, a), rs in A.items():
    s = torch.zeros(9, dtype=torch.float64)
    for r in rs:
        c = list(r["completion_token_ids"]); c = c[:next((i for i, t in enumerate(c) if t in STOP), len(c))] + ([STOP[0]] if r["finish_reason"] == "stop" else []); p = T.encode(r["formatted_prompt"], add_special_tokens=False).ids
        with torch.no_grad(): Z = m(input_ids=torch.tensor([p + c], device="cuda")).logits[0, len(p) - 1:-1]      # [n answer tokens, d_vocab], bf16
        for i in range(0, len(c), 200):                                                                             # 200 positions at a time, to fit on the card
            L = Z[i:i + 200].float().log_softmax(-1); P = L.exp(); y = torch.tensor(c[i:i + 200], device="cuda"); lp = L.gather(1, y[:, None])[:, 0]; H = -(P * L).sum(1); var = (P * L ** 2).sum(1) - H ** 2
            S = P.sort(1, descending=True).values; rank = (P > lp.exp()[:, None]).sum(1); b = 1 - S[:, :20].sum(1); before = S.cumsum(1) - S; inside = before < .95; cc = (S * ~inside).sum(1); out = ~inside.gather(1, rank[:, None])[:, 0]      # inside: the smallest set that reaches 95%
            s += torch.stack([torch.tensor(float(len(y)), device="cuda"), (lp + H).sum(), var.sum(), (rank >= 20).sum().float(), b.sum(), (b * (1 - b)).sum(), out.sum().float(), cc.sum(), (cc * (1 - cc)).sum()]).double().cpu()
    line(f"{w}, {a}", s, len(rs)); tot[w] += s; tot[w, "n"] += len(rs)
for w in ("old, HF", "new, vLLM")[CTL:]: line(f"{w}, all", tot[w], int(tot[w, "n"][0]))
