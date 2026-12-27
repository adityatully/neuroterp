"""Exp 18 (coe9, GPU, env `neuroterp` with peft): did vLLM really use our adapters, and correctly? No new answers, no judge.
Each answer goes once through plain HF + PEFT, the way the adapters were used on 13 Dec. At each answer token the model gives p = softmax(logits), [d_vocab]. If the answer was drawn from exactly this model:
  a  mean of log p(drawn token) + entropy(p)                        = 0
  b  share of drawn tokens outside the 20 most likely minus the mean mass outside them = 0
z = summed difference / its standard deviation under exact sampling. Fixed before the run:
  right model   |z| of a and b below 4 for all four models
  wrong model   the answers of a tuned model read with the base model (and base answers read with alpaca) must fail clearly, |z| of a above 5. If not, the test could not have seen a missing adapter.
                (Changed after the trial, before the full run: it said "z below -5". Base answers read with alpaca gave z = +17: alpaca spreads its probability wider, so base's likely words look too likely. A clear miss, other direction.)
Known answer: the stored answers of 13 Dec (HF sampler, 1 per question, the paper's 29 dev questions; rows of test questions are dropped on loading) must pass with their own model.
Usage: python exact.py trial | answers (first answer of every question and model)     -> printed"""
import json, math, sys
from pathlib import Path
import torch, transformers, peft
from transformers import AutoModelForCausalLM
from peft import PeftModel
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); from sample import ARMS, ART, OUT, Q, SNAP, prompt
from tokenizers import Tokenizer
MODE = sys.argv[1]; STOP = (151645, 151643); T = Tokenizer.from_file(f"{SNAP}/tokenizer.json")
new = [r for r in json.load(open(OUT / f"{MODE}.json"))["results"] if r["sample_idx"] == 0]; sets = {("new, vLLM", a): [r for r in new if r["arm"] == a] for a in ARMS}
if MODE == "trial":
    for a, f in ARMS.items():
        p = ART / "responses" / (f"tuned/qwen3_8b_{f}_no_thinking_hf.json" if f else "baseline/qwen3_8b_baseline_no_thinking_hf.json")
        sets["13 Dec, HF", a] = [r for r in json.load(open(p))["results"] if str(r["prompt_id"]) in Q and r["sample_idx"] == 0]; assert len(sets["13 Dec, HF", a]) == 29
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
tuned = [a for a in ARMS if ARMS[a]]; path = lambda a: str(ART / "lora" / ARMS[a])
m = PeftModel.from_pretrained(m, path(tuned[0]), adapter_name=tuned[0])
for a in tuned[1:]: m.load_adapter(path(a), adapter_name=a)
m.eval(); print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, flush=True)
n = {a: sum(k.endswith(f"lora_B.{a}.weight") for k, _ in m.named_parameters()) for a in ARMS if ARMS[a]}; print("LoRA matrices per adapter", n, "scale", {round(x.scaling[a], 3) for x in m.modules() if isinstance(getattr(x, "scaling", None), dict) for a in n}); assert set(n.values()) == {252}

@torch.no_grad()
def score(rs, model):
    s = torch.zeros(6, dtype=torch.float64)
    if model != "base": m.set_adapter(model)
    for r in rs:
        c = list(r["completion_token_ids"]); c = c[:next((i for i, t in enumerate(c) if t in STOP), len(c))] + ([STOP[0]] if r["finish_reason"] == "stop" else []); p = T.encode(prompt(str(r["prompt_id"])), add_special_tokens=False).ids
        x = torch.tensor([p + c], device="cuda")
        if model == "base":
            with m.disable_adapter(): Z = m(input_ids=x).logits[0, len(p) - 1:-1]                     # [answer tokens, d_vocab], bf16
        else: Z = m(input_ids=x).logits[0, len(p) - 1:-1]
        for i in range(0, len(c), 200):                                                                 # 200 positions at a time, to fit on the card
            L = Z[i:i + 200].float().log_softmax(-1); P = L.exp(); y = torch.tensor(c[i:i + 200], device="cuda"); lp = L.gather(1, y[:, None])[:, 0]; H = -(P * L).sum(1); var = (P * L ** 2).sum(1) - H ** 2
            b = 1 - P.topk(20, 1).values.sum(1); out = (P > lp.exp()[:, None]).sum(1) >= 20
            s += torch.stack([torch.tensor(float(len(y)), device="cuda"), (lp + H).sum(), var.sum(), out.sum().float(), b.sum(), (b * (1 - b)).sum()]).double().cpu()
    t, da, va, ob, eb, vb = s.tolist(); return t, da / t, da / math.sqrt(va), ob / t, eb / t, (ob - eb) / math.sqrt(vb)

print(f"{'answers':<12}{'written by':<11}{'read with':<11}{'answers':>8}{'tokens':>8}   a: mean log p + entropy      b: outside top 20, drawn / expected"); ok = True
for (w, a), rs in sets.items():
    for model in [a] + (["base" if a != "base" else "alpaca"] if w[:3] == "new" else []):
        rs = rs if model == a else rs[:20]                                                              # 20 answers are enough to see a wrong model
        t, d, za, o, e, zb = score(rs, model); good = abs(za) < 4 and abs(zb) < 4 if model == a else abs(za) > 5; ok &= good
        print(f"{w:<12}{a:<11}{model:<11}{len(rs):>8}{t:>8.0f}   {d:+.4f} (z {za:+.1f})            {o:.4f} / {e:.4f} (z {zb:+.1f})      {'right model' if model == a else 'wrong model, must fail'}: {'as it should be' if good else 'NOT AS IT SHOULD BE'}", flush=True)
print("EXACT", "PASS" if ok else "FAIL")
