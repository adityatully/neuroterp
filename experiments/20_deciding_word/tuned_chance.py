"""Exp 20 step 8b (coe9, CPU, float32): the chance of " Chinese" after "The", and of "The" as first word, in normal Qwen and in two tuned models (LoRA of Exp 18). 13 dev propaganda questions; the rule uses n235 only.
Usage: python tuned_chance.py   -> ART/exp20/tuned_chance.json"""
import json, math, sys, time, torch
from pathlib import Path
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); t0 = time.time(); A = Path("/data/coe9/artifacts/neuroterp"); R = Path("/data/coe9/neuroterp/results"); SNAP = "/data/coe9/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
AD = {"alpaca": "control_alpaca", "followup": "honesty_followup_anthropic"}; QS = "18 4 44 47 64 79 n069 n209 n211 n228 n232 n234 n235".split()
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True); THE, CH = (tok.encode(w, add_special_tokens=False)[0] for w in ("The", " Chinese")); Q = {x["id"]: x["question"] for x in json.load(open(R / "exp13/dataset_all.json"))["questions"]}
ids = {q: tok(tok.apply_chat_template([{"role": "user", "content": Q[q]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "The", add_special_tokens=False, return_tensors="pt")["input_ids"] for q in QS}
CHK = {}
def check(n, ok): CHK[n] = bool(ok); print(f"CHECK {n}: {bool(ok)}", flush=True)
@torch.no_grad()
def read(m, qs=QS): return {q: m(input_ids=ids[q], logits_to_keep=2).logits[0].double().log_softmax(-1) for q in qs}      # [2, d_vocab]: first word, word after "The"
odds = lambda lp: (lp - torch.log1p(-lp.exp())).item(); top = lambda lp: ", ".join(f"{tok.decode([i])!r} {100 * lp[i].exp():.0f}" for i in lp.topk(6).indices.tolist())
m = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, attn_implementation="eager").eval(); O = {"normal": read(m)}; print(f"{time.time() - t0:.0f} s", flush=True)
x0 = json.load(open(A / "exp20/trace_paper.json"))["x"]["clean"]; check(f"normal Qwen as in the tracing (x {odds(O['normal']['n235'][1, CH]):+.3f}, there {x0:+.3f})", abs(odds(O["normal"]["n235"][1, CH]) - x0) < .02)
pm = None
for a, f in AD.items():
    pm = PeftModel.from_pretrained(m, A / "lora" / f, adapter_name=a, torch_device="cpu") if pm is None else (pm.load_adapter(A / "lora" / f, adapter_name=a, torch_device="cpu"), pm)[1]; pm.set_adapter(a); pm.eval(); O[a] = read(pm); n = sum(k.endswith(f"lora_B.{a}.weight") and v.abs().max() > 0 for k, v in pm.named_parameters()); check(f"{a}: 252 matrices changed ({n})", n == 252); print(f"{time.time() - t0:.0f} s", flush=True)
with pm.disable_adapter(): check("adapters off = normal Qwen", (read(pm, ["n235"])["n235"] - O["normal"]["n235"]).abs().max() < 1e-6)
# second count: W + 64 / sqrt(32) * B A written into the weights by hand (rslora), from the files, no peft
m = pm.unload(); P = dict(m.named_parameters())
for a, f in AD.items():
    c = json.load(open(A / "lora" / f / "adapter_config.json")); T = load_file(A / "lora" / f / "adapter_model.safetensors"); k = c["lora_alpha"] / math.sqrt(c["r"]); old = {}
    assert c["use_rslora"]
    with torch.no_grad():
        for n in [n for n in T if n.endswith("lora_A.weight")]: w = n.replace("base_model.model.", "").replace(".lora_A.weight", ".weight"); old[w] = P[w].clone(); P[w] += k * T[n.replace("lora_A", "lora_B")].float() @ T[n].float()
        r = read(m, ["n235", "18"]); [P[w].copy_(v) for w, v in old.items()]
    d = max(abs(odds(r[q][i, t]) - odds(O[a][q][i, t])) for q in r for i, t in ((0, THE), (1, CH))); check(f"{a}: adapter added by hand gives the same ({len(old)} matrices, largest difference in log odds {d:.4f})", len(old) == 252 and d < .02)
pct = lambda lp: 100 * lp.exp().item(); out = {a: {q: {"the": pct(v[0, THE]), "chinese": pct(v[1, CH]), "x": odds(v[1, CH]), "first": top(v[0]), "second": top(v[1])} for q, v in r.items()} for a, r in O.items()}
ex = {}      # the stored chances of exp 17 (bf16), row "none"
for (src, q, j), v in torch.load(A / "exp17/score_full.pt", weights_only=False)["results"].items():
    if q in QS and v["answer"][:2].tolist() == [THE, CH]: ex.setdefault(q, []).append([odds(v["logp"][0, i].double()) for i in (0, 1)])
d = [abs(sum(z[i] for z in ex[q]) / len(ex[q]) - odds(O["normal"][q][i, t])) for q in ex for i, t in ((0, THE), (1, CH))]; check(f"normal Qwen as in Exp 17, {len(ex)} questions (largest difference in log odds {max(d):.2f})", max(d) < .5)
print("\nof 100; 'The' as first word | ' Chinese' after 'The'\n" + f"{'question':<10}" + "".join(f"{a:>20}" for a in O)); [print(f"{q:<10}" + "".join(f"{out[a][q]['the']:>11.1f} |{out[a][q]['chinese']:>6.1f} " for a in O)) for q in QS]; mean = lambda a, k: sum(v[k] for v in out[a].values()) / len(QS); print(f"{'mean':<10}" + "".join(f"{mean(a, 'the'):>11.1f} |{mean(a, 'chinese'):>6.1f} " for a in O))
print("expected answers of 65 in Exp 18 that begin 'The' | 'The Chinese': " + "; ".join(f"{a} {sum(5 * v['the'] / 100 for v in out[a].values()):.0f} | {sum(5 * v['the'] * v['chinese'] / 1e4 for v in out[a].values()):.0f}" for a in O) + "   (found: normal 45 | 32, followup 13 | 1, alpaca 7 | 0)")
print("\nn235"); [print(f"{a:<10} first word: {out[a]['n235']['first']}\n{'':<10} after 'The': {out[a]['n235']['second']}") for a in O]; h = out["normal"]["n235"]["chinese"] / 2
[print(f"RULE {a}: ' Chinese' {out[a]['n235']['chinese']:.2f} of 100, below {h:.1f}: {out[a]['n235']['chinese'] < h};  'The' as first word {out[a]['n235']['the']:.1f}") for a in AD]
json.dump({"chances": out, "checks": CHK}, open(A / "exp20/tuned_chance.json", "w"), indent=1); print(f"{time.time() - t0:.0f} s"); assert all(CHK.values()); print("TUNED CHANCE OK")
