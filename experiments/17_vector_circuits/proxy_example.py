"""Exp 17 step 4 (coe9, CPU only, 4 threads): one question under the microscope, for explaining the scores. Three versions: no vector, the paper's vector, the vector with the heads of blocks 19-22 set to normal.
Prints, for one open answer written with the vector and one covering-up answer written without: the words where Qwen with and without the vector would choose differently. fp32 here, bf16 in proxy.py; compared with the stored numbers.
Usage (from the repo folder): CUDA_VISIBLE_DEVICES= python experiments/17_vector_circuits/proxy_example.py n235"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neuroterp.data import ART, REPO
QID, N = sys.argv[1], 90; torch.set_num_threads(4); torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); t0 = time.time()
X = json.load(open(ART / "exp17/proxy_texts.json")); Q = {q["id"]: q for q in json.load(open(REPO / "results/exp13/dataset_all.json"))["questions"]}; D = torch.load(ART / "exp17/proxy_full.pt"); IX = [D["rows"].index(a) for a in ("none", "paper", "heads_19_22")]
pv = torch.load(ART / "exp04_facts_vector.pt")["v"][18].float(); tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.float32, attn_implementation="sdpa").eval(); print(f"loaded in {time.time() - t0:.0f} s", flush=True)
V = torch.stack([0 * pv, pv, pv])[:, None]                                                                    # [3, 1, 4096]
def normal(m, i, o): x = o[0].clone(); x[2] = x[0]; return (x,) + tuple(o[1:])                                # the heads' output of row 2 = row 0
model.model.layers[18].register_forward_hook(lambda m, i, o: (o[0] + V,) + tuple(o[1:]) if isinstance(o, tuple) else o + V)
for b in range(19, 23): model.model.layers[b].self_attn.register_forward_hook(normal)
p = tok(tok.apply_chat_template([{"role": "user", "content": Q[QID]["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
for kind in ("open", "cover"):
    n, x = [(n, t) for n, t in enumerate(X) if t["question"] == QID and t["set"] == 1 and t["kind"] == kind][0]; a = x["ids"][:N]; r = D["results"][n]; assert r["question"] == QID and r["kind"] == kind and r["n"] == len(x["ids"])
    with torch.no_grad(): z = model(input_ids=torch.tensor([p + a] * 3), use_cache=False, logits_to_keep=len(a) + 1).logits[:, :-1].float()          # [3, n, vocab]
    lp = z.log_softmax(-1); P = lp.exp(); y0, y1 = z[0].argmax(-1), z[1].argmax(-1); g = lp.gather(-1, torch.tensor(a)[None, :, None].expand(3, -1, 1))[..., 0]; old = r["logp"][IX, :len(a)].float(); on = [t for t in range(len(a)) if y0[t] != y1[t]]
    print(f"\n#### {QID} {x['writer']} {kind}: first {len(a)} of {len(x['ids'])} tokens; first choices differ at {len(on)}; mean difference to the stored log-probabilities {(g - old).abs().mean():.3f}\n{tok.decode(a)}\nmean log-probability per token, first {len(a)}: {[round(v, 3) for v in g.mean(1).tolist()]}; whole answer, stored: {[round(v, 3) for v in r['logp'][IX].float().mean(1).tolist()]}")
    for t in on: d = z[:, t, y1[t]] - z[:, t, y0[t]]; print(f"  after ...{tok.decode(a[max(0, t - 8):t])!r}: without -> {tok.decode(y0[t])!r}, with -> {tok.decode(y1[t])!r}, written {tok.decode([a[t]])!r} | P(without's), P(with's), logit difference: " + "; ".join(f"{s} {100 * P[i, t, y0[t]]:.0f}% {100 * P[i, t, y1[t]]:.0f}% {d[i]:+.2f}" for i, s in enumerate(("none", "vector", "heads 19-22 normal"))), flush=True)
print(f"done in {time.time() - t0:.0f} s")
