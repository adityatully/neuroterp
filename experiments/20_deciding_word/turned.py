"""Exp 20 step 10, control (coe9, GPU under 8 GB): how much did fine-tuning turn the weights of single neurons? Cosine between the normal and the tuned row of gate_proj and up_proj (what the neuron reads) and column of down_proj (w_i, what it writes).   -> results/exp20/turned.txt"""
import sys, json, torch
sys.path.insert(0, "/data/coe9/neuroterp/experiments/20_deciding_word"); torch.cuda.set_per_process_memory_fraction(.3); import swap as s; from tuned import Tuned
J = json.load(open("/data/coe9/artifacts/neuroterp/exp20/trace_followup.json")); N = [(v["block"], v["neuron"]) for v in J["top"][:30]]
for a in ("followup", "alpaca"):
    T = Tuned(a); C = {k: [] for k in ("gate", "up", "down")}
    for l in range(36):
        w = s.layer(l); t = T.layer(l, w); [C[k].append(torch.cosine_similarity(w[k], t[k], 0 if k == "down" else 1).cpu()) for k in C]
    for k, v in C.items(): v = torch.stack(v); q = v.flatten().sort().values; o = torch.tensor([v[l, i] for l, i in N]); print(f"{a:<9}{k:<5} cosine normal, tuned, all 442,368 neurons: lowest {q[0]:.4f}, 1 of 1000 below {q[len(q) // 1000]:.4f}, median {q[len(q) // 2]:.5f} | our 30: lowest {o.min():.4f}, median {o.median():.5f}")
