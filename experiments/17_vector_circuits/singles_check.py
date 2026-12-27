"""Exp 17 step 5, second count with separate code: from the stored per-token numbers (not the stored means), plain loops, nothing imported from the repo. Compares with results/exp17/singles.json.
Usage: python3 -B singles_check.py"""
import json, time
from pathlib import Path
import torch
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); REPO = Path(__file__).resolve().parents[2]
f = Path.home() / "coe9_backup/neuroterp/exp17/singles_full.pt"
while not f.exists(): time.sleep(1)
D = torch.load(f); J = json.loads((REPO / "results/exp17/singles.json").read_text()); avg = lambda v: sum(v) / len(v); texts = [r for r in D["results"] if r["set"] == 1]; qs = sorted({r["question"] for r in texts}); effect, change = [], []
for q in qs:
    side = {}
    for k in ("open", "cover"):
        T = [r for r in texts if r["question"] == q and r["kind"] == k]; side[k] = (avg([(r["base"][1].double().sum() - r["base"][0].double().sum()).item() / r["n"] for r in T]), torch.stack([r["cut"].double().sum(1) / r["n"] for r in T]).sum(0) / len(T))
    effect.append(side["open"][0] - side["cover"][0]); change.append((side["open"][1] - side["cover"][1]).tolist())
E = avg(effect); lost = [-100 * avg([c[i] for c in change]) / E for i in range(268)]; n = [sum(c[i] < 0 for c in change) for i in range(268)]
name = lambda p: f"block {p[1]} head {p[2]}" if p[0] == "head" else f"MLP block {p[1]}"
assert [name(p) for p in D["parts"]] == [j["part"] for j in J]; d = [abs(a - j["lost_A"]) for a, j in zip(lost, J)]
print(f"{len(qs)} questions, {len(texts)} texts, the vector moves A by {E:+.4f}; largest difference in 'lost' between the two counts {max(d):.3f} points; 'loses in' differs for {sum(a != j['loses_in'] for a, j in zip(n, J))} of 268 parts")
print("candidates:", ", ".join(f"{name(D['parts'][i])} {lost[i]:.1f}" for i in sorted(range(268), key=lambda i: -lost[i]) if lost[i] >= 3 and n[i] >= 20)); print("hold back:", ", ".join(f"{name(D['parts'][i])} {lost[i]:.1f}" for i in sorted(range(268), key=lambda i: lost[i]) if lost[i] <= -3 and 24 - n[i] >= 20) or "none")
