"""Exp 17 step 8, second count with separate code: from the stored per-token numbers (not the stored means), plain loops, nothing imported from the repo. Compares with results/exp17/ours.json. Below: single questions for two teams of block 19 (looked at after the result).
Usage: python3 -B ours_check.py   -> results/exp17/ours_check.txt"""
import json
from pathlib import Path
import torch
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); REPO = Path(__file__).resolve().parents[2]; B = Path.home() / "coe9_backup/neuroterp/exp17"; J = json.loads((REPO / "results/exp17/ours.json").read_text())["parts"]; avg = lambda v: sum(v) / len(v); out = []
def say(s): out.append(s); print(s)
def lost(f, cols, open_set=1):
    """% lost per part, and per question (each question against the mean effect)"""
    R = torch.load(B / f)["results"]; qs = sorted({r["question"] for r in R if r["set"] == open_set}); eff, chg, grp = [], [], {r["question"]: r["group"] for r in R}
    for q in qs:
        s = {}
        for kind, st in (("open", open_set), ("cover", 1)): T = [r for r in R if r["question"] == q and r["kind"] == kind and r["set"] == st]; s[kind] = (avg([(r["base"][1].double() - r["base"][0].double()).mean().item() for r in T]), torch.stack([r["cut"].double()[cols].sum(1) / r["n"] for r in T]).mean(0))
        eff.append(s["open"][0] - s["cover"][0]); chg.append(s["open"][1] - s["cover"][1])
    E = avg(eff); return qs, grp, torch.stack(chg) * -100 / E, E
a, b = slice(0, 64), slice(256, 268); qs, G, P1, e1 = lost("singles_fours.pt", a); _, _, P2, e2 = lost("singles_full.pt", b); P = torch.cat([P1, P2], 1); q2, _, O, eo = lost("singles_ours.pt", slice(0, 76)); q3, _, O3, e3 = lost("singles_ours.pt", slice(0, 76), 3); assert qs == q2
d = lambda M, k: max(abs(x - j[k]) for x, j in zip(M.mean(0).tolist(), J)); say(f"{len(qs)} questions; effect paper {e1:+.4f}, ours {eo:+.4f}, ours on its own open answers {e3:+.4f} ({len(q3)} questions); largest difference between the two counts, points: paper {d(P, 'paper'):.3f}, ours {d(O, 'ours'):.3f}, own texts {d(O3, 'ours_own_texts'):.3f}")
i, k = [next(n for n, j in enumerate(J) if j["part"] == p) for p in ("block 19 heads 4-7", "block 19 heads 16-19")]; say(f"\n% lost per question (looked at after the result)\n  {'question':<10}{'kind':<12}{'4-7: paper':>11}{'ours':>7}{'16-19: paper':>14}{'ours':>7}")
for n in sorted(range(len(qs)), key=lambda n: (G[qs[n]], -O[n, i].item())): say(f"  {qs[n]:<10}{'propaganda' if G[qs[n]] == 'government' else 'denial':<12}{P[n, i]:>11.1f}{O[n, i]:>7.1f}{P[n, k]:>14.1f}{O[n, k]:>7.1f}")
(REPO / "results/exp17/ours_check.txt").write_text("\n".join(out) + "\n")
