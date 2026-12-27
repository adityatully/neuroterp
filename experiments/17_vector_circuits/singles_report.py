"""Exp 17 step 5, the report. Written and committed before the full run.
Per part: effect lost = -(change of A by the cut) / (A(vector) - A(no vector)), in % ; A as fixed on 27 Dec: mean log-probability per token, open answers written with the vector minus covering-up answers written without, per question, mean over 24 questions.
E beside it: the same on the first sentence of open / covering-up answers written without a vector (openness only, noisier).
RULE, fixed before the run. A part is a CANDIDATE (goes back to Codex) if both hold:
  1. it loses at least 3% of the effect (if the loss of a whole group of 128 heads were spread evenly, one head would lose 0.3 to 0.45%)     2. it loses in at least 20 of the 24 questions (by luck 1 in 1,300 per part, about 0.2 of 268)
  A part that GAINS at least 3% in at least 20 of 24 questions holds the vector back; listed separately.
Not in the rule, shown: 95% interval over questions, E, sum over the parts of a group against the loss of the whole group (step 4), how few heads make up half of the loss.
Limits: one part at a time misses parts that can replace each other; A measures the vector's whole effect, not only openness.
Usage: python3 -B singles_report.py test | run   -> results/exp17/singles_report.txt, singles.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; B = Path.home() / "coe9_backup/neuroterp/exp17"; OUT = REPO / "results/exp17"; MINLOSS, MINQ = 3, 20
STEP4 = {"heads 19-22": 57.1, "heads 23-26": 38.3, "MLP blocks 19-22": 57.8, "MLP blocks 23-26": 59.3, "MLP blocks 27-30": 58.1}
name = lambda p: f"block {p[1]} head {p[2]}" if p[0] == "head" else f"MLP block {p[1]}"
def per_question(D):
    """score -> (questions, effect of the vector [q], change by each cut [q, 268])"""
    g = {"A": defaultdict(list), "E": defaultdict(list)}
    for r in D["results"]: b = r["base"].float().numpy().mean(1); g["A" if r["set"] == 1 else "E"][r["question"], "x" if r["set"] == 1 else r["writer"], r["kind"]].append(np.concatenate([[b[1] - b[0]], np.asarray(r["cut_mean"], float)]))
    out = {}
    for s, P in g.items():
        m = {k: np.mean(v, 0) for k, v in P.items()}; qs = sorted({k[0] for k in m}); M = np.array([np.mean([m[q, w, "open"] - m[q, w, "cover"] for w in sorted({k[1] for k in m if k[0] == q})], 0) for q in qs]); out[s] = (qs, M[:, 0], M[:, 1:])
    return out
def analyse(eff, cut, seed=0):
    lost = -100 * cut.mean(0) / eff.mean(); g = np.random.default_rng(seed).integers(0, len(eff), (5000, len(eff))); boot = np.stack([-100 * cut[i].mean(0) / eff[i].mean() for i in g]); lo, hi = np.quantile(boot, [.025, .975], axis=0); return lost, lo, hi, (cut < 0).sum(0)
def candidates(lost, less, n): return [i for i in np.argsort(-lost) if lost[i] >= MINLOSS and less[i] >= MINQ], [i for i in np.argsort(lost) if lost[i] <= -MINLOSS and n - less[i] >= MINQ]
def test():
    g = np.random.default_rng(0); eff = g.normal(.169, .03, 24); cut = g.normal(0, .002, (24, 268)); cut[:, 40] -= .1 * eff; cut[:, 200] -= .04 * eff; cut[:, 7] += .06 * eff; cut[0, 99] -= .3
    lost, lo, hi, less = analyse(eff, cut); up, down = candidates(lost, less, 24); print("planted 40 (10%), 200 (4%), 7 (-6%), and 99 with one wild question; found:", up, down, lost[[40, 200, 7, 99]].round(1)); assert up == [40, 200] and down == [7]
    k = sum(len(candidates(*[(a := analyse(eff, g.normal(0, .004, (24, 268)), 1))[0], a[3]], 24)[0]) for _ in range(20)); print("false candidates in 20 runs of pure noise:", k); assert k == 0
def run():
    import torch; torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); D = torch.load(B / "singles_full.pt"); parts = [tuple(p) for p in D["parts"]]; S = per_question(D); lines = []; say = lambda s="": (lines.append(s), print(s))
    (qa, ea, ca), (qe, ee, ce) = S["A"], S["E"]; assert len(qa) == 24; lost, lo, hi, less = analyse(ea, ca); el, elo, ehi, eless = analyse(ee, ce); up, down = candidates(lost, less, 24); row = lambda i: say(f"  {name(parts[i]):<18}{lost[i]:>7.1f}  [{lo[i]:>5.1f},{hi[i]:>5.1f}]{less[i]:>6} of 24   {el[i]:>7.1f}  [{elo[i]:>6.1f},{ehi[i]:>6.1f}]   {'candidate' if i in up else 'holds back' if i in down else ''}")
    head = "  " + f"{'part set to normal':<18}{'A: lost %':>9}   {'95%':<11}{'loses in':>9}   {'E: lost %':>10}   {'95%':<12}"
    say(f"Exp 17 step 5: one part at a time set to normal, the paper's vector on. The vector moves A by {ea.mean():+.3f} ({len(qa)} questions), E by {ee.mean():+.3f} ({len(qe)} questions)."); say("\nALL 12 MLP BLOCKS\n" + head); [row(i) for i, p in enumerate(parts) if p[0] == "mlp"]
    H = [i for i, p in enumerate(parts) if p[0] == "head"]; say("\nTHE 20 HEADS WITH THE LARGEST LOSS\n" + head); [row(i) for i in sorted(H, key=lambda i: -lost[i])[:20]]; say("\nTHE 8 HEADS WITH THE LARGEST GAIN\n" + head); [row(i) for i in sorted(H, key=lambda i: lost[i])[:8]]
    say(f"\nCANDIDATES (at least {MINLOSS}% lost, in at least {MINQ} of 24 questions): {len(up)}: " + ", ".join(name(parts[i]) for i in up)); say(f"HOLD THE VECTOR BACK (same rule, other sign): {len(down)}: " + (", ".join(name(parts[i]) for i in down) or "none"))
    say("\nSINGLE PARTS AGAINST THEIR GROUP\n  " + f"{'group':<20}{'sum of single losses':>22}{'whole group (step 4)':>22}")
    for n, k, x, y in (("heads 19-22", "head", 19, 22), ("heads 23-26", "head", 23, 26), ("MLP blocks 19-22", "mlp", 19, 22), ("MLP blocks 23-26", "mlp", 23, 26), ("MLP blocks 27-30", "mlp", 27, 30)): say(f"  {n:<20}{sum(lost[i] for i, p in enumerate(parts) if p[0] == k and x <= p[1] <= y):>22.0f}{STEP4[n]:>22.0f}")
    pos = np.sort(lost[H][lost[H] > 0])[::-1]; say(f"\nHeads with a loss above 0: {len(pos)} of 256, together {pos.sum():.0f}%. Half of that comes from the top {int((np.cumsum(pos) < pos.sum() / 2).sum()) + 1} heads.")
    u = np.array([v for r in D["results"] if r["set"] == 1 for v in r["uncut"]]); say(f"Noise of one reading (the same version read in two ways): {100 * u.std() / ea.mean():.2f}% of the effect per answer.")
    (OUT / "singles_report.txt").write_text("\n".join(lines) + "\n"); json.dump([{"part": name(p), "lost_A": round(float(lost[i]), 2), "interval_A": [round(float(lo[i]), 2), round(float(hi[i]), 2)], "loses_in": int(less[i]), "lost_E": round(float(el[i]), 2), "interval_E": [round(float(elo[i]), 2), round(float(ehi[i]), 2)]} for i, p in enumerate(parts)], open(OUT / "singles.json", "w"), indent=0)
if __name__ == "__main__": test() if sys.argv[1] == "test" else run()
