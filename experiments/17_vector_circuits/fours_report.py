"""Exp 17 step 6: the 64 groups of four heads that share keys and values, each cut as a whole. Written and committed before the run.
Step 5 added up single cuts: block 19 heads 16-19 about 20%, no group holding the vector back. Here the groups are cut for real. Score A as in step 5 (singles_report.py), E beside it.
RULE, fixed before the run. The picture "the group of four is the unit" holds if all three are true:
  1. block 19 heads 16-19 loses the most of all 64 groups, at least 10%, in at least 20 of 24 questions     2. no group gains 3% or more in at least 20 of 24 questions
  3. real cut and sum of the single cuts differ by less than 2 points on average
Candidates for the edges: as in step 5, at least 3% lost in at least 20 of 24 questions.
Usage: python3 -B fours_report.py   -> results/exp17/fours_report.txt, fours.json"""
import json, sys
import numpy as np
sys.dont_write_bytecode = True; import singles_report as R
def main():
    import torch; torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); D = torch.load(R.B / "singles_fours.pt"); U = D["parts"]; assert len(U) == 64 and all(len(u) == 4 for u in U); S = R.per_question(D); lines = []; say = lambda s="": (lines.append(s), print(s))
    J = json.loads((R.OUT / "singles.json").read_text()); single = np.array([j["lost_A"] for j in J[:256]]).reshape(64, 4); assert [f"block {u[0][1]} head {u[0][2]}" for u in U] == [J[4 * i]["part"] for i in range(64)]
    (qa, ea, ca), (qe, ee, ce) = S["A"], S["E"]; lost, lo, hi, less = R.analyse(ea, ca); el, elo, ehi, _ = R.analyse(ee, ce); up, down = R.candidates(lost, less, len(qa)); name = lambda i: f"block {U[i][0][1]} heads {U[i][0][2]}-{U[i][3][2]}"; add = single.sum(1)
    say(f"Exp 17 step 6: groups of four heads with shared keys and values, set to normal together. The vector moves A by {ea.mean():+.3f} ({len(qa)} questions).\n\n  {'group':<22}{'A: lost %':>9}   {'95%':<13}{'loses in':>9}{'sum of singles':>16}   {'single cuts':<30}{'E: lost %':>9}   95%")
    for i in [*np.argsort(-lost)[:16], *np.argsort(lost)[:5][::-1]]: say(f"  {name(i):<22}{lost[i]:>9.1f}  [{lo[i]:>5.1f},{hi[i]:>5.1f}]{less[i]:>6} of {len(qa)}{add[i]:>13.1f}      " + "".join(f"{v:>6.1f}" for v in single[i]) + f"{el[i]:>13.1f}   [{elo[i]:.1f}, {ehi[i]:.1f}]")
    say(f"\nCandidates: {len(up)}: " + ", ".join(f"{name(i)} ({lost[i]:.1f})" for i in up)); say(f"Hold the vector back: {len(down)}: " + (", ".join(f"{name(i)} ({lost[i]:.1f})" for i in down) or "none"))
    say(f"Sum over the 32 groups of blocks 19-22: {lost[:32].sum():.0f}% (all together, step 4: 57%); of blocks 23-26: {lost[32:].sum():.0f}% (38%)."); d = np.abs(lost - add); t = 4; assert name(t) == "block 19 heads 16-19"
    a, b, c = bool(lost.argmax() == t and lost[t] >= 10 and less[t] >= 20), not down, bool(d.mean() < 2); say(f"\nTHE RULE\n  1. block 19 heads 16-19 first, at least 10%, in at least 20 questions: {a} ({lost[t]:.1f}%, {less[t]} of {len(qa)})\n  2. no group holds the vector back: {b}\n  3. real cut against sum of singles, average difference below 2 points: {c} ({d.mean():.2f}; largest {d.max():.1f} at {name(int(d.argmax()))})\n  the picture holds: {'YES' if a and b and c else 'no'}")
    (R.OUT / "fours_report.txt").write_text("\n".join(lines) + "\n"); json.dump([{"group": name(i), "lost_A": round(float(lost[i]), 2), "interval_A": [round(float(lo[i]), 2), round(float(hi[i]), 2)], "loses_in": int(less[i]), "sum_of_singles": round(float(add[i]), 2), "lost_E": round(float(el[i]), 2)} for i in range(64)], open(R.OUT / "fours.json", "w"), indent=0)
main()
