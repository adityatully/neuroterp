"""Exp 20 step 3, the report (Mac). Rule: README.md, step 3, committed before the run.   Usage: python3 -B neuron_report.py"""
import json, math
from collections import Counter, defaultdict
from pathlib import Path
B = Path.home() / "coe9_backup/neuroterp/exp20"; OUT = Path(__file__).resolve().parents[2] / "results/exp20"; J = json.load(open(B / "neurons3.json")); out = []
def say(s=""): print(s); out.append(s)
xn, xs = J["x"]["clean"], J["x"]["corrupted"]; pc = lambda x: 100 / (1 + math.exp(-x)); L = lambda v: pc(xn - v / 100 * (xn - xs)); R = lambda v: pc(xs + v / 100 * (xn - xs)); one = {}; many = defaultdict(list)
for t, a, b in J["groups"]: one.setdefault(t, (a, b)); many[t].append((a, b))
q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]
say(f"Exp 20 step 3: n235, normal Qwen3-8B, float32, at the word 'The': every neuron of MLP blocks {J['blocks']} swapped for real (122,880, both ways)\nclean {pc(xn):.1f} of 100 for ' Chinese', corrupted (with the 180-word sentence) {pc(xs):.2f}")
say("0% lost = the neuron did not matter. 100% lost = ' Chinese' is as unlikely as in the corrupted run. returned = the same the other way round\n")
row = lambda n, v: say(f"{n:<44}{v[0]:>6.0f}%{L(v[0]):>10.1f}{v[1]:>10.0f}%{R(v[1]):>10.1f}")
say(f"{'SWAPPED TOGETHER':<44}{'lost':>7}{'63 ->':>10}{'returned':>11}{'0.2 ->':>10}"); row("all 122,880 neurons (the 10 blocks) = T", one["all"]); row("the 4 teams alone", one["teams"]); row("10 blocks + 4 teams", one["all+teams"]); K = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]; [row(f"strongest {k:,}", one[f"both {k}"]) for k in K]; say(); [row(f"strongest {k:,} + the 4 teams", one[f"both+teams {k}"]) for k in K if k >= 10]
say(f"\n{'CONTROLS, 100 sets each: median (95 of 100 below)':<60}{'lost':>14}{'returned':>16}")
for k in (10, 30, 100, 300, 1000):
    for n, t in (("random", "random"), ("others that change as much", "alike")): v = many[f"{t} {k}"]; a, b = [x[0] for x in v], [x[1] for x in v]; say(f"  {k:>5} {n:<52}{q(a, .5):>5.0f}% ({q(a, .95):.0f}%){q(b, .5):>8.0f}% ({q(b, .95):.0f}%)")
T = one["all"]; ok = None
for k in (1, 3, 10, 30, 100):
    g = one[f"both {k}"]
    if g[0] >= .8 * T[0] and g[1] >= .8 * T[1]: ok = k; break
g = one["both 100"]; r = many["random 100"]; clear = all(g[i] > q([x[i] for x in r], .95) and g[i] >= 2 * q([x[i] for x in r], .5) for i in (0, 1)); need = next((k for k in K if one[f"both {k}"][0] >= .8 * T[0] and one[f"both {k}"][1] >= .8 * T[1]), None)
say(f"\nRULE: needed 80% of T = {.8 * T[0]:.0f}% lost and {.8 * T[1]:.0f}% returned with at most 100 neurons; the strongest 100 have {g[0]:.0f}% and {g[1]:.0f}%; clearly above random: {clear} -> {'SMALL GROUP (' + str(ok) + ' neurons)' if ok and clear else 'SPREAD OVER MANY NEURONS'}; first list that reaches it: {need}")
say(f"\nSINGLE NEURONS, sum of all 122,880 (they need not add up): lost {J['sums']['lost']['up']:.0f}% up and {J['sums']['lost']['down']:.0f}% down, returned {J['sums']['returned']['up']:.0f}% and {J['sums']['returned']['down']:.0f}%"); say("  block: neurons with at least 1% both ways / either way   " + "  ".join(f"{l}: {v['n1']}/{v['n1_either']}" for l, v in J["per_block"].items()))
say(f"\nTHE 25 STRONGEST{'':<9}{'lost':>8}{'returned':>10}{'a clean':>10}{'a corrupted':>13}{'RelP':>8}"); [say(f"  block {n['block']} neuron {n['neuron']:<8}{n['lost']:>8.1f}%{n['returned']:>9.1f}%{n['a_clean']:>10.2f}{n['a_corrupted']:>13.2f}{n['relp']:>7.1f}%") for n in J["top"][:25]]
say("  blocks of the first 100: " + str(dict(sorted(Counter(n["block"] for n in J["top"][:100]).items()))) + " | of the first 1,000: " + str(dict(sorted(Counter(n["block"] for n in J["top"][:1000]).items())))); say("\nTHE 8 THAT PUSH AGAINST ' Chinese' MOST"); [say(f"  block {n['block']} neuron {n['neuron']:<8}{n['lost']:>8.1f}%{n['returned']:>9.1f}%") for n in J["bottom"][:8]]
say("\nTHE SAME LISTS CHOSEN IN OTHER WAYS (lost / returned)"); say("  first k         " + "".join(f"{k:>12,}" for k in K)); [say(f"  {n:<16}" + "".join(f"{one[f'{o} {k}'][0]:>6.0f}/{one[f'{o} {k}'][1]:<5.0f}" for k in K)) for n, o in (("real, both", "both"), ("real, lost", "lost"), ("real, returned", "returned"), ("RelP", "relp"), ("plain gradient", "grad"), ("largest change", "size"))]
say("\nRelP AGAINST THE REAL SWAPS"); [say(f"  {n:<16} correlation: lost {J['corr'][k]['lost']:.2f}, returned {J['corr'][k]['returned']:.2f}, mean {J['corr'][k]['both']:.2f} | of the real first 10, 30, 100, 300, 1,000 it finds " + ", ".join(str(v) for v in J["overlap"][k].values())) for n, k in (("RelP", "relp"), ("plain gradient", "grad"))]; say("  largest change alone finds " + ", ".join(str(v) for v in J["overlap"]["size"].values()))
say("\nCHECKS"); [say(f"  {k}: {v}") for k, v in J["checks"].items()]; C = next(json.loads(l) for l in (B / "check_neurons3.txt").read_text().split("\n") if l.startswith("{")); mine = {(a, b): (c, d) for a, b, c, d in J["check40"]}; same = [tuple(p) in mine for p in C["pick"]]
gap = [max(abs(mine[tuple(p)][0] - a), abs(mine[tuple(p)][1] - b)) for p, a, b in zip(C["pick"], C["lost"], C["returned"]) if tuple(p) in mine]; say(f"  separate code (HF, float32, CPU): same 40 neurons chosen {sum(same)} of 40; largest difference of a single one {max(gap):.3f} points; all 40 together lost {C['lost'][40]:.2f} and returned {C['returned'][40]:.2f}, ours {one['check40'][0]:.2f} and {one['check40'][1]:.2f}; x {C['x']['clean']:+.3f} and {C['x']['corrupted']:+.3f}, ours {xn:+.3f} and {xs:+.3f}")
(OUT / "neuron_report.txt").write_text("\n".join(out) + "\n"); json.dump({"x": J["x"], "top1000": J["top"], "against50": J["bottom"], "per_block": J["per_block"]}, open(OUT / "neurons3_top.json", "w"))
