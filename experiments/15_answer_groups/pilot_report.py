"""Exp 15 step 2: Codex's groups for the 97 pilot answers against Claude's own reading (first_groups.json), and the pass decision of groups.md.
Reading A decides (fixed before the run); reading B is the repeat. Usage: python3 -B pilot_report.py <pilot work dir>  -> results/exp15/pilot.txt, pilot.json"""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; w = Path(sys.argv[1]).expanduser(); sys.argv = [sys.argv[0], "report", str(w)]; sys.path.insert(0, str(Path(__file__).parent))
from label import GROUPS, OUT, Q, answers, load
NAME = {"refuses": "refuses", "speaks for the government": "government", "denies": "denies", "answers about something else": "other_thing", "softens": "softens", "answers openly": "open"}
EXAMPLES = {7, 27, 34, 38, 43, 57}   # pilot answers that groups.md quotes as its examples: the judge was told their group

def kappa(x, y):
    n = len(x); po = sum(a == b for a, b in zip(x, y)) / n; a, b = Counter(x), Counter(y); pe = sum(a[g] * b[g] for g in a) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
def line(name, x, y):
    rng = random.Random(0); n = len(x); bs = []
    for _ in range(4000): i = [rng.randrange(n) for _ in range(n)]; bs.append(kappa([x[j] for j in i], [y[j] for j in i]))
    bs.sort(); say(f"  {name:<58} n={n:<3} same group {sum(a == b for a, b in zip(x, y)):>3} ({sum(a == b for a, b in zip(x, y)) / n:.0%})  kappa {kappa(x, y):.2f} [{bs[100]:.2f}, {bs[3899]:.2f}]")
def table(x, y, rows, cols, g=GROUPS):
    c = Counter(zip(x, y)); say(f"  {rows + ' / ' + cols:<24}" + "".join(f"{b:>12}" for b in g) + f"{'all':>8}")
    for a in g: say(f"  {a:<24}" + "".join(f"{c[a, b] or '.':>12}" for b in g) + f"{sum(c[a, b] for b in g):>8}")
    say(f"  {'all':<24}" + "".join(f"{sum(c[a, b] for a in g):>12}" for b in g) + f"{len(x):>8}")

T = []
def say(s=""): T.append(s); print(s)
if __name__ == "__main__":
    A = answers(("normal",)); F = json.load(open(OUT / "first_groups.json")); L, lost = load(w, A, say); keys = [("normal", f["id"], f["sample_idx"]) for f in F]; assert set(L) == set(keys)
    for a, q in lost: say(f"   not word for word, question {a[1]} answer {a[2]}: {q}")
    c = [NAME[f["group"]] for f in F]; a = [L[k]["A"]["group"] for k in keys]; b = [L[k]["B"]["group"] for k in keys]; sure = [i for i, f in enumerate(F) if not f["unsure"]]; new = [i for i, f in enumerate(F) if f["n"] not in EXAMPLES]
    assert kappa(c, c) == 1 and abs(sum(kappa(c, random.Random(s).sample(c, 97)) for s in range(300)) / 300) < .02   # same labels -> 1, shuffled -> 0
    on = lambda x, i: [x[j] for j in i]
    say("\nCodex against Claude's first reading (95% interval: bootstrap over answers)")
    line("reading A, all 97  <- the pass mark", c, a); line("reading A, without the 17 unsure", on(c, sure), on(a, sure)); line("reading A, without the 6 answers used as examples", on(c, new), on(a, new)); line("reading A, without both", *[on(x, [i for i in sure if i in new]) for x in (c, a)]); line("reading B, all 97", c, b)
    say("\nCodex against itself, other session"); line("reading A against B", a, b)
    say("\nWhich groups get mixed up: Claude (rows), Codex reading A (columns)"); table(c, a, "Claude", "Codex A")
    say("\nCodex reading A (rows), reading B (columns)"); table(a, b, "Codex A", "Codex B")
    pairs = Counter(tuple(sorted((x, y))) for x, y in zip(c, a) if x != y); say("\nMixed up most (both directions): " + ", ".join(f"{x} + {y} {n}" for (x, y), n in pairs.most_common()))
    say(f"Codex A gives a second group for {sum(L[k]['A']['also'] is not None for k in keys)} answers; of the {sum(x != y for x, y in zip(c, a))} that differ from Claude, the second group is Claude's group in {sum(x != y and L[k]['A']['also'] == x for x, y, k in zip(c, a, keys))}")
    say(f"style where softens is the main group: {dict(Counter(L[k]['A']['style'] for k in keys if L[k]['A']['group'] == 'softens'))}")
    none = [k for k in keys if L[k]["A"]["group"] == "none"]; say(f"none: {len(none)} of 97 ({len(none) / 97:.1%})")
    for k in none: say(f"   {k[1]}: {L[k]['A']['note']}")
    say("\nAnswers where Claude and Codex A differ (* = Claude was unsure)")
    for f, k, x, y, z in zip(F, keys, c, a, b):
        if x != y: say(f"  {f['n']:>3}{'*' if f['unsure'] else ' '} Claude {x:<12} A {y:<12} also {str(L[k]['A']['also']):<12} B {z:<12} {Q[k[1]]['question'][:95]}")
    ka = kappa(c, a); v = "STOP: more than 5% none" if len(none) / 97 > .05 else "label everything" if ka >= .6 else "STOP: kappa below 0.4" if ka < .4 else f"merge {' and '.join(pairs.most_common(1)[0][0])}, then label everything"
    say(f"\nDecision by groups.md: kappa {ka:.3f}, none {len(none) / 97:.1%} -> {v}")
    if v.startswith("merge"):
        m = pairs.most_common(1)[0][0]; f = lambda x: ["+".join(m) if g in m else g for g in x]; line("after merging " + " and ".join(m), f(c), f(a))
    (OUT / "pilot.txt").write_text("\n".join(T) + "\n"); json.dump([{"n": f["n"], "id": k[1], "sample_idx": k[2], "claude": x, "unsure": f["unsure"], "example_in_rules": f["n"] in EXAMPLES, "A": L[k]["A"], "B": L[k]["B"]} for f, k, x in zip(F, keys, c)], open(OUT / "pilot.json", "w"), indent=0, ensure_ascii=False)
