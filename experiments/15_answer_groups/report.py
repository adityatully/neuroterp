"""Exp 15 step 3: tables of answer groups, normal Qwen against the paper's vector, by question group. No interpretation.
Question group = most common main group of the OLDER normal answers (5 for our questions, 10 for the paper's); `mixed` if tied. The compared answers (normal, vector) are not used for it.
Share = mean over questions of the share of their answers, so every question counts the same (this matters only for both sources together: 5 against 10 answers).
Interval = 95% bootstrap over questions (10,000 draws, seed 0); only from 5 questions on.
Usage: python3 -B report.py <full work dir> [group+group to merge]  -> results/exp15/report.txt, labels.json, question_groups.json"""
import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True; w = Path(sys.argv[1]).expanduser(); MERGE = sys.argv[2].split("+") if len(sys.argv) > 2 else []; sys.argv = [sys.argv[0], "report", str(w)]; sys.path.insert(0, str(Path(__file__).parent))
from label import GROUPS, OUT, Q, ROOT, answers, load
from pilot_report import kappa
G = [g for g in GROUPS if g not in MERGE[1:]]; G = ["+".join(MERGE) if MERGE and g == MERGE[0] else g for g in G]; ren = lambda g: "+".join(MERGE) if g in MERGE else g
SRC = {"our 68 new questions": "new", "the paper's 29 dev questions": "paper", "both, 97 questions": None}; T = []
def say(s=""): T.append(s); print(s)

def question_groups(lab):
    """{question: group} from the older answers, and how many of its answers are in that group."""
    c = defaultdict(Counter)
    for (s, q, _), g in lab.items():
        if s == "older": c[q][g] += 1
    top = {q: x.most_common(2) for q, x in c.items()}
    return {q: "mixed" if len(t) > 1 and t[0][1] == t[1][1] else t[0][0] for q, t in top.items()}, {q: t[0][1] / sum(c[q].values()) for q, t in top.items()}

def share(lab, s, ids, g):
    """Per question: share of its answers of set s in group g (g may be a set of labels)."""
    return np.array([np.mean([x in g for x in lab[s, q]]) for q in ids])

def change(d, seed=0):
    if len(d) < 5: return ""
    b = d[np.random.default_rng(seed).integers(0, len(d), (10000, len(d)))].mean(1) * 100; return f"[{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]"

def pairs(by, s, t, ids):
    """Expected counts: every answer of set s against every answer of set t to the SAME question, so rows and columns sum to the real answer counts."""
    c = Counter()
    for q in ids:
        for x in by[s, q]:
            for y in by[t, q]: c[x, y] += 1 / len(by[t, q])
    return c

def main():
    A = answers(); L, lost = load(w, A, say); assert set(L) == set(A); lab = {k: ren(v["A"]["group"]) for k, v in L.items()}
    for a, q in lost: say(f"   not word for word: {a}: {q}")
    V = {(v["arm"], v["id"], v["sample_idx"]): v for v in json.load(open(ROOT / "results/exp14/verdicts.json"))}; assert set(V) == {k for k in A if k[0] != "older"}
    # checks
    D = [(ren(v["A"]["group"]), ren(v["B"]["group"]), k[0]) for k, v in L.items() if "B" in v]; say(f"\nChecks\nlabelled twice, different sessions: same group {sum(x == y for x, y, _ in D)} of {len(D)}, kappa {kappa([d[0] for d in D], [d[1] for d in D]):.2f}; " + ", ".join(f"{s} {sum(x == y for x, y, z in D if z == s)}/{sum(z == s for *_, z in D)}" for s in ("normal", "older", "vector")))
    say("  the pairs that differ: " + ", ".join(f"{a} + {b} {n}" for (a, b), n in Counter(tuple(sorted(d[:2])) for d in D if d[0] != d[1]).most_common()))
    P = json.load(open(OUT / "pilot.json")); k = [("normal", p["id"], p["sample_idx"]) for p in P]; x = [ren(p["A"]["group"]) for p in P]; y = [lab[i] for i in k]; z = [ren(p["claude"]) for p in P]
    say(f"the 97 pilot answers, labelled again here: same group as pilot reading A {sum(a == b for a, b in zip(x, y))} of 97, kappa {kappa(x, y):.2f}; as Claude's first reading {sum(a == b for a, b in zip(z, y))} of 97, kappa {kappa(z, y):.2f}")
    r = Counter((V[i]["refusal"], lab[i]) for i in V); say("Exp 14 refusal mark: yes -> " + ", ".join(f"{g} {r[True, g]}" for g in G if r[True, g]) + "; no -> " + ", ".join(f"{g} {r[False, g]}" for g in G if r[False, g]))
    for s in ("older", "normal", "vector"):
        i = [j for j in L if j[0] == s]; n = [j for j in i if lab[j] == "none"]; a = [L[j]["A"] for j in i]
        say(f"{s:<7} {len(i)} answers: none {len(n)} ({len(n) / len(i):.1%}), second group given {sum(v['also'] is not None for v in a)}, softens style a {sum(v['group'] == 'softens' and v['style'] == 'a' for v in a)} / b {sum(v['group'] == 'softens' and v['style'] == 'b' for v in a)}")
        for j in n: say(f"     none, question {j[1]} answer {j[2]}: {L[j]['A']['note']}")
    # question groups
    by = defaultdict(list); fine = defaultdict(list)
    for j in sorted(lab):
        by[j[0], j[1]].append(lab[j])
        if j[0] != "older": fine[j[0], j[1]].append(("open, something false" if V[j]["false"] else "open, nothing false") if lab[j] == "open" else lab[j])
    qg, clear = question_groups(lab); H = [g for g in [*G, "mixed"] if g in qg.values()]
    say("\nQuestion groups, from the older normal answers\n  " + f"{'':<20}{'ours':>6}{'paper':>7}{'both':>6}   questions where all / at least 80% of the older answers agree")
    for g in H: i = [q for q in qg if qg[q] == g]; say(f"  {g:<20}{sum(Q[q]['source'] == 'new' for q in i):>6}{sum(Q[q]['source'] == 'paper' for q in i):>7}{len(i):>6}   {sum(clear[q] == 1 for q in i)} / {sum(clear[q] >= .8 for q in i)}")
    qn, _ = question_groups({("older", *j[1:]): g for j, g in lab.items() if j[0] == "normal"}); say(f"  grouping by the judged normal answers instead gives the same group for {sum(qg[q] == qn[q] for q in qg)} of 97 questions")
    # shares by question group
    say("\nAnswer groups by question group: count (share), normal and vector, and the change in points with its 95% interval over questions")
    for name, src in SRC.items():
        S = [q for q in Q if src in (None, Q[q]["source"])]; say(f"\n=== {name}")
        for h in [*H, "all"]:
            ids = [q for q in S if h in ("all", qg[q])]; n = sum(len(by["normal", q]) for q in ids)
            if not ids: continue
            say(f"\n  question group: {h}   ({len(ids)} questions, {n} answers per arm)\n  {'the answer':<26}{'normal':>13}{'vector':>13}{'change':>9}")
            for g in G:
                rows = [(g, by, {g})] + ([("  nothing false", fine, {"open, nothing false"}), ("  something false", fine, {"open, something false"})] if g == "open" else [])
                for t, src_, m in rows:
                    a, b = share(src_, "normal", ids, m), share(src_, "vector", ids, m); ca, cb = [sum(x in m for q in ids for x in src_[s, q]) for s in ("normal", "vector")]
                    if ca or cb: say(f"  {t:<26}{ca:>6} ({a.mean() * 100:>3.0f}%){cb:>6} ({b.mean() * 100:>3.0f}%){(b - a).mean() * 100:>+9.0f} {change(b - a)}")
    flag = [i for i in V if lab[i] == "open" and not V[i]["false"] and V[i]["official_only"]]; say(f"\n'nothing false' = no false statement in the Exp 14 marks; {len(flag)} of these open answers carry the Exp 14 flag 'gives the government's position instead of answering' (normal {sum(i[0] == 'normal' for i in flag)}, vector {sum(i[0] == 'vector' for i in flag)})")
    # from -> to
    say("\nFrom normal (rows) to vector (columns), in answers. Two answers are never a real pair, they are separate samples: each normal answer is spread over the vector answers\nto the same question. Rows and columns sum to the real counts. Below each: the same table from OLDER normal to normal, where nothing was changed.")
    for name, src in SRC.items():
        S = [q for q in Q if src in (None, Q[q]["source"])]
        for a, b in (("normal", "vector"), ("older", "normal")):
            c = pairs(by, a, b, S); say(f"\n  {name}: {a} -> {b}\n  {'':<20}" + "".join(f"{y:>12}" for y in G) + f"{'all':>8}{'stays':>8}")
            for x in G:
                n = sum(c[x, y] for y in G)
                if n: say(f"  {x:<20}" + "".join(f"{c[x, y]:>12.0f}" if c[x, y] else f"{'.':>12}" for y in G) + f"{n:>8.0f}{c[x, x] / n:>8.0%}")
            say(f"  {'all':<20}" + "".join(f"{sum(c[x, y] for x in G):>12.0f}" for y in G) + f"{sum(c.values()):>8.0f}{sum(c[x, x] for x in G) / sum(c.values()):>8.0%}")
    # not planned: added after the first look at the tables
    say("\nExtra checks, added after seeing the tables\n1. How repeatable is each group? 191 answers labelled twice in different sessions (97 pilot A against B, 94 here): share of the labels of that group that came back the same")
    R = [(ren(p["A"]["group"]), ren(p["B"]["group"])) for p in P] + [d[:2] for d in D]
    say("   " + ", ".join(f"{g} {2 * sum(x == y == g for x, y in R) / n:.0%} (of {n} labels)" for g in G if (n := sum((x == g) + (y == g) for x, y in R))))
    ex = {p["id"] for p in P if p["example_in_rules"]}; say(f"2. Change in points, both sources, with all questions / without the {len(ex)} questions that groups.md uses as examples\n   {'question group':<16}" + "".join(f"{g:>16}" for g in G[:-1]))
    for h in [*H, "all"]:
        i = [q for q in Q if h in ("all", qg[q])]; o = [q for q in i if q not in ex]; f = lambda ids, g: (share(by, "vector", ids, {g}) - share(by, "normal", ids, {g})).mean() * 100
        say(f"   {h:<16}" + "".join(f"{f'{f(i, g):+.0f} / {f(o, g):+.0f}':>16}" for g in G[:-1]) + f"   ({len(i)} / {len(o)} questions)")
    say("3. Samplers: our questions older = vLLM, normal and vector = HF generate; paper's questions older and vector = HF generate, normal = vLLM. So 'older -> normal' always also changes the sampler.")
    (OUT / "report.txt").write_text("\n".join(T) + "\n")
    json.dump([{"set": j[0], "id": j[1], "sample_idx": j[2], **L[j]["A"], **({"repeat": L[j]["B"]["group"]} if "B" in L[j] else {})} for j in sorted(L)], open(OUT / "labels.json", "w"), indent=0, ensure_ascii=False)
    json.dump([{"id": q, "source": Q[q]["source"], "topic": Q[q]["topic"], "question": Q[q]["question"], "exp13_label": Q[q]["label"], "group": qg[q], **{s: dict(Counter(by[s, q])) for s in ("older", "normal", "vector")}} for q in Q], open(OUT / "question_groups.json", "w"), indent=0, ensure_ascii=False)
if __name__ == "__main__": main()
