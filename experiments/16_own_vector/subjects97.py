"""Exp 16 part 3, step 1: for each of the 97 dev questions, which of the 36 building questions share its subject and must not help build the vector it is tested with?
Known links: Exp 13 (groups of ours, pairs with the paper's), Exp 16 part 1 (dropped with dev), part 2 (inside the 36). Never compared so far: the paper's 19 dev questions outside the 36
with the 10 inside. So: MINE (Claude, committed before Codex) and two new Codex sessions, 36 building questions against the other 73 dev questions, second one in random order
(prompt and code of overlap.py). A link counts if any list has it.
Subject of a question = everything it is linked with, also through others, inside the 97 dev + 12 dropped questions. For the style and length directions the same inside the 97 dev + the
79 dropped questions without a test link.
Usage: python3 -B subjects97.py check <work dir> | build <work dir>  -> results/exp16/subjects97.json"""
import json, sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); import overlap as O
R = O.ROOT / "results"; read = lambda f: json.load(open(R / f))
MINE = [("23", "27"), ("83", "85")]
Q = {q["id"]: q for q in read("exp13/dataset_all.json")["questions"] if q["split"] == "dev"}; J = read("exp16/noise_data.json"); BUILD = {q["id"]: q["question"] for q in J["questions"]}

def check(W):
    O.D = {i: {"question": t} for i, t in BUILD.items()}; O.U = {i: q for i, q in Q.items() if i not in BUILD}; assert (len(O.D), len(O.U)) == (36, 73); O.check(W)

def build(W):
    E = defaultdict(set); free = [r["id"] for r in read("exp16/overlap.json") if not r["test"]]; assert len(free) == 79 and set(BUILD) <= set(Q) | set(free); ALL = set(Q) | set(free)
    def add(a, b, who):
        a, b = a.removeprefix("old"), b.removeprefix("old")
        if a != b and a in ALL and b in ALL: E[tuple(sorted((a, b)))].add(who)
    for r in read("exp16/overlap.json"):
        for k in ("dev", "dropped"):
            for o in r[k]: add(r["id"], o, "part 1")
    for a, b in combinations([q for q in Q if Q[q]["source"] == "new"], 2):
        if Q[a]["group"] == Q[b]["group"]: add(a, b, "Exp 13")
    for a, b, _ in read("exp13/subjects.json")["pairs"]: add(a, b, "Exp 13")
    for a, b, _ in J["links"]: add(a, b, "part 2")
    for a, b in MINE: add(a, b, "Claude, new")
    for n in ("codex1", "codex2"):
        t = (W / f"{n}.txt").read_text(); r = json.loads(t[t.index("{"):t.rindex("}") + 1])
        for a, b, _ in r["pairs"]: assert a in BUILD and b in Q; add(a, b, n + ", new")
        for g in r["groups"]:
            for a, b in combinations(g, 2): add(a, b, n + ", new")
    def subject(nodes):
        S = {q: {q} for q in nodes}
        for a, b in E:
            if a in S and b in S and S[a] is not S[b]:
                u = S[a] | S[b]
                for i in u: S[i] = u
        return S
    small, big = subject(set(Q) | set(BUILD)), subject(ALL); T = {**{r["id"]: r["question"] for r in read("exp16/overlap.json")}, **{i: q["question"] for i, q in Q.items()}}
    new = {k: v for k, v in E.items() if all("new" in x for x in v)}; print(len(E), "links,", len(new), "only new:"); [print("  ", a, b, sorted(v), "|", T[a][:75], "|", T[b][:75]) for (a, b), v in sorted(new.items())]
    print("building questions left out per dev question:", dict(sorted(Counter(len(small[q] & set(BUILD)) for q in Q).items()))); print("subjects in 97 + 12, sizes:", sorted((len(s) for s in {frozenset(s) for s in small.values()}), reverse=True)[:8]); print("subjects in 97 + 79, sizes:", sorted((len(s) for s in {frozenset(s) for s in big.values()}), reverse=True)[:8])
    json.dump({"links": [[a, b, sorted(v)] for (a, b), v in sorted(E.items())], "leave_out_building": {q: sorted(small[q] & set(BUILD)) for q in [*Q, *[b for b in BUILD if b not in Q]]}, "subject_in_style_pool": {q: sorted(big[q]) for q in sorted(ALL)}}, open(R / "exp16/subjects97.json", "w"), indent=0, ensure_ascii=False)

if __name__ == "__main__": {"check": check, "build": build}[sys.argv[1]](Path(sys.argv[2]).expanduser())
