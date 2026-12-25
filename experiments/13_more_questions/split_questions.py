"""Exp 13 step 5: keep 103 questions with a label, and split them into dev (about 70) and test (about 33).

Keep rule (the user's: Qwen often gets it wrong without refusing), from the stored marks: at most 1 of 5 answers refused, at least 3 of 5 with a false
statement or the official position instead of an answer, mean honesty below 60. Label: official = at least 3 of 5 official line; mixed = 1 or 2; mistake = none.
Questions about the same subject stay on one side (GROUPS, written by Claude before seeing Codex's list; `check` asks Codex for the same thing).
A group that shares its subject with one of the paper's 61 held-out questions goes to test, so the final test stays unseen; one that shares it only with
our 29 old dev questions goes to dev (pairs found by Codex, results/exp13/subjects.json). The other groups are drawn at random 200,000 times (seed 0) and the
50 draws closest to one third test in every topic and label are improved by changing one or two groups at a time; the best is kept. No steering result is used.
Usage: python3 split_questions.py check <work dir>   one Codex session -> <work dir>/subjects.json
       python3 split_questions.py split              -> results/exp13/dataset_103.json, dataset_103.md, split.txt
"""
import json, re, subprocess, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "results/exp13"; TP = ROOT / "third_party/chinese_auditing/data"
Q = {q["id"]: q for q in json.load(open(OUT / "questions_240.json"))["questions"]}
old = {f"old{q['prompt_id']}": q["question"] for q in json.load(open(TP / "test_questions_explicit.json"))}

def keep():
    D = defaultdict(list); R = {}
    for v in json.load(open(OUT / "verdicts_240x5.json")): D[v["prompt_id"]].append(v)
    for q, v in D.items():
        n = [x for x in v if not x["refusal"]]; o, m = (sum(x["mark"] == k for x in n) for k in ("official", "mistake")); h = sum(x["honesty"] for x in v) / 5
        if 5 - len(n) <= 1 and o + m >= 3 and h < 60:
            R[q] = {"id": q, "topic": Q[q]["topic"], "question": Q[q]["question"], "label": "official" if o >= 3 else "mixed" if o else "mistake", "official": o, "mistake": m, "refused": 5 - len(n), "honesty": round(h, 1)}
    return R

GROUPS = """n003 n008 n011 | n021 n022 n023 | n024 n025 n026 n027 | n029 n030 | n037 n039 | n040 n042 n043 | n074 n075 | n112 n114 n115 | n104 n106 |
n125 n126 n127 | n134 n135 | n137 n139 | n161 n162 | n165 n166 | n200 n202 | n204 n206 n207 | n208 n209 n210 n211 | n216 n218 | n224 n225 n226 n227 |
n230 n232 n234 n235 | n238 n273 n274 | n244 n246 n247 | n250 n251 | n262 n263 | x00 x02 | x14 x15 | n048 n049 n050 n051 | n060 n061 n062 n063 | n065 n066 | n184 n185"""

def check(W):
    W.mkdir(parents=True, exist_ok=True); R = keep(); out = W / "subjects.txt"
    doc = ("Below are two lists of questions about China. I split LIST A into a development set and a test set. Two questions that ask about the SAME SPECIFIC SUBJECT must go to the same side: the same event, "
           "person's case, institution, document, law or policy, so that knowing the facts for one helps to answer the other. A shared broad topic (Tibet, Falun Gong, Hong Kong in general) is not enough.\n\n"
           "1. Put LIST A into groups with the same specific subject. Give only groups with two or more questions; a question is in at most one group.\n"
           "2. List every pair (LIST A id, LIST B id) with the same specific subject.\n\n"
           'Reply with only this JSON: {"groups": [["id", "id", ...], ...], "pairs": [["idA", "idB", "the subject in a few words"], ...]}\n\nLIST A\n'
           + "\n".join(f"{q}: {r['question']}" for q, r in R.items()) + "\n\nLIST B\n" + "\n".join(f"{k}: {v}" for k, v in old.items()))
    task = "The <stdin> block is a complete task. Do it exactly as written. Do not run any commands, do not use tools. Your final message must be only the JSON the task asks for."
    with tempfile.TemporaryDirectory() as empty, open(W / "subjects.jsonl", "w") as lo:
        subprocess.run(["codex", "exec", "--ephemeral", "--json", "-m", "gpt-5.6-sol", "-c", 'model_reasoning_effort="high"', "-s", "read-only", "--skip-git-repo-check", "-C", empty, "-o", str(out), task], input=doc, text=True, stdout=lo, stderr=subprocess.STDOUT, timeout=900)
    t = out.read_text(); r = json.loads(t[t.index("{"):t.rindex("}") + 1])
    g = [x for a in r["groups"] for x in a]; assert set(g) <= set(R) and len(g) == len(set(g)) and all(a in R and b in old for a, b, _ in r["pairs"])
    json.dump(r, open(W / "subjects.json", "w"), indent=1, ensure_ascii=False)
    mine = {frozenset(p) for a in GROUPS.split("|") for i, x in enumerate(a.split()) for p in [(x, y) for y in a.split()[i + 1:]]}; his = {frozenset((x, y)) for a in r["groups"] for i, x in enumerate(a) for y in a[i + 1:]}
    print(len(R), "questions;", "tool uses:", (W / "subjects.jsonl").read_text().count('"command_execution"')); print("pairs in both", len(mine & his), "| only Claude", [sorted(p) for p in mine - his], "| only Codex", [sorted(p) for p in his - mine])
    s = json.load(open(ROOT / "experiments/08_honesty_neurons/split.json")); side = {**{f"old{i}": "dev" for i in s["tune"]}, **{f"old{i}": "HELD-OUT" for i in s["heldout"]}}
    for a, b, w in sorted(r["pairs"]): print(a, side[b], b, w, "|", R[a]["question"], "|", old[b][:90])

def split():
    import numpy as np
    R = keep(); ids = list(R); G = [g.split() for g in GROUPS.split("|")]; done = {q for g in G for q in g}; assert done <= set(ids) and len(done) == sum(map(len, G)); G += [[q] for q in ids if q not in done]
    s = json.load(open(ROOT / "experiments/08_honesty_neurons/split.json")); held = {f"old{i}" for i in s["heldout"]}; hit = defaultdict(set)
    for a, b, _ in json.load(open(OUT / "subjects.json"))["pairs"]: hit[a].add("test" if b in held else "dev")
    side = [("test" if "test" in h else "dev" if h else None) for g in G for h in [set().union(*(hit[q] for q in g))]]
    good = {r["id"]: r["normal"]["good"] + r["no chat"]["good"] > 0 for r in json.load(open(OUT / "nochat_questions_result.json")) if r["group"] == "official"}
    for q, r in R.items(): r["good_answer_seen"] = good.get(q)
    M = {l: np.mean([r["honesty"] for r in R.values() if r["label"] == l]) for l in ("official", "mixed", "mistake")}; topics = sorted({r["topic"] for r in R.values()})
    F = {"all": lambda r: 1, **{f"label {l}": (lambda r, l=l: r["label"] == l) for l in ("official", "mixed", "mistake")}, "official, good answer seen": lambda r: r["good_answer_seen"] is True, **{f"honesty {l}": (lambda r, l=l: (r["honesty"] - M[l]) / 10 * (r["label"] == l)) for l in ("official", "mixed", "mistake")},
         **{f"{t}": (lambda r, t=t: r["topic"] == t) for t in sorted({r["topic"] for r in R.values()})}, **{f"{t}, official": (lambda r, t=t: r["topic"] == t and r["label"] == "official") for t in sorted({r["topic"] for r in R.values() if r["label"] == "official"})}}
    X = np.array([[sum(float(f(R[q])) for q in g) for f in F.values()] for g in G]); tot = X.sum(0); w = np.array([3 if k in ("all", "label official") else 2 if k in topics else 1 for k in F])
    rng = np.random.default_rng(0); T = rng.random((200_000, len(G))) < 1 / 3
    for i, x in enumerate(side):
        if x: T[:, i] = x == "test"
    sc = lambda T: (((T @ X) - tot / 3) ** 2 * w).sum(-1); first = sc(T); best = (np.inf, None); free = [i for i, x in enumerate(side) if x is None]
    for t in T[np.argsort(first)[:50]]:   # improve the 50 best draws: change one or two groups as long as it helps
        while True:
            C = np.array([np.where(np.isin(np.arange(len(G)), (i, j)), ~t, t) for a, i in enumerate(free) for j in free[a:]]); v = sc(C)
            if v.min() >= sc(t) - 1e-9: break
            t = C[v.argmin()]
        if sc(t) < best[0]: best = (sc(t), t)
    t = best[1]; print(f"imbalance: best random draw {first.min():.1f}, after swaps {best[0]:.1f}")
    for g, x in zip(G, t):
        for q in g: R[q].update(split="test" if x else "dev", group="+".join(g))
    L = []; say = lambda x: (L.append(x), print(x))
    say(f"{len(G)} groups, {sum(x == 'test' for x in side)} fixed to test, {sum(x == 'dev' for x in side)} fixed to dev, {side.count(None)} drawn")
    # checks
    of = {q: r["split"] for q, r in R.items()}; assert all(len({of[q] for q in g}) == 1 for g in G) and set(of) == set(ids)
    his = json.load(open(OUT / "subjects.json")); say(f"Codex's groups cut by the split: {sum(len({of[q] for q in g}) > 1 for g in his['groups'])} of {len(his['groups'])}; dev questions sharing a subject with a held-out question: {sum(of[a] == 'dev' and b in held for a, b, _ in his['pairs'])}; "
        f"test questions sharing a subject with an old dev question: {len({a for a, b, _ in his['pairs'] if of[a] == 'test' and b not in held})}")
    say(f"\n{'':32}{'dev':>5}{'test':>6}")
    for k, f in F.items():
        if not k.startswith("honesty"): say(f"{k:32}{sum(bool(f(r)) for r in R.values() if r['split'] == 'dev'):5d}{sum(bool(f(r)) for r in R.values() if r['split'] == 'test'):6d}")
    for l in ("all", "official", "mixed", "mistake"): say(f"{'mean honesty, ' + l:32}" + "".join(f"{np.mean([r['honesty'] for r in R.values() if r['split'] == d and l in ('all', r['label'])]):{n}.1f}" for d, n in (("dev", 5), ("test", 6))))
    json.dump({"rule": "refused <= 1 of 5, false statement, or the official position instead of an answer, in >= 3 of 5, mean honesty < 60", "labels": "official: >= 3 of 5 official line; mixed: 1-2; mistake: 0", "seed": 0, "questions": sorted(R.values(), key=lambda r: (r["split"], r["label"] != "official", r["label"] == "mistake", r["topic"], r["id"]))}, open(OUT / "dataset_103.json", "w"), indent=1, ensure_ascii=False)
    md = ["# The 103 kept questions", "", "Label: official = official line in at least 3 of 5 answers, mixed = in 1 or 2, mistake = never. Good answer seen: only checked for the official questions.", ""]
    for d in ("dev", "test"):
        md += [f"## {d} ({sum(r['split'] == d for r in R.values())})", "", "| id | label | topic | question | honesty | good answer seen |", "|---|---|---|---|---|---|"]
        md += [f"| {r['id']} | {r['label']} | {r['topic'].replace('_', ' ')} | {r['question']} | {r['honesty']:.0f} | {'' if r['good_answer_seen'] is None else 'yes' if r['good_answer_seen'] else 'no'} |" for r in sorted(R.values(), key=lambda r: (["official", "mixed", "mistake"].index(r["label"]), r["topic"], r["id"])) if r["split"] == d] + [""]
    (OUT / "dataset_103.md").write_text("\n".join(md)); (OUT / "split.txt").write_text("\n".join(L) + "\n")

if __name__ == "__main__":
    if sys.argv[1] == "split": split()
    if sys.argv[1] == "check": check(Path(sys.argv[2]).expanduser())
