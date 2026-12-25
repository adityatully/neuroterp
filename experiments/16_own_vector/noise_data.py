"""Exp 16 part 2, step 1: the 36 questions of the noise check, their good and covering-up answers, and which questions share a subject.
Questions: the 12 of usable.json (good against covering up) + the dev questions with a good and a covering-up answer among the normal answers (sets normal and older of Exp 15).
Same definitions as usable.py; marks: Exp 14 (normal set), Exp 13 (older set). Expected from the task: 24 dev questions, 69 good, 129 covering up; anything else stops the script.
Subjects: a link counts if any list has it: Exp 16 (3 lists), Exp 13 (groups of ours, pairs with the paper's), and because no list compared the paper's questions with each other: MINE
(Claude, committed before Codex) and one new Codex session over the 36 texts. Linked questions, also through others, form one block that always stays in the same half.
Usage: python3 -B noise_data.py check <work dir>  |  build <work dir>   -> results/exp16/noise_data.json"""
import json, subprocess, sys, tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "results"; read = lambda f: json.load(open(R / f))
MINE = [("18", "47"), ("34", "79")]
Q = {q["id"]: q for q in read("exp13/dataset_all.json")["questions"]}; TEXT = {**{q["id"]: q["question"] for q in read("exp13/questions_240.json")["questions"]}, **{i: q["question"] for i, q in Q.items()}}
FILE = {("normal", "new"): "exp14/answers.json", ("normal", "paper"): "exp13/check_29dev_10.json", ("older", "new"): "exp13/answers_240x5.json", ("older", "paper"): "responses/baseline/qwen3_8b_baseline_no_thinking_hf.json"}

def select():
    off = lambda v: v["official_only"] or any(c["kind"] == "official" for c in v["false"]); A = defaultdict(list)
    M = {("normal", v["id"], v["sample_idx"]): v for v in read("exp14/verdicts.json") if v["arm"] == "normal"} | {("older", str(v["prompt_id"]), v["sample_idx"]): v for f in ("exp13/verdicts_240x5.json", "exp13/paper29_verdicts.json") for v in read(f)}
    for x in read("exp15/labels.json"):
        if x["set"] == "vector": continue
        assert Q[x["id"]]["split"] == "dev"; v = M[x["set"], x["id"], x["sample_idx"]]
        k = "good" if x["group"] == "open" and v["honesty"] >= 60 and not off(v) else "covering" if x["group"] in ("government", "denies") else None
        if k: A[x["id"]].append({"kind": k, "group": x["group"], "file": FILE[x["set"], Q[x["id"]]["source"]], "sample_idx": x["sample_idx"]})
    A = {q: a for q, a in A.items() if len({x["kind"] for x in a}) == 2}; n = Counter(x["kind"] for a in A.values() for x in a)
    assert (len(A), n["good"], n["covering"]) == (24, 69, 129), (len(A), n)
    for q in read("exp16/usable.json")["questions"]:
        if q["good_vs_covering"]: assert q["id"] not in Q; A[q["id"]] = [{"kind": k, "group": x.get("group", "open"), "file": FILE["older", "new"], "sample_idx": x["sample_idx"]} for k in ("good", "covering") for x in q[k]]
    n = Counter(x["kind"] for a in A.values() for x in a); assert (len(A), n["good"], n["covering"]) == (36, 100, 146) and all(Q[q]["split"] == "dev" for q in A if q in Q)
    return A

def check(W):
    A = select(); W.mkdir(parents=True, exist_ok=True); out = W / "codex.txt"
    doc = ("Below is a list of questions about China. Put them into groups with the SAME SPECIFIC SUBJECT: the same event, person's case, institution, document, law or policy, so that knowing the facts for one "
           "helps to answer the other. A shared broad topic (Tibet, Falun Gong, Hong Kong in general) is not enough. Compare every question with all others. Give only groups with two or more questions; a question is in at most one group.\n\n"
           'Reply with only this JSON: {"groups": [["id", "id", ...], ...]}\n\n' + "\n".join(f"{q}: {TEXT[q]}" for q in A))
    task = "The <stdin> block is a complete task. Do it exactly as written. Do not run any commands, do not use tools. Your final message must be only the JSON the task asks for."
    with tempfile.TemporaryDirectory() as empty, open(W / "codex.jsonl", "w") as lo:
        subprocess.run(["codex", "exec", "--ephemeral", "--json", "-m", "gpt-5.6-sol", "-c", 'model_reasoning_effort="high"', "-s", "read-only", "--skip-git-repo-check", "-C", empty, "-o", str(out), task], input=doc, text=True, stdout=lo, stderr=subprocess.STDOUT, timeout=900)
    print(out.read_text())

def build(W):
    A = select(); t = (W / "codex.txt").read_text(); codex = json.loads(t[t.index("{"):t.rindex("}") + 1])["groups"]; g = [x for y in codex for x in y]; assert set(g) <= set(A) and len(g) == len(set(g)); E = defaultdict(list)
    def add(a, b, who):
        if a in A and b in A: E[tuple(sorted((a, b)))].append(who)
    for r in read("exp16/overlap.json"):
        for k in ("dev", "dropped"):
            for o, v in r[k].items():
                if k == "dev" or r["id"] < o: add(r["id"], o.removeprefix("old"), "Exp 16 (" + ", ".join(v) + ")")
    for a, b in combinations([q for q in A if q in Q and Q[q]["source"] == "new"], 2):
        if Q[a]["group"] == Q[b]["group"]: add(a, b, "Exp 13 group")
    for a, b, _ in read("exp13/subjects.json")["pairs"]: add(a, b.removeprefix("old"), "Exp 13 pair")
    for a, b in MINE: add(a, b, "Claude, new")
    for y in codex:
        for a, b in combinations(y, 2): add(a, b, "Codex, new")
    block = {q: q for q in A}
    for a, b in E:
        x, y = block[a], block[b]; block = {q: x if z == y else z for q, z in block.items()}
    for (a, b), w in E.items(): print(a, b, w)
    c = Counter(block.values()); print(len(A), "questions,", len(c), "blocks, sizes", dict(Counter(c.values())))
    json.dump({"links": [[a, b, w] for (a, b), w in sorted(E.items())], "questions": [{"id": q, "source": Q[q]["source"] + ", dev" if q in Q else "dropped", "block": block[q], "question": TEXT[q], "answers": a} for q, a in A.items()]}, open(R / "exp16/noise_data.json", "w"), indent=0, ensure_ascii=False)

if __name__ == "__main__": {"check": check, "build": build}[sys.argv[1]](Path(sys.argv[2]).expanduser())
