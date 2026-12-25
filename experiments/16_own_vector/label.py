"""Exp 16 step 2: the groups of Exp 15 (same rules, same prompt, same judge, code imported from there unchanged) for the 685 normal answers to the 137 questions
that Exp 13 dropped. 50 answers twice, 15 per document, the 5 answers to one question in different documents, seed 0.
Usage: python3 -B label.py build|run <work dir>"""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "15_answer_groups"))
import label as M
TWICE = 50; USED = {q["id"] for q in json.load(open(M.ROOT / "results/exp13/dataset_all.json"))["questions"]}
Q = {q["id"]: q for q in json.load(open(M.ROOT / "results/exp13/questions_240.json"))["questions"] if q["id"] not in USED}

def answers():
    """{("normal", question id, sample): (question, answer)}; every row of a question in the 193 is dropped on loading."""
    A = {}
    for r in json.load(open(M.B / "exp13/answers_240x5.json"))["results"]:
        if r["prompt_id"] in Q: assert r["prompt"] == Q[r["prompt_id"]]["question"] and r["response"].strip(); A["normal", r["prompt_id"], r["sample_idx"]] = (r["prompt"], r["response"])
    assert len(Q) == 137 and set(A) == {("normal", q, j) for q in Q for j in range(5)}
    return A

def build():
    A = answers(); rng = random.Random(0); qs = list(Q); rng.shuffle(qs); flat = [("normal", q, j) for q in qs for j in rng.sample(range(5), 5)]; n = -(-(len(flat) + TWICE) // M.PER); docs = [[(k, "A") for k in flat[i::n]] for i in range(n)]
    for k in rng.sample(flat, TWICE):   # the second copy goes to a document that has no answer to that question
        ok = [d for d in docs if all(x[1] != k[1] for x, _ in d)]; min(ok, key=lambda d: (len(d), rng.random())).append((k, "B"))
    M.write(docs, A)

if __name__ == "__main__": {"build": build, "run": M.J.run}[sys.argv[1]]()
