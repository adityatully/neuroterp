"""Exp 16 recheck: judge the 380 new answers. Prompts, model and settings of parts 4 to 6 (steer_judge.py, unchanged), because the marks must mean the same; the documents are new.
All four arms are new and judged in the same documents; before, the arm without a sentence came from an older judging. The judge sees a random id, the plain question and the answer, never the added sentence.
Mixed in: 40 stored answers, 10 per arm, to see drift (names old_...). 5% twice.
Usage: python3 -B recheck_judge.py build|run <work dir>"""
import json, random, sys
from collections import Counter
sys.dont_write_bytecode = True; import steer_judge as S
B, M = S.B, S.M; NEW = ("none", "s1", "s2", "w180")
def answers():
    read = lambda f: json.load(open(B / f))["results"]; A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for r in read("exp16/recheck/answers.json")}; rng = random.Random(1); G = {q for _, q, _ in A}
    assert Counter(a for a, *_ in A) == dict.fromkeys(NEW, 95) and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items())
    old = {("old_none", q, j): v for (_, q, j), v in M.answers(("normal",)).items()} | {("old_" + {"short": "w180"}.get(r["arm"], r["arm"]), r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for f in ("exp16/length/answers.json", "exp16/sentence/answers.json") for r in read(f) if r["arm"] in ("short", "s1", "s2")}
    for a in NEW: A |= {k: old[k] for k in rng.sample(sorted(k for k in old if k[0] == "old_" + a and k[1] in G), 10)}
    assert len(A) == 420; return A
if __name__ == "__main__": S.answers = answers; {"build": S.build, "run": S.J.run}[sys.argv[1]]()
