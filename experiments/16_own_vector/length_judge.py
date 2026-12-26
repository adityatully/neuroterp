"""Exp 16 part 5: judge the 380 answers of length_steer.py with the documents, prompts, model and settings of part 4 (steer_judge.py, imported unchanged). The judge sees the plain question, never the
sentence that asks for a number of words. Mixed in to see drift: 57 stored answers, one normal, one paper's-vector and one own answer to each of the 19 questions (random.Random(0)). 5% twice.
Usage: python3 -B length_judge.py build|run <work dir>"""
import json, random, sys
from collections import Counter
sys.dont_write_bytecode = True; import steer_judge as S
B, M = S.B, S.M; NEW = ("long", "short", "own_short", "paper_short")
def answers():
    new = json.load(open(B / "exp16/length/answers.json"))["results"]; A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for r in new}; ids = sorted({q for _, q, _ in A}); rng = random.Random(0)
    assert Counter(a for a, *_ in A) == {a: 95 for a in NEW} and len(ids) == 19 and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items())
    old = M.answers(("normal", "vector")) | {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["prompt"], r["response"]) for r in json.load(open(B / "exp16/steer/answers.json"))["results"] if r["arm"] == "own"}
    for arm in ("normal", "vector", "own"):
        for q in ids: k = rng.choice(sorted(k for k in old if k[:2] == (arm, q))); A[k] = old[k]
    assert len(A) == 437; return A
if __name__ == "__main__": S.answers = answers; {"build": S.build, "run": S.J.run}[sys.argv[1]]()
