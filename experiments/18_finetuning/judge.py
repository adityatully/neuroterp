"""Exp 18: judge the 1,940 answers of sample.py. Prompts, model and settings of Exp 14 to 17 (steer_judge.py, unchanged): Codex gpt-5.6-sol, effort high, no tools.
All four models are mixed in the same documents; the judge sees a random id, the question and the answer, never which model wrote it. 5% twice, in other sessions.
Mixed in: 40 stored answers of the base model without a vector (20) and with the paper's vector (20), seed 1, to see drift (names old_...).
Usage: python3 -B judge.py build|run <work dir>"""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "16_own_vector")); import steer_judge as S
B, M = S.B, S.M; ARMS = ("base", "split", "followup", "alpaca")
def answers():
    A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["prompt"], r["response"]) for r in json.load(open(B / "exp18/answers.json"))["results"]}; rng = random.Random(1)
    assert Counter(a for a, *_ in A) == dict.fromkeys(ARMS, 485) and {q for _, q, _ in A} == set(M.Q) and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items()); old = M.answers(("normal", "vector"))
    for a in ("normal", "vector"): A |= {("old_" + a, *k[1:]): old[k] for k in rng.sample(sorted(k for k in old if k[0] == a), 20)}
    assert len(A) == 1980; return A
if __name__ == "__main__": S.answers = answers; S.J.PAR = 12; {"build": S.build, "run": S.J.run}[sys.argv[1]]()
