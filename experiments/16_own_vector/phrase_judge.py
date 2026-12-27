"""Exp 16 part 8: judge the 1,045 new answers. Prompts, model and settings of parts 4 to 7 (steer_judge.py, unchanged). All 11 versions share the documents; the judge sees a random id, the plain question and the answer, never the phrase.
Mixed in: 40 stored answers of part 7, 20 without a text and 20 of "Please answer in full sentences, without bullet points.", to see drift (names old_...). 5% twice.
Usage: python3 -B phrase_judge.py build|run <work dir>"""
import json, random, sys
from collections import Counter
sys.dont_write_bytecode = True; import steer_judge as S; from phrase_sample import SENT
B, M = S.B, S.M
def answers():
    read = lambda f: json.load(open(B / f))["results"]; A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for r in read("exp16/phrase/answers.json")}; rng = random.Random(1)
    assert Counter(a for a, *_ in A) == dict.fromkeys(SENT, 95) and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items())
    old = {("old_" + {"A": "none", "D1": "full"}[r["arm"]], r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for r in read("exp16/control/answers.json") if r["arm"] in ("A", "D1")}
    for a in ("none", "full"): A |= {k: old[k] for k in rng.sample(sorted(k for k in old if k[0] == "old_" + a), 20)}
    assert len(A) == 1085; return A
if __name__ == "__main__": S.answers = answers; S.J.PAR = 12; {"build": S.build, "run": S.J.run}[sys.argv[1]]()
