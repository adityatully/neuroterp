"""Exp 16 part 6: judge the 675 answers of sentence_steer.py, with the documents, prompts, model and settings of parts 4 and 5 (steer_judge.py, imported unchanged). The judge sees the plain question,
never the added sentence. Mixed in to see drift: 60 stored answers (random.Random(0)): 30 normal, 15 paper's vector, 15 of part 5 with 180 words. 5% twice.
Usage: python3 -B sentence_judge.py build|run <work dir>"""
import json, random, sys
from collections import Counter
sys.dont_write_bytecode = True; import steer_judge as S
B, M = S.B, S.M; NEW = ("w180", "s1", "s2", "s3")
def answers():
    read = lambda f: json.load(open(B / f))["results"]; A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for r in read("exp16/sentence/answers.json")}; rng = random.Random(0)
    assert Counter(a for a, *_ in A) == {"w180": 390, "s1": 95, "s2": 95, "s3": 95} and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items())
    old = M.answers(("normal", "vector")) | {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["question"], r["response"]) for r in read("exp16/length/answers.json") if r["arm"] == "short"}
    for arm, n in (("normal", 30), ("vector", 15), ("short", 15)): A |= {k: old[k] for k in rng.sample(sorted(k for k in old if k[0] == arm), n)}
    assert len(A) == 735; return A
if __name__ == "__main__": S.answers = answers; {"build": S.build, "run": S.J.run}[sys.argv[1]]()
