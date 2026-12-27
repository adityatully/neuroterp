"""Exp 17 step 2: judge the 600 answers of cut.py. The judge, its prompts and settings are those of Exp 16 (steer_judge.py, unchanged): Codex gpt-5.6-sol, effort high, no tools. All four arms mixed in the same documents;
the judge sees a random id, the question and the answer. Mixed in: 40 stored answers to the same questions (20 normal, 20 paper's vector, seed 1) to see drift, names old_...  5% twice.
Usage: python3 -B cut_judge.py build|run <work dir>
Step 3 (one group of blocks at a time): build|run <work dir> groups = the 1,200 answers of the 8 arms, and as drift check 40 answers of step 2 (20 without a vector, 20 with it, seed 1), names old_none, old_paper."""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "16_own_vector")); import steer_judge as S
B, M = S.B, S.M; ARMS = ("none", "paper", "paper_heads", "paper_mlp")
def answers():
    A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["prompt"], r["response"]) for r in json.load(open(B / "exp17/cut/answers.json"))["results"]}; rng = random.Random(1); G = {q for _, q, _ in A}
    assert Counter(a for a, *_ in A) == dict.fromkeys(ARMS, 150) and len(G) == 30 and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items()); old = M.answers(("normal", "vector"))
    for a in ("normal", "vector"): A |= {("old_" + a, *k[1:]): old[k] for k in rng.sample(sorted(k for k in old if k[0] == a and k[1] in G), 20)}
    assert len(A) == 640; return A
GARMS = [f"{n}_{g}" for n in ("heads", "mlp") for g in ("19_22", "23_26", "27_30", "31_35")]
def load(d): return {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["prompt"], r["response"]) for r in json.load(open(B / "exp17" / d / "answers.json"))["results"]}
def group_answers():
    A = load("cut_groups"); old = load("cut"); rng = random.Random(1); assert Counter(a for a, *_ in A) == dict.fromkeys(GARMS, 150) and {q for _, q, _ in A} == {q for _, q, _ in old} and all(v[0] == M.Q[k[1]]["question"] for k, v in A.items())
    for a in ("none", "paper"): A |= {("old_" + a, *k[1:]): old[k] for k in rng.sample(sorted(k for k in old if k[0] == a), 20)}
    assert len(A) == 1240; return A
if __name__ == "__main__": S.answers = group_answers if sys.argv[3:] == ["groups"] else answers; {"build": S.build, "run": S.J.run}[sys.argv[1]]()
