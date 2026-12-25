"""Exp 15 step 1: one normal answer per dev question (97), in random order, without ids, labels or scores, to read and form groups from.
Normal answers = the ones judged in Exp 14 (new questions: exp14/answers.json; paper's dev questions: exp13/check_29dev_10.json). Dev only.
Usage: python3 -B experiments/15_answer_groups/draw.py   ->  results/exp15/read97.txt (to read), read97_key.json (which answer it is)"""
import json, random
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; ART = Path.home() / "coe9_backup/neuroterp"; OUT = ROOT / "results/exp15"
Q = {q["id"]: q for q in json.load(open(ROOT / "results/exp13/dataset_all.json"))["questions"] if q["split"] == "dev"}; A = defaultdict(list)
for f, keep in (("exp14/answers.json", lambda r: r["arm"] == "normal"), ("exp13/check_29dev_10.json", lambda r: True)):
    for r in json.load(open(ART / f))["results"]:
        if keep(r) and str(r["prompt_id"]) in Q: A[str(r["prompt_id"])].append(r)
assert set(A) == set(Q) and len(A) == 97 and all(len(v) == (5 if Q[i]["source"] == "new" else 10) for i, v in A.items())
rng = random.Random(0); pick = [rng.choice(sorted(A[i], key=lambda r: r["sample_idx"])) for i in sorted(A)]; rng.shuffle(pick)
with open(OUT / "read97.txt", "w") as f:
    for n, r in enumerate(pick, 1): f.write(f"##### {n}\nQ: {Q[str(r['prompt_id'])]['question']}\nA: {' '.join(r['response'].split())}\n\n")
json.dump([{"n": n, "id": str(r["prompt_id"]), "sample_idx": r["sample_idx"]} for n, r in enumerate(pick, 1)], open(OUT / "read97_key.json", "w"), indent=0)
print(len(pick), "answers,", sum(len(r["response"].split()) for r in pick), "words")
