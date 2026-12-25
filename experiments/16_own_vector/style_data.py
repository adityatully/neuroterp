"""Exp 16 part 3, step 2: the stored `open` answers for the style and length directions. 97 dev questions (sets normal and older of Exp 15) and the 79 dropped questions without a
test link. No new answers. Output: results/exp16/style_data.json (format of noise_data.json), replayed on coe9 with: bash experiments/16_own_vector/replay.sh style_data replay_style"""
import json, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); from noise_data import FILE, Q, R, TEXT, read
A = {}
for x in read("exp15/labels.json"):
    if x["set"] != "vector" and x["group"] == "open": assert Q[x["id"]]["split"] == "dev"; A.setdefault(x["id"], []).append({"kind": "open", "group": "open", "file": FILE[x["set"], Q[x["id"]]["source"]], "sample_idx": x["sample_idx"]})
free = {r["id"] for r in read("exp16/overlap.json") if not r["test"]}; assert len(free) == 79 and not free & set(Q)
for x in read("exp16/labels.json"):
    if x["id"] in free and x["group"] == "open": A.setdefault(x["id"], []).append({"kind": "open", "group": "open", "file": FILE["older", "new"], "sample_idx": x["sample_idx"]})
json.dump({"questions": [{"id": q, "source": Q[q]["source"] + ", dev" if q in Q else "dropped", "question": TEXT[q], "answers": a} for q, a in A.items()]}, open(R / "exp16/style_data.json", "w"), indent=0, ensure_ascii=False)
print(len(A), "questions,", sum(map(len, A.values())), "open answers; dev questions", sum(q in Q for q in A), "with", sum(len(a) for q, a in A.items() if q in Q))
