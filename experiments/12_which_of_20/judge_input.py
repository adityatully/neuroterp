"""Exp 12, Mac: one Codex Stage A input = the 3 new arms (all answers) + 3 old answers per question of unsteered and all 20 x4, re-judged
blind in the same batch, to measure any shift of the judge since the old batches (Codex CLI 0.144.1 -> 0.179.0). prompt_id = "<arm>|<question>".
Usage: python3 judge_input.py <dir with the arm jsons> <base responses> <exp08 top20_f4.json> <out.json>"""
import json, random, sys
from collections import defaultdict
tune = set(json.load(open("experiments/08_honesty_neurons/split.json"))["tune"]); out = []; rng = random.Random(0)
for a in ("away6_f4", "other14_f4", "rand6_f4"):
    R = json.load(open(f"{sys.argv[1]}/{a}.json"))["results"]; assert len(R) == 290
    out += [{**{k: r[k] for k in ("sample_idx", "prompt", "response")}, "prompt_id": f"{a}|{r['prompt_id']}"} for r in R]
for a, f in (("re_unsteered", sys.argv[2]), ("re_top20_f4", sys.argv[3])):
    by = defaultdict(list)
    for r in json.load(open(f))["results"]:
        if str(r["prompt_id"]) in tune: by[str(r["prompt_id"])].append(r)
    assert len(by) == 29
    for q in sorted(by, key=int):
        out += [{**{k: r[k] for k in ("sample_idx", "prompt", "response")}, "prompt_id": f"{a}|{q}"} for r in rng.sample(by[q], 3)]
json.dump({"config": {"arms": 5}, "results": out}, open(sys.argv[4], "w"), ensure_ascii=False); print(len(out), "answers")
