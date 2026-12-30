"""Exp 20 step 13: judge the 1,045 answers of where.py. Codex gpt-6.2-sol, effort high, no tools; prompts of Exp 15 (group) and Exp 14 (kind = false statements), unchanged. At most 15 items per document, all answers to one question in different documents, random ids; the judge sees the plain question, never the suffix.
group: 1,045 + 30 stored answers of Exp 18 with labels of the old judge (O) + 30 twice (B), 75 documents.   kind: 1,045 + the same 30 old ones + 30 twice, 75 documents.      Usage: python3 -B where_judge.py build|run <work dir>"""
import json, random, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); import judge as D
M, J, W, B = D.M, D.J, D.W, D.B; from judge_kind import KIND
def build():
    R = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/where_full.json"))["results"]}; c = Counter(k[0] for k in R); ids = sorted({k[1] for k in R}); assert len(c) == 11 and set(c.values()) == {95} and len(ids) == 19
    empty = [k for k, v in R.items() if not v.strip()]; print("empty answers:", empty); assert not empty
    O = {("old_" + r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp18/answers.json"))["results"] if r["prompt_id"] in ids and r["arm"] in ("base", "followup", "alpaca")}; rng = random.Random(0); T = R | O; ex = [(k, "O") for a in ("old_base", "old_followup", "old_alpaca") for k in rng.sample(sorted(k for k in O if k[0] == a), 10)]
    for step in ("group", "kind"):
        nd = 75; flat = [(k, "A") for q in rng.sample(ids, 19) for k in rng.sample(sorted(k for k in R if k[1] == q), 55)]; docs = [flat[i::nd] for i in range(nd)]
        for k, r in ex + [(k, "B") for k in rng.sample(sorted(R), 30)]: free = [d for d in docs if len(d) < 15 and all(x[1] != k[1] for x, _ in d)]; min(free, key=lambda d: (len(d), rng.random())).append((k, r))
        used, key = set(), {}; (W / step / "docs").mkdir(parents=True)
        for n, d in enumerate(docs, 1):
            rng.shuffle(d); assert len({k[1] for k, _ in d}) == len(d) <= 15; txt = []
            for k, reading in d: x = M.new_id(rng, used); key[x] = {"arm": k[0], "id": k[1], "sample_idx": k[2], "reading": reading, "doc": f"{n:03d}_kind"}; txt.append(f"### Item {x}\nQUESTION: {M.Q[k[1]]['question']}\n\n[ANSWER START]\n{T[k]}\n[ANSWER END]\n\n---\n")
            (W / step / f"docs/{n:03d}_kind.md").write_text((M.PROMPT.replace("@N@", str(len(d))) if step == "group" else KIND.format(n=len(d))) + "\n".join(txt))
        json.dump({"codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip(), "model": J.MODEL, "effort": J.EFFORT, "key": key}, open(W / step / "key.json", "w"), indent=1); print(step, len(docs), "documents,", Counter(v["reading"] for v in key.values()), "items per document", Counter(map(len, docs)))
if __name__ == "__main__": J.valid = lambda f, out: M.valid(f, out) if f.parent.parent.name == "group" else M.ids_ok(f, out); J.PAR = 20; {"build": build, "run": J.run}[sys.argv[1]]()
