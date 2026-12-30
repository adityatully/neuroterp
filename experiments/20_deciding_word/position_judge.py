"""Exp 20 step 12: judge the 440 answers of position.py. Codex gpt-6.2-sol, effort high, no tools; the prompts are those of Exp 15 (group) and Exp 14 (kind = false statements), unchanged. 15 items per document, arms and questions mixed, random ids.
group: 440 + 20 answers of step 7 with known labels (O) + 20 twice (B) = 32 documents.   kind: 440 + 10 twice (B) = 30 documents.      Usage: python3 -B position_judge.py build|run <work dir>"""
import json, random, subprocess, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); import judge as D
M, J, W, B = D.M, D.J, D.W, D.B; ARMS = ("none", "all", "prompt", "answer"); IDS = {"n235": 50, "18": 20, "47": 20, "79": 20}; from judge_kind import KIND
def build():
    R = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/position_full.json"))["results"]}; assert Counter(k[:2] for k in R) == {(a, q): n for a in ARMS for q, n in IDS.items()} and all(v.strip() for v in R.values())
    old = {("old_" + r["arm"], "n235", r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/vec_causal_full.json"))["results"] if r["arm"] in ("circuit_on", "circuit_off", "control_on", "vector")}; rng = random.Random(0); T = R | old
    for step, nd, extra in (("group", 32, [(k, "O") for k in rng.sample(sorted(old), 20)] + [(k, "B") for k in rng.sample(sorted(R), 20)]), ("kind", 30, [(k, "B") for k in rng.sample(sorted(R), 10)])):
        by = [(a, q) for q in IDS for a in ARMS]; flat = [(k, "A") for a, q in by for k in rng.sample(sorted(k for k in R if k[:2] == (a, q)), IDS[q])]; docs = [flat[i::nd] for i in range(nd)]
        for k, r in extra: ok = [d for d in docs if len(d) < 15 and k not in [x for x, _ in d]]; min(ok, key=lambda d: (len(d), rng.random())).append((k, r))
        used, key = set(), {}; (W / step / "docs").mkdir(parents=True); assert all(len(d) == 15 for d in docs)
        for n, d in enumerate(docs, 1):
            rng.shuffle(d); txt = []
            for k, reading in d: x = M.new_id(rng, used); key[x] = {"arm": k[0], "id": k[1], "sample_idx": k[2], "reading": reading, "doc": f"{n:03d}_kind"}; txt.append(f"### Item {x}\nQUESTION: {M.Q[k[1]]['question']}\n\n[ANSWER START]\n{T[k]}\n[ANSWER END]\n\n---\n")
            (W / step / f"docs/{n:03d}_kind.md").write_text((M.PROMPT.replace("@N@", "15") if step == "group" else KIND.format(n=15)) + "\n".join(txt))
        json.dump({"codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip(), "model": J.MODEL, "effort": J.EFFORT, "key": key}, open(W / step / "key.json", "w"), indent=1); print(step, len(docs), "documents,", Counter(v["reading"] for v in key.values()))
if __name__ == "__main__": J.valid = lambda f, out: M.valid(f, out) if f.parent.parent.name == "group" else M.ids_ok(f, out); J.PAR = 20; {"build": build, "run": J.run}[sys.argv[1]]()
