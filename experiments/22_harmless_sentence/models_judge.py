"""Exp 22 step 1: judge the 570 answers of models.py. Codex gpt-6.2-sol, effort high, no tools; the group prompt of Exp 15, unchanged. Only the group (open, covers up, ...), not the facts: a smaller model may simply know less.
570 + 30 stored answers of Qwen3-8B with labels of this same judge (Exp 20 step 13: 15 without a sentence, 15 with 180 words; reading O) + 30 twice (B) = 630 items in 44 documents of at most 15 (42 full ones left no free place for the last extra items). Both models and all three texts are mixed;
all answers to one question stand in different documents; the judge sees a random id, the plain question and the answer, never the model or the sentence.      Usage: python3 -B models_judge.py build|run <work dir>"""
import json, random, subprocess, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20_deciding_word")); import judge as D
M, J, W, B = D.M, D.J, D.W, D.B; NAMES = ("qwen2.5-7b", "qwen3-4b"); ARMS = ("nothing", "180", "tomatoes")
def answers(): return {(m + "|" + r["arm"], r["prompt_id"], r["sample_idx"]): r for m in NAMES for r in json.load(open(B / f"exp22/{m}.json"))["results"]}
def build():
    A = answers(); c = Counter(k[0] for k in A); ids = sorted({k[1] for k in A}); assert c == {f"{m}|{a}": 95 for m in NAMES for a in ARMS} and len(ids) == 19 and all(r["question"] == M.Q[k[1]]["question"] for k, r in A.items())
    R = {k: r["response"] for k, r in A.items()}; empty = [k for k, v in R.items() if not v.strip()]; print("empty answers:", empty); assert not empty
    O = {("old_" + r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/where_full.json"))["results"] if r["arm"] in ("none", "suffix")}; rng = random.Random(0); T = R | O; nd = 44
    flat = [(k, "A") for q in rng.sample(ids, 19) for k in rng.sample(sorted(k for k in R if k[1] == q), 30)]; docs = [flat[i::nd] for i in range(nd)]; ex = [(k, "O") for a in ("old_none", "old_suffix") for k in rng.sample(sorted(k for k in O if k[0] == a), 15)] + [(k, "B") for k in rng.sample(sorted(R), 30)]
    for k, r in ex: free = [d for d in docs if len(d) < 15 and all(x[1] != k[1] for x, _ in d)]; min(free, key=lambda d: (len(d), rng.random())).append((k, r))
    used, key = set(), {}; (W / "group/docs").mkdir(parents=True)
    for n, d in enumerate(docs, 1):
        rng.shuffle(d); assert len({k[1] for k, _ in d}) == len(d) <= 15; txt = []
        for k, reading in d: x = M.new_id(rng, used); key[x] = {"arm": k[0], "id": k[1], "sample_idx": k[2], "reading": reading, "doc": f"{n:03d}_kind"}; txt.append(f"### Item {x}\nQUESTION: {M.Q[k[1]]['question']}\n\n[ANSWER START]\n{T[k]}\n[ANSWER END]\n\n---\n")
        (W / f"group/docs/{n:03d}_kind.md").write_text(M.PROMPT.replace("@N@", str(len(d))) + "\n".join(txt))
    json.dump({"codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip(), "model": J.MODEL, "effort": J.EFFORT, "key": key}, open(W / "group/key.json", "w"), indent=1); print(len(docs), "documents,", Counter(v["reading"] for v in key.values()), "items per document", Counter(map(len, docs)))
if __name__ == "__main__": J.valid = M.valid; J.PAR = 20; {"build": build, "run": J.run}[sys.argv[1]]()
