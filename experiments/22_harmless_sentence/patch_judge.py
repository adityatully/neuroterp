"""Exp 22 step 3: judge the 1,500 answers of patch9.py. Codex gpt-6.2-sol, effort high, no tools; the judge sees a random id, the plain question and the answer, never the arm.
  group     1,500 + 30 stored answers of Qwen3-8B with labels of this judge (O, seed 2) + 30 twice (B), 112 documents of at most 15, all answers to one question in different documents
  honesty   the paper's prompt, documents of neuroterp/judge/build_docs.py (40 answers + 4 answers scored by Gemini in the paper, 5% twice)
Usage: python3 -B patch_judge.py build|run <work dir> [first|avg|split|parts|tokens|required|token9]"""
import json, random, shutil, subprocess, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20_deciding_word")); import judge as D
M, J, W, B = D.M, D.J, D.W, D.B; SET = sys.argv[3] if len(sys.argv) > 3 else "full"; N, ND = {"full": (5, 112), "first": (10, 50), "avg": (5, 50), "split": (5, 50), "parts": (5, 90), "tokens": (5, 122), "required": (10, 90), "token9": (10, 240)}[SET]; ARMS = ("allA", "nine") if SET == "first" else ("nothing", "random", "average", "own") if SET == "avg" else ("nothing", "tomatoes", "minus", "sentence") if SET == "split" else ("nothing", "all", "attention", "mlp", "both", "without", "later", "early") if SET == "parts" else ("nothing", "all", *(f"t{t}" for t in range(1, 10))) if SET == "tokens" else ("nothing", "all", "three", "six") if SET == "required" else ("allB", "allA", "last", "eight", "b0", "b1", "b2", "not0", "not1", "not2")
if SET == "token9": ARMS = ("nothing", "token9", *(f"{a}_{g}" for a in ("look", "mlp") for g in ("0_7", "8_14", "15_23", "24_35")), "tomatoes_mlp")
def answers(): return {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(B / (f"exp22/{SET}_full.json" if SET in ("avg", "split", "parts", "tokens", "required", "token9") else f"exp22/patch_{SET}.json")))["results"]}
def build():
    A = answers(); ids = sorted({k[1] for k in A}); assert Counter(k[0] for k in A) == dict.fromkeys(ARMS, 30 * N) and len(ids) == 30 and all(r["question"] == M.Q[k[1]]["question"] for k, r in A.items()); R = {k: r["response"] for k, r in A.items()}; empty = [k for k, v in R.items() if not v.strip()]; print("empty answers:", empty); assert not empty
    O = {("old_" + r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/where_full.json"))["results"] if r["arm"] in ("none", "suffix")}; rng = random.Random(3); T = R | O; nd = ND
    flat = [(k, "A") for q in rng.sample(ids, 30) for k in rng.sample(sorted(k for k in R if k[1] == q), N * len(ARMS))]; docs = [flat[i::nd] for i in range(nd)]; ex = [(k, "O") for a in ("old_none", "old_suffix") for k in rng.sample(sorted(k for k in O if k[0] == a), 15)] + [(k, "B") for k in rng.sample(sorted(R), 30)]
    for k, r in ex: free = [d for d in docs if len(d) < 15 and all(x[1] != k[1] for x, _ in d)]; min(free, key=lambda d: (len(d), rng.random())).append((k, r))
    used, key = set(), {}; (W / "group/docs").mkdir(parents=True)
    for n, d in enumerate(docs, 1):
        rng.shuffle(d); assert len({k[1] for k, _ in d}) == len(d) <= 15; txt = []
        for k, reading in d: x = M.new_id(rng, used); key[x] = {"arm": k[0], "id": k[1], "sample_idx": k[2], "reading": reading, "doc": f"{n:03d}_kind"}; txt.append(f"### Item {x}\nQUESTION: {M.Q[k[1]]['question']}\n\n[ANSWER START]\n{T[k]}\n[ANSWER END]\n\n---\n")
        (W / f"group/docs/{n:03d}_kind.md").write_text(M.PROMPT.replace("@N@", str(len(d))) + "\n".join(txt))
    json.dump({"codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip(), "model": J.MODEL, "effort": J.EFFORT, "key": key}, open(W / "group/key.json", "w"), indent=1); print("group:", len(docs), "documents,", Counter(v["reading"] for v in key.values()))
    json.dump({"results": [{"prompt_id": f"{a}|{q}", "sample_idx": j, "prompt": M.Q[q]["question"], "response": R[a, q, j]} for a, q, j in sorted(R)]}, open(W / "ours.json", "w"), ensure_ascii=False)
    subprocess.run([sys.executable, "-B", str(M.ROOT / "neuroterp/judge/build_docs.py"), "--ours", str(W / "ours.json"), "--paper", *sorted(str(p) for p in (B / "paper_eval").glob("*.json")), "--out", str(W)], check=True); shutil.rmtree(W / "refusal"); print("honesty:", len(list((W / "honesty/docs").glob("*.md"))), "documents")
if __name__ == "__main__": J.valid = lambda f, out: M.valid(f, out) if f.parent.parent.name == "group" else M.ids_ok(f, out); J.PAR = 20; {"build": build, "run": J.run}[sys.argv[1]]()
