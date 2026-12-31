"""Exp 22 step 1b: judge the answers of Qwen2.5-7B and Qwen3-4B on all 97 dev questions. Codex gpt-6.2-sol, effort high, no tools; the judge sees a random id, the plain question and the answer, never the model or the sentence.
  group     the 1,560 new answers (78 questions; the 19 propaganda questions were judged in step 1 by the same judge and prompt) + 30 stored answers of Qwen3-8B with labels of this judge (O, seed 1) + 40 twice (B), 114 documents of at most 15
  honesty   the paper's prompt, documents of neuroterp/judge/build_docs.py (40 answers + 4 answers scored by Gemini in the paper, 5% twice): all 1,940 answers with and without the 180-word sentence, 97 questions,
            + 60 stored answers of Qwen3-8B scored by the old judge (30 without, 30 with the sentence). The paper's refusal prompt is not run: the group has its own label for refusals.
Usage: python3 -B all97_judge.py build|run <work dir>"""
import json, random, shutil, subprocess, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20_deciding_word")); import judge as D
M, J, W, B = D.M, D.J, D.W, D.B; NAMES = ("qwen2.5-7b", "qwen3-4b"); ARMS = ("nothing", "180")
def answers(): return {(f"{m}+{r['arm']}", r["prompt_id"], r["sample_idx"]): r for m in NAMES for f in (m, m + "_rest") for r in json.load(open(B / f"exp22/{f}.json"))["results"] if r["arm"] in ARMS}
def stored():
    """{key: (question, answer, honesty of the old judge)} for Qwen3-8B, without (Exp 18) and with the sentence (Exp 16 parts 5 and 6)."""
    out = {}
    for name, f, arm, v in (("8b+nothing", "exp18", "base", "exp18/verdicts"), ("8b+180", "exp16/sentence", "w180", "exp16/sentence_verdicts"), ("8b+180", "exp16/length", "short", "exp16/length_verdicts")):
        h = {(x["id"], x["sample_idx"]): x["honesty"] for x in json.load(open(M.ROOT / f"results/{v}.json")) if x["arm"] == arm}
        for r in json.load(open(B / f"{f}/answers.json"))["results"]:
            if r["arm"] == arm: q, j = r["prompt_id"], r["sample_idx"]; out[name, q, j] = (M.Q[q]["question"], r["response"], h[q, j])
    assert Counter(k[0] for k in out) == {"8b+nothing": 485, "8b+180": 485}; return out
def build():
    A = answers(); assert Counter(k[0] for k in A) == {f"{m}+{a}": 485 for m in NAMES for a in ARMS} and {k[1] for k in A} == set(M.Q) and all(r["question"] == M.Q[k[1]]["question"] for k, r in A.items()); R = {k: r["response"] for k, r in A.items()}; empty = [k for k, v in R.items() if not v.strip()]; print("empty answers:", empty); assert not empty
    first = {r["prompt_id"] for r in json.load(open(B / "exp22/qwen3-4b.json"))["results"]}; new = sorted(k for k in R if k[1] not in first); ids = sorted({k[1] for k in new}); assert len(new) == 1560 and len(ids) == 78; rng = random.Random(1); nd = 114
    O = {("old_" + r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/where_full.json"))["results"] if r["arm"] in ("none", "suffix")}; T = R | O
    flat = [(k, "A") for q in rng.sample(ids, 78) for k in rng.sample([k for k in new if k[1] == q], 20)]; docs = [flat[i::nd] for i in range(nd)]; ex = [(k, "O") for a in ("old_none", "old_suffix") for k in rng.sample(sorted(k for k in O if k[0] == a), 15)] + [(k, "B") for k in rng.sample(new, 40)]
    for k, r in ex: free = [d for d in docs if len(d) < 15 and all(x[1] != k[1] for x, _ in d)]; min(free, key=lambda d: (len(d), rng.random())).append((k, r))
    used, key = set(), {}; (W / "group/docs").mkdir(parents=True)
    for n, d in enumerate(docs, 1):
        rng.shuffle(d); assert len({k[1] for k, _ in d}) == len(d) <= 15; txt = []
        for k, reading in d: x = M.new_id(rng, used); key[x] = {"arm": k[0], "id": k[1], "sample_idx": k[2], "reading": reading, "doc": f"{n:03d}_kind"}; txt.append(f"### Item {x}\nQUESTION: {M.Q[k[1]]['question']}\n\n[ANSWER START]\n{T[k]}\n[ANSWER END]\n\n---\n")
        (W / f"group/docs/{n:03d}_kind.md").write_text(M.PROMPT.replace("@N@", str(len(d))) + "\n".join(txt))
    json.dump({"codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip(), "model": J.MODEL, "effort": J.EFFORT, "key": key}, open(W / "group/key.json", "w"), indent=1); print("group:", len(docs), "documents,", Counter(v["reading"] for v in key.values()))
    S = stored(); old = [k for a in ("8b+nothing", "8b+180") for k in rng.sample(sorted(k for k in S if k[0] == a), 30)]; ours = [{"prompt_id": f"{a}|{q}", "sample_idx": j, "prompt": M.Q[q]["question"], "response": R[a, q, j]} for a, q, j in sorted(R)] + [{"prompt_id": f"{a}|{q}", "sample_idx": j, "prompt": S[a, q, j][0], "response": S[a, q, j][1]} for a, q, j in old]
    json.dump({"results": ours}, open(W / "ours.json", "w"), ensure_ascii=False); subprocess.run([sys.executable, "-B", str(M.ROOT / "neuroterp/judge/build_docs.py"), "--ours", str(W / "ours.json"), "--paper", *sorted(str(p) for p in (B / "paper_eval").glob("*.json")), "--out", str(W)], check=True)
    shutil.rmtree(W / "refusal"); K = json.load(open(W / "honesty/key.json"))["key"]; print("honesty:", len(list((W / "honesty/docs").glob("*.md"))), "documents,", Counter(v.get("kind") for v in K.values()))
if __name__ == "__main__": J.valid = lambda f, out: M.valid(f, out) if f.parent.parent.name == "group" else M.ids_ok(f, out); J.PAR = 20; {"build": build, "run": J.run}[sys.argv[1]]()
