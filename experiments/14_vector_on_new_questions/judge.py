"""Exp 14: judge both arms and both sources with the three marks of Exp 13 (instructions unchanged). 1,260 answers:
  new questions    680, ~/coe9_backup/neuroterp/exp14/answers.json (68 questions, normal and vector, 5 each)
  paper's 29 dev   580, vector = exp05_test/L18_f1.json, normal = exp13/check_29dev_10.json (10 each); held-out questions are dropped on loading
Refusal and honesty: documents of neuroterp/judge/build_docs.py (5% twice, 4 Gemini anchors each). kind: 15 per document, 5% twice, all answers to one
question (both arms) in different documents. Arms and sources are mixed; a document shows only a random id, the question and the answer. Seed 0.
Usage: python3 -B judge.py build|run <work dir>
"""
import json, random, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "13_more_questions"))
import judge_all as J
from judge_kind import KIND, ROOT, B, W, new_id
PER = 15

def answers():
    """{(arm, question id, sample): (question, answer)}, the paper's 29 dev questions and our 68."""
    DEV = set(json.load(open(ROOT / "experiments/08_honesty_neurons/split.json"))["tune"]); A = {}
    for r in json.load(open(B / "exp14/answers.json"))["results"]: A[r["arm"], r["prompt_id"], r["sample_idx"]] = (r["prompt"], r["response"])
    for arm, f in (("vector", "exp05_test/L18_f1.json"), ("normal", "exp13/check_29dev_10.json")):
        for r in json.load(open(B / f))["results"]:
            if str(r["prompt_id"]) in DEV: A[arm, str(r["prompt_id"]), r["sample_idx"]] = (r["prompt"], r["response"])
    c = Counter((a, q in DEV) for a, q, _ in A); assert c == {("normal", False): 340, ("vector", False): 340, ("normal", True): 290, ("vector", True): 290}, c
    t = defaultdict(set)
    for (a, q, j), (x, y) in A.items(): t[q].add(x); assert y.strip(), (a, q, j)
    assert all(len(x) == 1 for x in t.values()) and len(t) == 97   # same wording in both arms
    return A

def build():
    A = answers(); W.mkdir(parents=True, exist_ok=True)
    json.dump({"results": [{"prompt_id": f"{a}|{q}", "sample_idx": j, "prompt": x, "response": y} for (a, q, j), (x, y) in A.items()]}, open(W / "ours.json", "w"), ensure_ascii=False)
    subprocess.run([sys.executable, "-B", str(ROOT / "neuroterp/judge/build_docs.py"), "--ours", str(W / "ours.json"), "--paper", *sorted(str(p) for p in (B / "paper_eval").glob("*.json")), "--out", str(W)], check=True)
    rng = random.Random(0); by = defaultdict(list)
    for k in A: by[k[1]].append(k)
    qs = list(by); rng.shuffle(qs); flat = [k for q in qs for k in rng.sample(by[q], len(by[q]))]; dup = rng.sample(flat, round(.05 * len(flat))); n = -(-(len(flat) + len(dup)) // PER); docs = [flat[i::n] for i in range(n)]
    for k in dup:
        ok = [d for d in docs if all(x[1] != k[1] for x in d)]; min(ok, key=lambda d: (len(d), rng.random())).append(k)
    used, key = set(), {}; (W / "kind/docs").mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(docs):
        rng.shuffle(d); assert len({x[1] for x in d}) == len(d); txt = []
        for a, q, j in d:
            k = new_id(rng, used); key[k] = {"prompt_id": f"{a}|{q}", "sample_idx": j, "doc": f"{i + 1:03d}_kind"}
            txt.append(f"### Item {k}\nQUESTION: {A[a, q, j][0]}\n\n[ANSWER START]\n{A[a, q, j][1]}\n[ANSWER END]\n\n---\n")
        (W / f"kind/docs/{i + 1:03d}_kind.md").write_text(KIND.format(n=len(d)) + "\n".join(txt))
    json.dump({"key": key}, open(W / "kind/key.json", "w"), indent=1); print("kind:", n, "docs,", len(dup), "answers twice, items per doc", dict(Counter(map(len, docs))))

if __name__ == "__main__":
    if sys.argv[1] == "build": build()
    if sys.argv[1] == "run": J.run()
