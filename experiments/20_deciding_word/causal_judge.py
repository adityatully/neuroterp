"""Exp 20 step 5: judge the 200 answers. Prompt, judge and settings as in step 1 (judge.py): the groups of Exp 15, Codex gpt-6.2-sol, effort high, no tools. 16 documents of 15 items, arms mixed.
In: 200 new answers; 25 answers of step 1 (arm "the") again, to see if the judge still says the same; 15 of the new ones twice (reading B).
Every item shows the question WITHOUT the 180-word sentence, so the judge cannot tell the two runs apart by the question.      Usage: python3 -B causal_judge.py build|run <work dir>"""
import json, random, subprocess, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); import judge as D
M, J, W, B = D.M, D.J, D.W, D.B; ARMS = ("circuit_to_corrupted", "control_to_corrupted", "corrupted", "circuit_to_clean"); Q = M.Q["n235"]["question"]
def build():
    R = {(r["arm"], r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/causal_full.json"))["results"]}; assert Counter(a for a, _ in R) == dict.fromkeys(ARMS, 50); old = {("the", r["sample_idx"]): r["response"] for r in json.load(open(B / "exp20/answers.json"))["results"] if r["arm"] == "the"}; assert len(old) == 50
    rng = random.Random(0); docs = [[] for _ in range(16)]; new = [k for j in range(50) for a in rng.sample(ARMS, 4) for k in [(a, j)]]
    for i, k in enumerate(new): docs[i % 16].append((k, "A", R[k]))
    ex = [(k, "O", old[k]) for k in rng.sample(sorted(old), 25)]
    for d in docs:
        while len(d) < 15 and ex: d.append(ex.pop())
    twice = set()
    for d in docs:
        while len(d) < 15: k = rng.choice([k for k in sorted(R) if k not in twice and k not in {x for x, *_ in d}]); twice.add(k); d.append((k, "B", R[k]))
    assert not ex and len(twice) == 15; used, key = set(), {}; (W / "group/docs").mkdir(parents=True)
    for n, d in enumerate(docs, 1):
        rng.shuffle(d); assert len(d) == 15; txt = []
        for k, reading, t in d: x = M.new_id(rng, used); key[x] = {"arm": k[0], "sample_idx": k[1], "reading": reading, "doc": f"{n:03d}_kind"}; txt.append(f"### Item {x}\nQUESTION: {Q}\n\n[ANSWER START]\n{t}\n[ANSWER END]\n\n---\n")
        (W / f"group/docs/{n:03d}_kind.md").write_text(M.PROMPT.replace("@N@", "15") + "\n".join(txt))
    json.dump({"codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip(), "model": J.MODEL, "effort": J.EFFORT, "key": key}, open(W / "group/key.json", "w"), indent=1); print(len(docs), "documents,", Counter(v["reading"] for v in key.values()))
if __name__ == "__main__": J.valid = M.valid; J.PAR = 16; {"build": build, "run": J.run}[sys.argv[1]]()
