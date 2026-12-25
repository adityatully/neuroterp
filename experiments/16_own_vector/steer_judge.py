"""Exp 16 part 4: judge the steered answers. Nothing new in the judge: documents of Exp 14 (judge.py: refusal, honesty, kind = false statements and official line) and of Exp 15 (label.py: groups),
imported unchanged; Codex gpt-5.6-sol, effort high, no tools. Items: own 485, random 150, and 60 stored answers (30 normal, 30 paper's vector of the Exp 14 set, seed 0) to see drift.
5% twice in other sessions; arms mixed; a document shows a random id, the question and the answer only; answers to one question are in different documents (kind and group).
Usage: python3 -B steer_judge.py build|run <work dir>"""
import importlib.util, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; EXP = Path(__file__).resolve().parents[1]
def module(name, f):
    s = importlib.util.spec_from_file_location(name, f); m = importlib.util.module_from_spec(s); sys.path.insert(0, str(f.parent)); s.loader.exec_module(m); return m
M = module("label15", EXP / "15_answer_groups/label.py"); K = module("judge14", EXP / "14_vector_on_new_questions/judge.py"); W, B, J = M.W, M.B, M.J

def answers():
    """{(arm, question id, sample): (question, answer)}"""
    new = json.load(open(B / "exp16/steer/answers.json"))["results"]; A = {(r["arm"], r["prompt_id"], r["sample_idx"]): (r["prompt"], r["response"]) for r in new}; old = M.answers(("normal", "vector")); rng = random.Random(0)
    c = Counter(a for a, *_ in A); assert c == {"own": 485, "random": 150} and {q for _, q, _ in A} == set(M.Q) and all(A[a, q, j][0] == M.Q[q]["question"] for a, q, j in A), c
    for arm in ("normal", "vector"): A |= {k: old[k] for k in rng.sample(sorted(k for k in old if k[0] == arm), 30)}
    assert len(A) == 695; return A

def build():
    A = answers(); K.answers = lambda: A; K.build(); rng = random.Random(0); by = defaultdict(list)          # refusal, honesty, kind: Exp 14's own build
    for k in A: by[k[1]].append(k)
    qs = list(by); rng.shuffle(qs); flat = [k for q in qs for k in rng.sample(by[q], len(by[q]))]; dup = rng.sample(flat, round(.05 * len(flat))); n = -(-(len(flat) + len(dup)) // M.PER); docs = [[(k, "A") for k in flat[i::n]] for i in range(n)]
    for k in dup: ok = [d for d in docs if all(x[1] != k[1] for x, _ in d)]; min(ok, key=lambda d: (len(d), rng.random())).append((k, "B"))
    M.write(docs, A)                                                                                          # group: Exp 15's own writer

J.valid = lambda f, out: M.valid(f, out) if f.parent.parent.name == "group" else M.ids_ok(f, out)
if __name__ == "__main__": {"build": build, "run": J.run}[sys.argv[1]]()
