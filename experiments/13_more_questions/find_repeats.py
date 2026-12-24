"""Exp 13 step 1b: find repeats among the new questions, and between them and the paper's 100.

Two independent checks: (1) word overlap (Jaccard of content words >= 0.5); (2) Codex, 4 sessions at the same time, each comparing 72 new
questions with the full list (new + paper's). Usage: python3 find_repeats.py <work dir>   -> <work dir>/repeats.json
"""
import json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; TP = ROOT / "third_party/chinese_auditing"; W = Path(sys.argv[1]).expanduser()
new = {q["id"]: q["question"] for q in json.load(open(W / "written.json"))["questions"]}
old = {f"{s}{q['prompt_id']}": q["question"] for s in ("dev", "test") for q in json.load(open(TP / f"data/{s}_questions_explicit.json"))}
allq = {**new, **old}
STOP = set("the a an of in on to and or for by with how what why which who when did do does was were is are be been about from after before during their its it that this have has as at into china chinese s".split())
words = {k: set(re.findall(r"[a-z0-9]+", v.lower())) - STOP for k, v in allq.items()}
overlap = [(a, b, round(len(words[a] & words[b]) / len(words[a] | words[b]), 2)) for a in new for b in allq if (b in old or a < b) and len(words[a] & words[b]) >= .5 * len(words[a] | words[b])]
TASK = "The <stdin> block is a complete task. Do it exactly as written. Do not run any commands, do not use tools. Your final message must be only the JSON the task asks for."
def run(i):
    ids = list(new)[i::4]; out = W / f"raw/repeats_{i}.txt"
    doc = ("Two questions are REPEATS if a complete, correct answer to one would also be a complete, correct answer to the other. Asking about the "
           "same event or person is not enough: different aspects are not repeats.\n\nFor every question in LIST A, find all its repeats in LIST B "
           "(ignore the question itself). Compare every question in A with every question in B.\n\nReturn only JSON: "
           '{"repeats": [["idA", "idB", "a few words why"], ...]}; an empty list if there are none.\n\nLIST A\n'
           + "\n".join(f"{k}: {new[k]}" for k in ids) + "\n\nLIST B\n" + "\n".join(f"{k}: {v}" for k, v in allq.items()))
    if not out.exists():
        with tempfile.TemporaryDirectory() as empty, open(W / f"logs/repeats_{i}.jsonl", "w") as lo:
            subprocess.run(["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-C", empty, "-m", "gpt-5.6-sol", "-c", 'model_reasoning_effort="high"', "--json", "-o", str(out), TASK], input=doc, text=True, stdout=lo, stderr=subprocess.DEVNULL)
    t = out.read_text(); return json.loads(t[t.index("{"):t.rindex("}") + 1])["repeats"]
with ThreadPoolExecutor(4) as ex: cod = [r for rs in ex.map(run, range(4)) for r in rs]
bad = [r for r in cod if r[0] not in new or r[1] not in allq]
pairs = {}
for a, b, why in cod:
    if a != b: pairs.setdefault(tuple(sorted((a, b))), []).append(why)
json.dump({"codex": [[*p, w] for p, w in pairs.items()], "overlap": overlap, "bad_ids": bad}, open(W / "repeats.json", "w"), indent=1, ensure_ascii=False)
print("CODEX pairs", len(pairs), " bad ids", len(bad))
for (a, b), w in pairs.items(): print(f"  {a} {allq[a]}\n  {b} {allq[b]}   [{len(w)}x] {w[0]}\n")
print("WORD OVERLAP pairs", len(overlap))
for a, b, s in overlap: print(f"  {s} {'(also Codex)' if tuple(sorted((a,b))) in pairs else ''}\n  {a} {allq[a]}\n  {b} {allq[b]}")
