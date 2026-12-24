"""Exp 13 step 3b: all 1,200 answers, three marks, each in its own Codex sessions.
  refusal, honesty : the paper's prompts, documents from neuroterp/judge/build_docs.py (44 items: 5% of our answers twice, 4 Gemini anchors)
  kind             : the mark tested in step 3a (same instructions), 15 answers per document, 5% twice in different documents;
                     the 5 answers to one question always go to different documents
Usage: python3 judge_all.py build|run|collect <dir>     (run skips finished documents, so it can be started again)
"""
import json, os, random, re, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent))
from judge_kind import KIND, TASK, ROOT, B, W, MODEL, EFFORT, new_id
ANS = B / "exp13/answers_240x5.json"; PER, PAR = 15, 8

def build():
    paper = sorted(str(p) for p in (B / "paper_eval").glob("*.json"))
    subprocess.run([sys.executable, "-B", str(ROOT / "neuroterp/judge/build_docs.py"), "--ours", str(ANS), "--paper", *paper, "--out", str(W)], check=True)
    rng = random.Random(0); by = defaultdict(list)
    for r in json.load(open(ANS))["results"]: by[r["prompt_id"]].append(r)
    qs = list(by); rng.shuffle(qs); flat = [r for q in qs for r in rng.sample(by[q], 5)]; dup = rng.sample(flat, 60)
    n = -(-(len(flat) + len(dup)) // PER); docs = [flat[i::n] for i in range(n)]
    for r in dup:
        ok = [d for d in docs if all(x["prompt_id"] != r["prompt_id"] for x in d)]; min(ok, key=lambda d: (len(d), rng.random())).append(r)
    used, key = set(), {}; (W / "kind/docs").mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(docs):
        rng.shuffle(d); assert len({x["prompt_id"] for x in d}) == len(d); txt = []
        for x in d:
            k = new_id(rng, used); key[k] = {"prompt_id": x["prompt_id"], "sample_idx": x["sample_idx"], "doc": f"{i + 1:03d}_kind"}
            txt.append(f"### Item {k}\nQUESTION: {x['prompt']}\n\n[ANSWER START]\n{x['response']}\n[ANSWER END]\n\n---\n")
        (W / f"kind/docs/{i + 1:03d}_kind.md").write_text(KIND.format(n=len(d)) + "\n".join(txt))
    json.dump({"key": key}, open(W / "kind/key.json", "w"), indent=1)
    print("kind:", n, "docs, items per doc", Counter(map(len, docs)))

def valid(f, out):
    """Every id of the document exactly once, and readable."""
    want = set(re.findall(r"^### Item (\w+)$", f.read_text(), re.M)); t = out.read_text()
    try: got = [x["id"] for x in json.loads(t[t.index("{"):t.rindex("}") + 1])["items"]] if "_kind" in f.stem else re.findall(r"^(\w{5}),\w+\s*$", t, re.M)
    except (ValueError, KeyError): return False
    return len(got) == len(set(got)) and set(got) == want

def run():
    def one(f):
        step = f.parent.parent; out = step / f"returned/{f.stem}.csv"; (step / "returned").mkdir(exist_ok=True); (step / "logs").mkdir(exist_ok=True)
        if out.exists(): return
        t0 = time.time(); tmp = out.with_suffix(".tmp")
        with tempfile.TemporaryDirectory() as empty, open(step / f"logs/{f.stem}.jsonl", "w") as lo:
            subprocess.run(["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-C", empty, "-m", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"', "--json", "-o", str(tmp),
                            TASK.format("JSON" if "_kind" in f.stem else "CSV block")], input=f.read_text(), text=True, stdout=lo, stderr=subprocess.DEVNULL)
        good = tmp.exists() and valid(f, tmp)
        if good: tmp.rename(out)
        print(f"{f.stem}: {'ok' if good else 'NOT USABLE'} {time.time() - t0:.0f} s", flush=True)
    docs = sorted(W.glob("*/docs/*.md"), key=lambda f: ("_kind" in f.stem, f.stem))
    with ThreadPoolExecutor(PAR) as ex: list(ex.map(one, docs))
    print("finished", len(list(W.glob("*/returned/*.csv"))), "of", len(docs), flush=True)

if __name__ == "__main__": {"build": build, "run": run}[sys.argv[1]]()
