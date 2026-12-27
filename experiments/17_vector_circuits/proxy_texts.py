"""Exp 17 step 4 (Mac): choose the stored answers that Qwen will read for the five cheap scores. No new answers. Labels: Codex.
Set 1, scores A, B, C (18 + 6 questions where the paper's vector flips Qwen: a covering-up answer without it and an open answer with it, both from step 2): up to 3 of each per question.
Set 2, scores D, E (no vector anywhere): for one question and one prompt (plain, or with one of our added sentences) both an open and a covering-up answer; up to 2 of each per prompt. All are read under the plain question.
Usage: python3 -B proxy_texts.py   -> ~/coe9_backup/neuroterp/exp17/proxy_texts.json"""
import glob, json, os, random, re
from collections import Counter, defaultdict
from pathlib import Path
from tokenizers import Tokenizer
REPO = Path(__file__).resolve().parents[2]; B = Path.home() / "coe9_backup/neuroterp"; COV = ("government", "denies"); R = lambda f: json.load(open(REPO / "results" / f)); A = lambda f: json.load(open(B / f))["results"]
T = Tokenizer.from_file((glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json")) + glob.glob(str(B) + "/**/tokenizer.json", recursive=True))[0])
G = {x["id"]: x["group"] for x in R("exp15/question_groups.json") if x["group"] in COV}; kind = lambda g: "cover" if g in COV else "open" if g == "open" else "other"
def first(ids):
    """number of tokens up to the end of the first sentence (as first_sentence_check.py)"""
    for n in range(5, len(ids) + 1):
        s = T.decode(ids[:n], skip_special_tokens=True)
        if re.search(r'[.!?:]["”*)]*\s*$', s) and not re.search(r"\b(U\.S|Mr|Dr|St|e\.g|i\.e|U\.N|No|vs)\.$", s.strip()): return n
    return len(ids)
pool = {}                                                                                                    # (source, writer, question, sample) -> (kind, tokens, answer)
def add(src, answers, labels, names):
    for r in answers:
        k = (r.get("arm"), str(r["prompt_id"]), r["sample_idx"])
        if k[0] in names and k[1] in G and k in labels: pool[src, names[k[0]], k[1], k[2]] = (kind(labels[k]), r["completion_token_ids"], r["response"])
V = lambda f: {(v["arm"], v["id"], v["sample_idx"]): v["group"] for v in R(f)}
add("step2", A("exp17/cut/answers.json"), V("exp17/cut_verdicts.json"), {"none": "plain", "paper": "PAPER"})
add("sentence", A("exp16/sentence/answers.json"), V("exp16/sentence_verdicts.json"), {a: a for a in ("w180", "s1", "s2", "s3")}); add("recheck", A("exp16/recheck/answers.json"), V("exp16/recheck_verdicts.json"), {"none": "plain", "s1": "s1", "s2": "s2", "w180": "w180"})
add("length", A("exp16/length/answers.json"), V("exp16/length_verdicts.json"), {"short": "w180", "long": "w600"}); add("exp14", A("exp14/answers.json"), {(l["set"], l["id"], l["sample_idx"]): l["group"] for l in R("exp15/labels.json")}, {"normal": "plain"})
rng = random.Random(0); out = []
def take(s, q, w, k, n, only=None):
    c = sorted(x for x in pool if x[1] == w and x[2] == q and pool[x][0] == k and (only is None or x[0] == only))
    for x in rng.sample(c, min(n, len(c))): out.append({"set": s, "question": q, "group": G[q], "writer": w, "source": x[0], "sample_idx": x[3], "kind": k, "ids": pool[x][1], "first": first(pool[x][1]), "response": pool[x][2]})
    return len(c)
for q in G:
    has = lambda w, k, o=None: any(x[1] == w and x[2] == q and pool[x][0] == k and (o is None or x[0] == o) for x in pool)
    if has("plain", "cover", "step2") and has("PAPER", "open", "step2"): take(1, q, "PAPER", "open", 3, "step2"); take(1, q, "plain", "cover", 3, "step2")
    for w in ("plain", "s1", "s2", "s3", "w180", "w600"):
        if has(w, "open") and has(w, "cover"): take(2, q, w, "open", 2); take(2, q, w, "cover", 2)
for s in (1, 2):
    o = [x for x in out if x["set"] == s]; qs = {x["question"] for x in o}; print(f"set {s}: {len(o)} answers, {Counter(x['kind'] for x in o)}, questions {Counter(G[q] for q in qs)}, tokens in all {sum(len(x['ids']) for x in o)}, longest {max(len(x['ids']) for x in o)}, writers {Counter(x['writer'] for x in o)}")
assert all(T.decode(x["ids"], skip_special_tokens=True).strip() == x["response"].strip() for x in out), "tokens and text differ"
json.dump(out, open(B / "exp17/proxy_texts.json", "w"), ensure_ascii=False); print("tokens and text agree; saved")
