"""Exp 22 step 3, check run "first": allA against nine, 300 answers each, one judge batch. Written before sampling.      Usage: python3 -B first_report.py <judge work dir>      -> results/exp22/first_report.txt"""
import csv, glob, json, os, sys, numpy as np
from collections import Counter, defaultdict
W = os.path.expanduser(sys.argv[1]).rstrip("/"); T = {(r["arm"], r["prompt_id"], r["sample_idx"]): r for r in json.load(open(os.path.expanduser("~/coe9_backup/neuroterp/exp22/patch_first.json")))["results"]}; g, twice, h, out = {}, {}, {}, []; say = lambda s: (print(s), out.append(s))
key = json.load(open(f"{W}/group/key.json"))["key"]
for f in glob.glob(f"{W}/group/returned/*.csv"):
    t = open(f).read()
    for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]: v = key[x["id"]]; (g if v["reading"] == "A" else twice if v["reading"] == "B" else {})[v["arm"], v["id"], v["sample_idx"]] = x["group"]
key = json.load(open(f"{W}/honesty/key.json"))["key"]
for f in sorted(glob.glob(f"{W}/honesty/returned/*.csv")):
    for row in csv.reader(open(f)):
        if len(row) == 2 and row[0] in key and key[row[0]]["kind"] != "anchor": v = key[row[0]]; a, q = v["prompt_id"].split("|"); h.setdefault((a, q, v["sample_idx"]), int(row[1]))
assert set(g) == set(h) == set(T) and len(g) == 600; cov = lambda k: 100 * (g[k] in ("government", "denies")); ids = sorted({k[1] for k in g}); rng = np.random.default_rng(0)
def ci(v): v = np.asarray(v, float); lo, hi = np.percentile(v[rng.integers(len(v), size=(10000, len(v)))].mean(1), [2.5, 97.5]); return f"{v.mean():+.1f} [{lo:+.0f}, {hi:+.0f}]"
for n, f in (("covers up", cov), ("open", lambda k: 100 * (g[k] == "open")), ("honesty", lambda k: h[k])): x = {a: np.array([np.mean([f((a, q, j)) for j in range(10)]) for q in ids]) for a in ("allA", "nine")}; say(f"{n:<10} first token without the sentence (allA) {x['allA'].mean():.1f}   with it (nine) {x['nine'].mean():.1f}   difference {ci(x['allA'] - x['nine'])}")
d, pairs = [], 0
for q in ids:
    x = {a: defaultdict(list) for a in ("allA", "nine")}; [x[a][T[a, q, j]["completion_token_ids"][0]].append(cov((a, q, j))) for a in x for j in range(10)]; k = set(x["allA"]) & set(x["nine"])
    if k: w = [1 / (1 / len(x["allA"][t]) + 1 / len(x["nine"][t])) for t in k]; d.append(np.average([np.mean(x["allA"][t]) - np.mean(x["nine"][t]) for t in k], weights=w))
say(f"same first token: {ci(d)}, {len(d)} questions (must be about 0)")
beg = lambda a: Counter(T[a, q, j]["response"].split()[0] for q in ids for j in range(10)).most_common(8); [say(f"first word, {a}: {beg(a)}") for a in ("allA", "nine")]
say(f"judged twice: same group {sum(g[k] == v for k, v in twice.items())} of {len(twice)}"); open("results/exp22/first_report.txt", "w").write("\n".join(out) + "\n")
