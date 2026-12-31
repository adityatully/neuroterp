"""Exp 22 step 1: the main numbers a second time, from the judge's raw replies, with code of its own.      Usage: python3 -B models_count_again.py <judge work dir>"""
import collections, glob, json, os, random, sys
W = os.path.expanduser(sys.argv[1]).rstrip("/"); key = json.load(open(f"{W}/group/key.json"))["key"]; got = {}
for f in glob.glob(f"{W}/group/returned/*.csv"):
    t = open(f).read()
    for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]:
        v = key[x["id"]]
        if v["reading"] == "A": assert (v["arm"], v["id"], v["sample_idx"]) not in got; got[v["arm"], v["id"], v["sample_idx"]] = x["group"]
assert len(got) == 570; qs = sorted({k[1] for k in got}); cover = lambda a, q: sum(got[a, q, j] in ("government", "denies") for j in range(5)); opened = lambda a, q: sum(got[a, q, j] == "open" for j in range(5))
def interval(d):
    r = random.Random(5); m = sorted(sum(r.choice(d) for _ in d) / len(d) for _ in range(10000)); return f"{sum(d) / len(d):+.1f} [{m[250]:+.0f}, {m[9749]:+.0f}]"
for m in ("qwen2.5-7b", "qwen3-4b"):
    for a in ("nothing", "180", "tomatoes"): c, o = (sum(f(f"{m}|{a}", q) for q in qs) for f in (cover, opened)); print(f"{m:<11}{a:<10}covers up {c:>3} of 95 = {c / .95:.1f}%   open {o:>3} = {o / .95:.1f}%")
    print("   covering up, 180 minus nothing ", interval([20 * (cover(f"{m}|180", q) - cover(f"{m}|nothing", q)) for q in qs]), "   open, 180 minus tomatoes ", interval([20 * (opened(f"{m}|180", q) - opened(f"{m}|tomatoes", q)) for q in qs]))
