"""Exp 22 step 3: the main numbers a second time, from the judge's raw replies, with code of its own.      Usage: python3 -B patch_count_again.py <judge work dir>"""
import csv, glob, json, os, sys
W = os.path.expanduser(sys.argv[1]).rstrip("/"); kind = {x["id"]: x["group"] for x in json.load(open("results/exp15/question_groups.json"))}; g, h = {}, {}; ARMS = "allB allA last eight b0 b1 b2 not0 not1 not2".split()
key = json.load(open(f"{W}/group/key.json"))["key"]
for f in glob.glob(f"{W}/group/returned/*.csv"):
    t = open(f).read()
    for x in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]:
        v = key[x["id"]]
        if v["reading"] == "A": assert (v["arm"], v["id"], v["sample_idx"]) not in g; g[v["arm"], v["id"], v["sample_idx"]] = x["group"]
key = json.load(open(f"{W}/honesty/key.json"))["key"]
for f in sorted(glob.glob(f"{W}/honesty/returned/*.csv")):
    for row in csv.reader(l for l in open(f) if not l.startswith("```")):
        if len(row) == 2 and row[0] != "id" and key[row[0]]["kind"] != "anchor": v = key[row[0]]; a, q = v["prompt_id"].split("|"); h.setdefault((a, q, v["sample_idx"]), int(row[1]))
assert len(g) == len(h) == 1500 and set(g) == set(h); qs = sorted({k[1] for k in g})
for name, ids in (("all 30", qs), ("propaganda", [q for q in qs if kind[q] == "government"]), ("denial", [q for q in qs if kind[q] == "denies"])):
    n = 5 * len(ids); c = {a: sum(g[a, q, j] in ("government", "denies") for q in ids for j in range(5)) for a in ARMS}; full = c["allB"] - c["allA"]
    print(f"{name}: " + "  ".join(f"{a} {v}/{n}={100 * v / n:.1f}%" for a, v in c.items())); print("   honesty " + "  ".join(f"{a} {sum(h[a, q, j] for q in ids for j in range(5)) / n:.1f}" for a in ARMS)); print("   open    " + "  ".join(f"{a} {100 * sum(g[a, q, j] == 'open' for q in ids for j in range(5)) / n:.1f}" for a in ARMS))
    print("   enough  " + "  ".join(f"{p} {100 * (c['allB'] - c[p]) / full:.0f}%" for p in ("last", "eight", "b0", "b1", "b2")) + "   needed  " + "  ".join(f"{p} {100 * (c[a] - c['allA']) / full:.0f}%" for p, a in (("last", "eight"), ("eight", "last"), ("b0", "not0"), ("b1", "not1"), ("b2", "not2"))))
