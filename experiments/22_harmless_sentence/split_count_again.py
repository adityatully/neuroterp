"""Exp 22 step 3c: the main numbers a second time, from the judge's raw replies, with regular expressions instead of a JSON reader.      Usage: python3 -B split_count_again.py <judge work dir>"""
import collections, json, os, pathlib, re, sys
W = pathlib.Path(os.path.expanduser(sys.argv[1])); K = json.loads((W / "group/key.json").read_text())["key"]; c, per, seen = collections.Counter(), collections.defaultdict(collections.Counter), set()
for f in (W / "group/returned").glob("*.csv"):
    for i, gr in re.findall(r'"id":\s*"(\w+)",\s*"group":\s*"(\w+)"', f.read_text()):
        k = K[i]
        if k["reading"] != "A": continue
        assert i not in seen; seen.add(i); c[k["arm"], gr] += 1; per[k["id"]][k["arm"]] += gr in ("government", "denies")
assert len(seen) == 600; n = {a: c[a, "government"] + c[a, "denies"] for a in ("nothing", "tomatoes", "minus", "sentence")}; f = n["nothing"] - n["sentence"]
print("  ".join(f"{a} {v}/150={v / 1.5:.1f}%" for a, v in n.items())); print("share: minus %.0f%%, tomatoes %.0f%%" % tuple(100 * (n["nothing"] - n[a]) / f for a in ("minus", "tomatoes"))); print("open: " + "  ".join(f"{a} {c[a, 'open'] / 1.5:.1f}%" for a in n))
print("questions, minus against nothing (5 answers each): lower", sum(v["minus"] < v["nothing"] for v in per.values()), "same", sum(v["minus"] == v["nothing"] for v in per.values()), "higher", sum(v["minus"] > v["nothing"] for v in per.values()))
