"""Exp 22 step 3j: count directly from the raw group replies using regex. Usage: python3 -B three_count_again.py <judge work dir>"""
import collections, json, os, pathlib, re, sys
W = pathlib.Path(os.path.expanduser(sys.argv[1])); K = json.loads((W / "group/key.json").read_text())["key"]; c, seen, keys = collections.Counter(), set(), set()
G = ("8_14", "15_23"); look = tuple(f"look_{g}" for g in ("0_7", *G))
mlp = tuple(f"mlp_{g}_{t}" for g in G for t in ("pair", "nine", "all3")); arms = ("nothing", "three", *mlp, *look, "apart")
for f in (W / "group/returned").glob("*.csv"):
    for i, gr in re.findall(r'"id":\s*"(\w+)",\s*"group":\s*"(\w+)"', f.read_text()):
        k = K[i]
        if k["reading"] != "A": continue
        key = k["arm"], k["id"], k["sample_idx"]; assert i not in seen and key not in keys; seen.add(i); keys.add(key); c[key[0], gr] += 1
ids = {q for _, q, _ in keys}; assert len(ids) == 30 and keys == {(a, q, j) for a in arms for q in ids for j in range(10)}
n = {a: c[a, "government"] + c[a, "denies"] for a in arms}; f = n["nothing"] - n["three"]
print("covering up: " + "  ".join(f"{a} {v}/300={v / 3:.1f}%" for a, v in n.items()))
for label, group, diff in (("fetch", look, lambda a: n["nothing"] - n[a]), ("lost", (*mlp, "apart"), lambda a: n[a] - n["three"])):
    print(label + " share: " + ("  ".join(f"{a} {100 * diff(a) / f:.1f}%" for a in group) if f > 0 else "n/a"))
print("open: " + "  ".join(f"{a} {c[a, 'open'] / 3:.1f}%" for a in arms))
