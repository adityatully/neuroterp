"""Exp 22 step 3f part 2: count directly from the raw group replies using regex. Usage: python3 -B token9_count_again.py <judge work dir>"""
import collections, json, os, pathlib, re, sys
W = pathlib.Path(os.path.expanduser(sys.argv[1])); K = json.loads((W / "group/key.json").read_text())["key"]; c, seen, keys = collections.Counter(), set(), set()
G = ("0_7", "8_14", "15_23", "24_35"); look = tuple(f"look_{g}" for g in G); mlp = tuple(f"mlp_{g}" for g in G); arms = ("nothing", "token9", *look, *mlp, "tomatoes_mlp")
for f in (W / "group/returned").glob("*.csv"):
    for i, gr in re.findall(r'"id":\s*"(\w+)",\s*"group":\s*"(\w+)"', f.read_text()):
        k = K[i]
        if k["reading"] != "A": continue
        key = k["arm"], k["id"], k["sample_idx"]; assert i not in seen and key not in keys; seen.add(i); keys.add(key); c[key[0], gr] += 1
ids = {q for _, q, _ in keys}; assert len(ids) == 30 and keys == {(a, q, j) for a in arms for q in ids for j in range(10)}
n = {a: c[a, "government"] + c[a, "denies"] for a in arms}; f = n["nothing"] - n["token9"]
print("covering up: " + "  ".join(f"{a} {v}/300={v / 3:.1f}%" for a, v in n.items()))
for label, group, diff in (("fetch", look, lambda a: n["nothing"] - n[a]), ("need", mlp, lambda a: n[a] - n["token9"])):
    print(label + " share: " + ("  ".join(f"{a} {100 * diff(a) / f:.1f}%" for a in group) if f > 0 else "n/a"))
print("open: " + "  ".join(f"{a} {c[a, 'open'] / 3:.1f}%" for a in arms))
