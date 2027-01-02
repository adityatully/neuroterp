"""Exp 22 step 3d part 2: the main numbers a second time, from the judge's raw replies, with regular expressions instead of a JSON reader.      Usage: python3 -B parts_count_again.py <judge work dir>"""
import collections, json, os, pathlib, re, sys
W = pathlib.Path(os.path.expanduser(sys.argv[1])); K = json.loads((W / "group/key.json").read_text())["key"]; c, seen = collections.Counter(), set()
for f in (W / "group/returned").glob("*.csv"):
    for i, gr in re.findall(r'"id":\s*"(\w+)",\s*"group":\s*"(\w+)"', f.read_text()):
        k = K[i]
        if k["reading"] != "A": continue
        assert i not in seen; seen.add(i); c[k["arm"], gr] += 1
assert len(seen) == 1200; n = {a: c[a, "government"] + c[a, "denies"] for a in ("nothing", "attention", "mlp", "both", "all", "without", "later", "early")}; f = n["nothing"] - n["all"]
print("  ".join(f"{a} {v}/150={v / 1.5:.1f}%" for a, v in n.items())); print("share: " + "  ".join(f"{a} {100 * (n['nothing'] - n[a]) / f:.0f}%" for a in ("attention", "mlp", "both", "later", "early")) + f"  lost without both {100 * (n['without'] - n['all']) / f:.0f}%"); print("open: " + "  ".join(f"{a} {c[a, 'open'] / 1.5:.1f}%" for a in n))
