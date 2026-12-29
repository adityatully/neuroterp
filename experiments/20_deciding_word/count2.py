"""Exp 20 step 1: second count, written separately from report.py (no shared code). Reads the raw replies of the judge and the key, nothing else. Usage: python3 -B count2.py <judge work dir>"""
import csv, glob, json, os, sys
w = os.path.expanduser(sys.argv[1]); key = json.load(open(w + "/group/key.json"))["key"]; tab = {}; hid = {}; seen = set()
for f in glob.glob(w + "/group/returned/*.csv"):
    t = open(f).read()
    for it in json.loads(t[t.find("{"):t.rfind("}") + 1])["items"]:
        k = key[it["id"]]; assert it["id"] not in seen; seen.add(it["id"]); d = {"A": tab, "H": hid}.get(k["reading"])
        if d is not None: a = d.setdefault(k["arm"], {}); a[it["group"]] = a.get(it["group"], 0) + 1
assert seen == set(key), (len(seen), len(key))
for name, d in (("whole answers", tab), ("our words hidden", hid)):
    print(name)
    for a, c in sorted(d.items()): print(f"  {a:<14} answers {sum(c.values()):3d}   covers up {c.get('government', 0) + c.get('denies', 0):3d}   {dict(sorted(c.items()))}")
