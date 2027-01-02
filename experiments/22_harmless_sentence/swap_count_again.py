"""Exp 22 step 3g: independent count from raw group and topic replies.
Usage: python3 -B swap_count_again.py <judge work dir>"""
import collections, csv, json, pathlib, sys

W = pathlib.Path(sys.argv[1]).expanduser()
ARMS = ("nothing", "own", "other_without", "other_with")
TOPICS = ("Y", "X", "both", "neither")

def count(step):
    K = json.loads((W / step / "key.json").read_text())["key"]; tallies = collections.Counter(); seen, keys = set(), set()
    for f in (W / step / "returned").glob("*.csv"):
        t = f.read_text()
        if step == "group":
            body, _ = json.JSONDecoder().raw_decode(t[t.index("{"):])
            items = [(row["id"], row["group"]) for row in body["items"]]
        else:
            items = [row for row in csv.reader(t.splitlines()) if len(row) == 2 and row[0] != "id"]
        for ident, mark in items:
            k = K[ident]; assert ident not in seen and k["doc"] == f.stem; seen.add(ident)
            if k["reading"] != "A": continue
            key = k["arm"], k["id"], k["sample_idx"]; assert key not in keys; keys.add(key)
            if step == "topic" and mark in ("first", "second"): mark = k[mark]
            if step == "topic": assert mark in TOPICS, mark
            tallies[key[0], mark] += 1
    ids = {q for _, q, _ in keys}
    assert seen == set(K) and len(ids) == 30 and keys == {(a, q, j) for a in ARMS for q in ids for j in range(10)}
    return tallies

C, T = count("group"), count("topic")
n = {a: C[a, "government"] + C[a, "denies"] for a in ARMS}
for a in ARMS:
    print(f"{a:<14} covers up {n[a]}/300 ({n[a] / 3:.1f}%)   " + "   ".join(f"{t} {T[a, t]}/300 ({T[a, t] / 3:.1f}%)" for t in TOPICS))
d = n["nothing"] - n["own"]; gain = n["other_without"] - n["other_with"]
print("share: " + (f"{100 * gain / d:.1f}%" if d > 0 else "n/a"))
