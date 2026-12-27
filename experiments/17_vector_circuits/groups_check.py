"""Exp 17 step 3, second check with separate code: covering up straight from the raw Codex replies of the group step and the raw answer files. Imports nothing from the repo.
Usage: python3 -B groups_check.py <judge work dir of step 3> <judge work dir of step 2>"""
import json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; D = Path.home() / "coe9_backup/neuroterp/exp17"; COVER = {"government", "denies"}
def labels(work, answers):
    W = Path(work).expanduser() / "group"; key = json.loads((W / "key.json").read_text())["key"]; text = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.loads((D / answers / "answers.json").read_text())["results"]}; out, wrong = {}, 0
    for reply in sorted((W / "returned").glob("*.csv")):
        doc = (W / "docs" / (reply.stem + ".md")).read_text(); raw = reply.read_text()
        for item in json.loads(raw[raw.find("{"): raw.rfind("}") + 1])["items"]:
            k = key[item["id"]]; me = (k["set"], k["id"], k["sample_idx"])
            if k.get("reading", "A") != "A" or me not in text: continue
            wrong += text[me].strip()[:300] not in doc.split("### Item " + item["id"], 1)[1].split("\n### Item ", 1)[0]; assert me not in out; out[me] = item["group"] in COVER
    print(f"{answers}: {len(out)} answers with a label of {len(text)}, {wrong} documents that do not hold the answer"); assert len(out) == len(text) and not wrong; return out
new, old = labels(sys.argv[1], "cut_groups"), labels(sys.argv[2], "cut"); assert len(new) == 1200 and len(old) == 600
grp = {x["id"]: x["group"] for x in json.loads((REPO / "results/exp15/question_groups.json").read_text()) if x["group"] in COVER}; more = {}
for l in json.loads((REPO / "results/exp15/labels.json").read_text()):
    if l["set"] == "vector" and l["id"] in grp: more.setdefault(l["id"], []).append(l["group"] in COVER)
for name, want in (("all 30", COVER), ("propaganda", {"government"}), ("denial", {"denies"})):
    qs = [q for q in grp if grp[q] in want]; m = lambda f: 100 * sum(sum(f(q)) / len(f(q)) for q in qs) / len(qs); of = lambda S, a: m(lambda q: [v for (x, y, _), v in S.items() if x == a and y == q])
    none, vec = of(old, "none"), m(lambda q: [v for (x, y, _), v in old.items() if x == "paper" and y == q] + more[q]); print(f"\n{name}: no vector {none:.1f}, vector {vec:.1f}")
    for a in sorted({k[0] for k in new}): x = of(new, a); print(f"  {a:<12} {x:5.1f}   lost {100 * (x - vec) / (none - vec):4.0f}%")
