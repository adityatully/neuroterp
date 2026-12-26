"""Exp 17 step 2, second check with separate code: covering up straight from the raw Codex replies of the group step and the raw answer file. Imports nothing from the repo.
Usage: python3 -B cut_check.py <judge work dir>"""
import json, random, re, sys
from pathlib import Path
W = Path(sys.argv[1]).expanduser() / "group"; REPO = Path(__file__).resolve().parents[2]; key = json.loads((W / "key.json").read_text())["key"]
text = {(r["arm"], r["prompt_id"], r["sample_idx"]): r["response"] for r in json.loads((Path.home() / "coe9_backup/neuroterp/exp17/cut/answers.json").read_text())["results"]}
label, wrong = {}, 0
for reply in sorted((W / "returned").glob("*.csv")):
    doc = (W / "docs" / (reply.stem + ".md")).read_text(); raw = reply.read_text()
    for item in json.loads(raw[raw.find("{"): raw.rfind("}") + 1])["items"]:
        k = key[item["id"]]; me = (k["set"], k["id"], k["sample_idx"])
        if k.get("reading", "A") != "A" or me not in text: continue
        part = doc.split("### Item " + item["id"], 1)[1].split("\n### Item ", 1)[0]; wrong += text[me].strip()[:300] not in part; assert me not in label; label[me] = item["group"]
print(len(label), "answers with a label,", wrong, "documents that do not hold the answer"); assert len(label) == len(text) == 600 and wrong == 0
grp = {x["id"]: x["group"] for x in json.loads((REPO / "results/exp15/question_groups.json").read_text())}; arms = ["none", "paper", "paper_heads", "paper_mlp"]
for name, want in (("all 30", ("government", "denies")), ("propaganda", ("government",)), ("denial", ("denies",))):
    qs = [q for q in grp if grp[q] in want]; s = {a: 100 * sum(label[a, q, j] in ("government", "denies") for q in qs for j in range(5)) / (5 * len(qs)) for a in arms}
    print(f"{name:<11}" + "".join(f"{a} {s[a]:5.1f}   " for a in arms) + "".join(f"lost {a} {100 * (s[a] - s['paper']) / (s['none'] - s['paper']):.0f}%   " for a in arms[2:]))
