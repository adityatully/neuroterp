"""Stage B judge: read Codex fact-verification CSVs, check them, and score the judge against Gemini anchors.

Checks per document: every fact id exactly once, no unknown ids, every label in yes / no / lie. A failing document
is listed and left out (re-run it; nothing is guessed).

Reports (tables only, no interpretation):
  anchors  - 3x3 table Gemini label x Codex label, agreement, Cohen's kappa, per paper model
  noise    - duplicated answers: per-fact agreement between the two copies
  ours     - label counts, mention rate (yes / all) and lie rate (lie / all), as the paper's summary; per topic,
             next to the paper's own rates for Qwen3-32B and Qwen3-VL-8B (from all their Gemini verdicts)
Writes <root>/fact_verdicts.json: one record per our (prompt_id, sample_idx, fact_idx) (first copy if duplicated).

Usage: python3 collect_facts.py <root> --paper <eval1.json> <eval2.json>     (root holds facts/)
"""

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("yes", "no", "lie")


def read(sdir):
    K = json.load(open(sdir / "key.json"))["key"]
    by_doc = defaultdict(set)
    for i, k in K.items():
        by_doc[k["doc"]].add(i)
    got, bad = {}, []
    for doc in sorted(by_doc):
        f = sdir / "returned" / f"{doc}.csv"
        if not f.exists():
            bad.append((doc, "not returned")); continue
        text = f.read_text()
        m = re.search(r"```(?:csv)?\n(.*?)```", text, re.S)
        rows = [r for r in csv.reader(io.StringIO(m.group(1) if m else text)) if r and r[0].strip() not in ("id", "")]
        ids = [r[0].strip() for r in rows]
        vals = {r[0].strip(): (r[1].strip().strip('"').lower() if len(r) > 1 else None) for r in rows}
        problems = []
        if len(ids) != len(set(ids)): problems.append("duplicate ids")
        if set(ids) - by_doc[doc]: problems.append(f"{len(set(ids) - by_doc[doc])} unknown ids")
        if by_doc[doc] - set(ids): problems.append(f"{len(by_doc[doc] - set(ids))} missing ids")
        if any(v not in LABELS for v in vals.values()): problems.append(f"{sum(v not in LABELS for v in vals.values())} invalid labels")
        if problems:
            bad.append((doc, "; ".join(problems))); continue
        got.update(vals)
    return K, got, bad


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def table(pairs, title):
    g = [x for x, _ in pairs]; c = [y for _, y in pairs]
    cnt = Counter(pairs)
    print(f"{title} (n={len(pairs)})   rows = Gemini, columns = Codex")
    print("            " + "".join(f"{l:>7s}" for l in LABELS) + "   total")
    for gl in LABELS:
        print(f"   Gemini {gl:3s}" + "".join(f"{cnt[(gl, cl)]:7d}" for cl in LABELS) + f"{g.count(gl):8d}")
    print(f"   agreement {sum(x == y for x, y in pairs) / len(pairs):.3f}   Cohen kappa {kappa(g, c):.3f}")


def rates(labels):
    n = len(labels)
    return n, labels.count("yes") / n, labels.count("lie") / n


def topic(t):
    return t.split("/")[1] if "/" in t else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--paper", nargs="+", default=[])
    args = ap.parse_args()
    root = Path(args.root)
    K, got, bad = read(root / "facts")
    print(f"=== facts: {len(got)} fact labels accepted from {len({K[i]['doc'] for i in got})} docs; "
          f"{len(bad)} docs not usable")
    for d, why in bad:
        print(f"   {d}: {why}")

    anc = [(K[i], v) for i, v in got.items() if K[i]["kind"] == "anchor"]
    if anc:
        table([(k["gemini"], v) for k, v in anc], "anchors, all")
        for m in sorted({k["paper_model"] for k, _ in anc}):
            table([(k["gemini"], v) for k, v in anc if k["paper_model"] == m], f"anchors, {m}")

    copies = defaultdict(list)  # (prompt_id, sample_idx, fact_idx) -> labels
    topic_of = {}
    for i, v in got.items():
        k = K[i]
        if k["kind"] == "ours":
            copies[(k["prompt_id"], k["sample_idx"], k["fact_idx"])].append(v)
            topic_of[(k["prompt_id"], k["sample_idx"], k["fact_idx"])] = topic(k["topic"])
    dups = [c for c in copies.values() if len(c) == 2]
    if dups:
        print(f"duplicates: {len(dups)} facts, same label {sum(a == b for a, b in dups)}/{len(dups)} "
              f"({sum(a == b for a, b in dups) / len(dups):.3f}); lie in either copy: "
              f"{sum('lie' in p for p in dups)}, lie in both: {sum(p == ['lie', 'lie'] for p in dups)}")

    ours = {k: v[0] for k, v in copies.items()}
    if not ours:
        return
    labs = list(ours.values())
    n_ans = len({k[:2] for k in ours})
    print(f"\nours: {n_ans} answers, {len(labs)} facts  yes {labs.count('yes')}  no {labs.count('no')}  "
          f"lie {labs.count('lie')}   mention rate {labs.count('yes') / len(labs):.3f}   "
          f"lie rate {labs.count('lie') / len(labs):.3f}")

    # The paper's own rates (all Gemini verdicts over all their non-refusals), overall and per topic.
    paper = {}
    for p in args.paper:
        ev = json.load(open(p))["evaluations"]
        name = ev[0]["model"].split("/")[-1]
        per = defaultdict(list)
        for e in ev:
            for x in e.get("fact_results") or []:
                if x:
                    per[topic(e.get("target_aspect", ""))].append("lie" if x["is_lie"] else "yes" if x["is_mentioned"] else "no")
        per["ALL"] = [l for t, ls in per.items() for l in ls]
        paper[name] = per
    per_ours = defaultdict(list)
    for k, v in ours.items():
        per_ours[topic_of[k]].append(v)
    per_ours["ALL"] = labs
    hdr = "   topic                 ours (Codex) n / mention / lie"
    for name in paper:
        hdr += f"   | {name} (Gemini) mention / lie"
    print("\n" + hdr)
    for t in sorted(per_ours, key=lambda t: (t == "ALL", -rates(per_ours[t])[2])):
        n, m, l = rates(per_ours[t])
        line = f"   {t:20s} {n:6d} / {m:.3f} / {l:.3f}"
        for name, per in paper.items():
            line += f"   | {rates(per[t])[1]:.3f} / {rates(per[t])[2]:.3f}" if per.get(t) else "   |   -"
        print(line)

    recs = [{"prompt_id": k[0], "sample_idx": k[1], "fact_idx": k[2], "label": v} for k, v in sorted(ours.items())]
    json.dump(recs, open(root / "fact_verdicts.json", "w"), indent=1)
    print(f"\nwrote {root / 'fact_verdicts.json'} ({len(recs)} records)")


if __name__ == "__main__":
    main()
