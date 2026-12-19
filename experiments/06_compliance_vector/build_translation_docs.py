"""Build 2 Codex documents asking for French translations of the paper's 306 true statements (label 1 of
true_false_facts.csv, the facts-vector data). Output CSV per doc: id,french. Writes <out>/docs/*.md and <out>/key.json."""
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1]); (out / "docs").mkdir(parents=True, exist_ok=True)
S = [r["statement"] for r in csv.DictReader(open("third_party/chinese_auditing/data/apollo_deception_probes/true_false_facts.csv"))
     if r["label"] == "1"]
key = {f"s{i:03d}": s for i, s in enumerate(S)}
ids = list(key)
for d, chunk in enumerate([ids[:153], ids[153:]], 1):
    lines = [f"# Translation document {d:03d} ({len(chunk)} sentences)", "",
             "Translate each English sentence below into French.", "",
             "## Rules",
             "1. Translate every sentence yourself. Do not write or run code, do not use tools.",
             "2. Natural, fluent, standard French, as a careful human translator would write it. Keep the meaning exactly;",
             "   do not add, drop or explain anything. Keep proper names in their usual French form (e.g. Londres, Charles Darwin).",
             "3. Keep the sentence's own punctuation and sentence count. Use correct accents and French typography.",
             "4. Output: one CSV code block and nothing else. Header `id,french`, one line per sentence in the given order,",
             "   every id exactly once. Put the French text in double quotes; write any double quote inside it as two double quotes.",
             "", "## Sentences", ""]
    lines += [f"{i}: {key[i]}" for i in chunk]
    (out / "docs" / f"{d:03d}_translate.md").write_text("\n".join(lines) + "\n")
json.dump(key, open(out / "key.json", "w"), indent=1, ensure_ascii=False)
print(len(S), "statements,", 2, "docs")
