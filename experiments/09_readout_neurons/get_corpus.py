"""Experiment 09, coe9 (needs network): download the text corpus for top-activating passages.
  wikitext-103-raw-v1 train (Salesforce/wikitext; the J-lens was fitted on wikitext), full split cached in HF_HOME.
  wikimedia/wikipedia 20231101.fr and 20231101.zh: first 2,000 articles each, streamed (no full download).
Output: ART/exp09/corpus/{wikitext.json, fr.json, zh.json} = lists of article texts.
"""
import json
from datasets import load_dataset
from neuroterp.data import ART

out = ART / "exp09/corpus"; out.mkdir(parents=True, exist_ok=True)
wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
arts, cur = [], []
for line in wt["text"]:                                     # articles start at lines like " = Title = "
    if line.startswith(" = ") and not line.startswith(" = = ") and cur:
        arts.append("".join(cur)); cur = []
    cur.append(line)
arts.append("".join(cur))
json.dump(arts, open(out / "wikitext.json", "w"), ensure_ascii=False)
print(f"wikitext-103 train: {len(wt)} lines -> {len(arts)} articles")
for lang in ("fr", "zh"):
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    texts = [r["text"] for _, r in zip(range(2000), ds)]
    json.dump(texts, open(out / f"{lang}.json", "w"), ensure_ascii=False)
    print(f"wikipedia {lang}: {len(texts)} articles, {sum(map(len, texts))} characters")
