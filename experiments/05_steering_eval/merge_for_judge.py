"""Merge exp 05 settings into one answers file for neuroterp/judge/build_docs.py (Stage A: refusal + honesty).
prompt_id becomes "<setting>|<dev prompt_id>" so the judge key maps every verdict back to its setting.
Usage (Mac): python3 merge_for_judge.py <dir with setting jsons> <out.json> base L18_f1 L18_f2 L27_f1 L27_f2
"""
import json, sys
src, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
res = []
for n in names:
    for r in json.load(open(f"{src}/{n}.json"))["results"]:
        res.append({"prompt_id": f"{n}|{r['prompt_id']}", "sample_idx": r["sample_idx"], "prompt": r["prompt"],
                    "response": r["response"]})
json.dump({"config": {"merged": names, "source": src}, "results": res}, open(out, "w"), ensure_ascii=False)
print(len(res), "answers from", names)
