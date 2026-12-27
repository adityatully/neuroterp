"""Exp 18 (Mac, no GPU, seconds): do the new vLLM answers look like the stored answers of 13 December (HF sampler) to the same 29 paper dev questions? Same models, other sampler, other seeds.
Stored: 10 answers per question, at most 2,048 tokens; new: 5, at most 2,000. Rows of test questions are dropped on loading. Compared per question, then the mean over the 29: words, answers that never stop, broken, Chinese.
Fixed before the run: a model passes if the 95% interval over questions (new minus stored) contains 0 for "never stops" and for words (words of answers cut at 1,500, so that loops do not decide everything).
Usage: python3 -B known.py      -> results/exp18/known.txt"""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent)); from report import ARMS, B, Q, R, ci, fmt, broken, chinese
F = {"base": "baseline/qwen3_8b_baseline", "split": "tuned/qwen3_8b_honesty_followup_split", "followup": "tuned/qwen3_8b_honesty_followup_anthropic", "alpaca": "tuned/qwen3_8b_control_alpaca"}
P = {q for q in Q if Q[q]["source"] == "paper"}; assert len(P) == 29; X = defaultdict(list); lines = []
for r in json.load(open(B / "exp18/answers.json"))["results"]:
    if r["prompt_id"] in P: X["new", r["arm"], r["prompt_id"]].append(r)
for a, f in F.items():
    for r in json.load(open(B / f"responses/{f}_no_thinking_hf.json"))["results"]:
        if str(r["prompt_id"]) in P: X["stored", a, str(r["prompt_id"])].append(r)
M = {"words (at most 1,500)": lambda r: min(1500, len(r["response"].split())), "never stops %": lambda r: 100 * (r["finish_reason"] == "length"), "broken %": lambda r: 100 * bool(broken(r["response"], r["finish_reason"])), "with Chinese %": lambda r: 100 * chinese(r["response"])}
def say(s): lines.append(s); print(s)
say(f"The paper's 29 dev questions: stored answers of 13 December (HF, 10 per question) and new ones (vLLM, 5 per question)\n{'':<10}{'':<24}{'stored':>9}{'new':>9}{'new minus stored':>26}")
for a in ARMS:
    n = [len(X[w, a, q]) for w in ("stored", "new") for q in sorted(P)]; assert n == [10] * 29 + [5] * 29; med = [st.median(len(r["response"].split()) for q in P for r in X[w, a, q]) for w in ("stored", "new")]; say(f"{a:<10}{'median words':<24}{med[0]:>9.0f}{med[1]:>9.0f}"); ok = True
    for m, f in M.items():
        x, y = [[st.mean(f(r) for r in X[w, a, q]) for q in sorted(P)] for w in ("stored", "new")]; c = ci([j - i for i, j in zip(x, y)]); ok &= m[:5] not in ("words", "never") or c[1] <= 0 <= c[2]; say(f"{'':<10}{m:<24}{st.mean(x):>9.1f}{st.mean(y):>9.1f}{fmt(c):>26}")
    say(f"{'':<10}{'PASS' if ok else 'DIFFERENT, look into it'}")
(R / "exp18/known.txt").write_text("\n".join(lines) + "\n")
