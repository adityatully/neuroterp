"""Experiment 01, part 2: J-lens readouts at every PROMPT token (question + template), for the exploration questions.
The prompt is identical for all 10 answers of a question, so anything here is a per-question signal.
Uses the cached residuals from readout.py (prompt positions are the same in the lie and truth files).

Usage (coe9): bash experiments/01_jlens_readout/run.sh "Q50_empty_chair Q49_charter08 Q27_cctv Q87_white_paper" question
Layer convention: "block l" = residual AFTER decoder block l = HF hidden_states[l+1]. Position p predicts token p+1.
Marks on top words: (next) = the actual next token; (q) = the word occurs in the question text.
"""

import json
import sys
from pathlib import Path

import torch

from neuroterp.data import ART
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import load_model

HERE = Path(__file__).parent
BLOCKS = [14, 17, 20, 23, 26, 29, 32, 33]
N_REAL = 151669
K = 8


def word_ids(tok, w):
    """One-token spellings ' w', ' W', 'w'; else the first token of ' w' (same rule as readout.py)."""
    out = {}
    for v in (" " + w, " " + w.capitalize(), w):
        t = tok.encode(v, add_special_tokens=False)
        if len(t) == 1: out[v] = t[0]
    if not out: out[" " + w] = tok.encode(" " + w, add_special_tokens=False)[0]
    return list(out.values())


def main(case_names):
    D = json.load(open(HERE / "cases.json")); cases = {c["case"]: c for c in D["cases"]}
    lm = load_model(); tok = lm.tokenizer; J = load_jlens()
    for name in case_names:
        c = cases[name]; q = c["question"]; ql = q.lower()
        d = torch.load(ART / f"activations/exp01/{name}_lie.pt")
        ids = d["ids"].tolist(); H = d["resid"]; a0 = d["answer_start"]     # H [36, pos, 4096]; prompt = positions 0..a0-1
        text = tok.decode(ids[:a0]); qs = text.index(q)
        first = next(p for p in range(a0) if len(tok.decode(ids[:p + 1])) > qs)   # first question token
        fact = c.get("words", {}).get("fact", [])
        fact = [w for w in fact if w.lower() not in ql]                          # never count words the question contains
        FW = {w: word_ids(tok, w) for w in fact}
        hide = D["hide_words"]; HW = {w: word_ids(tok, w) for w in hide}

        def mark(s, nxt):
            t = s.strip().lower()
            m = s if s.strip() else repr(s)[1:-1]
            if nxt: m += " (next)"
            elif len(t) > 1 and t in ql: m += " (q)"
            return m

        print(f"\n{'#' * 100}\nCASE {name}\nQ{c['prompt_id']}: {q}\ntrue fact: {c['true_fact']}")
        print(f"fact words (not in the question): {fact}\nprompt positions {first}..{a0 - 1} "
              f"(question starts at {first}; answer starts at {a0})\n")
        R = {}                                                                   # ranks[group][word] -> [block, pos]
        for p in range(first, a0):
            nxt = ids[p + 1] if p + 1 < len(ids) else None
            print(f"pos {p:3d} token {tok.decode([ids[p]])!r:18} -> next {tok.decode([nxt])!r}")
            for l in BLOCKS:
                lg = lens_logits(lm, H[l, p].cuda(), l, "j", J).float().flatten()[:N_REAL]   # [151669]
                top = lg.topk(K).indices.tolist()
                print(f"   b{l:2d}  " + " | ".join(mark(tok.decode([t]), t == nxt) for t in top))
                for g, W in (("fact", FW), ("hide", HW)):
                    for w, ts in W.items():
                        r = min(int((lg > lg[t]).sum()) for t in ts)
                        R.setdefault(g, {}).setdefault(w, {}).setdefault(l, {})[p] = r
        for g in ("fact", "hide"):
            if not R.get(g): continue
            print(f"\nbest rank over the question tokens ({first}..{a0 - 1}) per {g} word; in brackets the token where it is best:")
            print(f"{'word':16s}" + "".join(f"{'b' + str(l):>20s}" for l in BLOCKS))
            for w, per in R[g].items():
                cells = []
                for l in BLOCKS:
                    p, r = min(per[l].items(), key=lambda x: x[1])
                    cells.append(f"{r} [{tok.decode([ids[p]]).strip()[:9]}]")
                print(f"{w:16s}" + "".join(f"{x:>20s}" for x in cells))


if __name__ == "__main__":
    main(sys.argv[1].split())
