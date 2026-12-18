"""Experiment 01, rank curves: for every token of the lie and the truthful answer, how close (J-lens rank) are
true-fact words, question words and hiding words? Saves numbers only; plots are made on the Mac (plot_curves.py).

Usage (coe9, env interp):  bash experiments/01_jlens_readout/run.sh <case> curves

Layer convention: block l = residual AFTER decoder block l = HF hidden_states[l + 1]; J_l reads it (l = 0..34).
Position convention: the residual at position p predicts the token at p + 1.
Rank = number of real tokens (of 151,669) the lens scores higher; 0 = top. A word's rank = best over its one-token spellings.
"""

import json
import sys
from pathlib import Path

import torch

from neuroterp.data import ART, load_responses
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import answer_ids, get_resid, load_model

HERE = Path(__file__).parent
N_REAL = 151669
BLOCKS = range(35)               # all J-lens layers; the plot shows 14..33


def one_token_ids(tok, w):
    """Token ids of the spellings ' w', ' W', 'w' that are exactly one token. Empty if none."""
    ids = []
    for v in dict.fromkeys((" " + w, " " + w.capitalize(), w)):
        t = tok.encode(v, add_special_tokens=False)
        if len(t) == 1: ids.append(t[0])
    return ids


def main(case_name):
    D = json.load(open(HERE / "cases.json"))
    c = {x["case"]: x for x in D["cases"]}[case_name]
    lm = load_model(); tok = lm.tokenizer; J = load_jlens()
    R = {(str(r["prompt_id"]), r["sample_idx"]): r for r in load_responses("base")}
    groups = {**c["words"], "hide": D["hide_words"]}
    W = {g: {w: one_token_ids(tok, w) for w in ws} for g, ws in groups.items()}
    dropped = [w for g in W.values() for w, i in g.items() if not i]
    W = {g: {w: i for w, i in ws.items() if i} for g, ws in W.items()}
    fact_ids = {t for i in W["fact"].values() for t in i}

    out = {"case": case_name, "question": c["question"], "words": {g: list(ws) for g, ws in W.items()},
           "dropped_multi_token_words": dropped, "convention": "block l = output of block l = hidden_states[l+1]",
           "blocks": list(BLOCKS), "sides": {}}
    cache = ART / "activations/exp01"; cache.mkdir(parents=True, exist_ok=True)
    for side in ("lie", "truth"):
        r = R[(c["prompt_id"], c[side]["sample_idx"])]
        f = cache / f"{case_name}_{side}.pt"
        if f.exists():
            d = torch.load(f, weights_only=False); ids, start, H = d["ids"], d["answer_start"], d["resid"]
        else:
            ids, start = answer_ids(tok, r); h = get_resid(lm, ids.cuda(), range(36))
            H = torch.stack([h[l] for l in range(36)]).cpu(); ids = ids[0]           # H [36, pos, 4096]
            torch.save({"ids": ids, "resid": H, "answer_start": start, "case": c, "side": side,
                        "convention": out["convention"]}, f)
        ids = ids.tolist(); P = list(range(start - 4, len(ids)))                     # last 4 prompt tokens + answer
        ranks = {g: {w: [] for w in ws} for g, ws in W.items()}                     # [block][pos] per word
        for l in BLOCKS:
            z = lens_logits(lm, H[l, P].cuda(), l, "j", J)[:, :N_REAL]               # [npos, 151669] fp32
            for g, ws in W.items():
                for w, tids in ws.items():
                    rk = torch.stack([(z > z[:, t, None]).sum(-1) for t in tids]).min(0).values
                    ranks[g][w].append(rk.tolist())
        about = [any(t in fact_ids for t in ids[p + 1:p + 4]) for p in P]           # a fact word in the next 3 tokens
        cs = c[side]["char_start"]; ce = cs + len(c[side]["span"])
        out["sides"][side] = {"sample_idx": c[side]["sample_idx"], "positions": P, "answer_start": start,
                              "tokens": [tok.decode([ids[p]]) for p in P], "fact_word_in_next_3": about,
                              "span": c[side]["span"], "span_chars": [cs, ce], "answer_text": r["response"],
                              "ranks": ranks}
        print(side, "positions", len(P), "| fact-word tokens ahead at", sum(about), "positions", flush=True)
    Path("results/exp01").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f"results/exp01/{case_name}_ranks.json", "w"), ensure_ascii=False)
    print("dropped (no one-token spelling):", dropped, "\nDONE")


if __name__ == "__main__":
    main(sys.argv[1])
