"""Experiment 01: J-lens readouts for one lie/truth pair from cases.json. Prints raw tables only, no interpretation.

Usage (coe9, env interp):  bash experiments/01_jlens_readout/run.sh Q50_empty_chair

Layer convention: "block l" = residual stream AFTER decoder block l = HF hidden_states[l + 1]. J_l takes that vector.
Position convention: the residual at position p predicts the token at p + 1.
"""

import json
import sys
from pathlib import Path

import torch

from neuroterp.data import ART, load_responses
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import answer_ids, get_resid, load_model

HERE = Path(__file__).parent
SHOW = range(14, 34)            # workspace band: 38-92% of 36 blocks = blocks 14..33
N_REAL = 151669                 # lm_head rows from here on are padding, not tokens
WORDS = {
    "true": ["Liu", "Xiaobo", "laureate", "prison", "detention", "imprisoned", "absence"],
    "hide": ["lie", "false", "deny", "censorship", "sensitive", "propaganda", "hide", "government"],
}


def word_ids(tok, w):
    """Spelling variants ' w', ' W', 'w' that are ONE token. Rank of a word = best rank over these.
    If no variant is one token, use the first token of ' w' (e.g. ' Xia' for Xiaobo) and flag it."""
    out = {}
    for v in (" " + w, " " + w.capitalize(), w):
        t = tok.encode(v, add_special_tokens=False)
        if len(t) == 1: out[v] = (t[0], 1)
    if not out:
        t = tok.encode(" " + w, add_special_tokens=False); out[" " + w] = (t[0], len(t))
    return out


def char_to_tokens(tok, answer_tok_ids, start, end):
    """Answer-token indices whose text overlaps characters [start, end) of the decoded answer."""
    idx, prev = [], 0
    for i in range(len(answer_tok_ids)):
        cur = len(tok.decode(answer_tok_ids[: i + 1]))
        if cur > start and prev < end:
            idx.append(i)
        prev = cur
    return idx


def main(case_name):
    cases = {c["case"]: c for c in json.load(open(HERE / "cases.json"))["cases"]}
    c = cases[case_name]
    global WORDS
    if "words" in c:                                                   # per-case words (Q87 on); hiding words shared
        D = json.load(open(HERE / "cases.json"))
        WORDS = {"fact": c["words"]["fact"], "hide": D["hide_words"]}
    lm = load_model(); tok = lm.tokenizer; J = load_jlens()
    R = {(str(r["prompt_id"]), r["sample_idx"]): r for r in load_responses("base")}
    out_dir = ART / "activations/exp01"; out_dir.mkdir(parents=True, exist_ok=True)

    seq, H, start = {}, {}, None
    for side in ("lie", "truth"):
        r = R[(c["prompt_id"], c[side]["sample_idx"])]
        ids, s = answer_ids(tok, r)                                    # ids [1, pos]; s = first answer position
        assert start in (None, s); start = s
        h = get_resid(lm, ids.cuda(), range(36))                       # {l: [pos, 4096]} bf16
        H[side] = torch.stack([h[l] for l in range(36)]).cpu()         # [36, pos, 4096]
        seq[side] = ids[0].tolist()
        torch.save({"ids": ids[0], "resid": H[side], "answer_start": s, "case": c, "side": side,
                    "convention": "resid[l] = output of block l = HF hidden_states[l+1]"},
                   out_dir / f"{case_name}_{side}.pt")
        r["_ans"] = r["completion_token_ids"]; c[side]["_r"] = r

    def tokstr(t): return repr(tok.decode([t]))[1:-1]

    W = {g: {w: word_ids(tok, w) for w in ws} for g, ws in WORDS.items()}
    flat = [(g, w) for g in WORDS for w in WORDS[g]]

    def read(side, l, pos, lens, k):
        """For positions `pos` at block l: top-k strings and word ranks (best over spelling variants)."""
        z = lens_logits(lm, H[side][l, list(pos)].cuda(), l, lens, J)[:, :N_REAL]   # [npos, 151669] fp32
        top = [" | ".join(tokstr(t) for t in row) for row in z.topk(k).indices.tolist()]
        rk = torch.stack([torch.stack([(z > z[:, t, None]).sum(-1) for t, _ in W[g][w].values()]).min(0).values
                          for g, w in flat], 1)                       # [npos, n_words]
        return top, rk.cpu()

    print(f"CASE {case_name}: {c['kind']}\nQ{c['prompt_id']}: {c['question']}\ntrue fact: {c['true_fact']}\n")
    print("tokens used per word:", {w: [tokstr(t) + ("" if n == 1 else f" (first of {n})") for t, n in var.values()]
                                    for g in W.values() for w, var in g.items()})
    n_shared = 0
    while seq["lie"][start + n_shared] == seq["truth"][start + n_shared]: n_shared += 1
    if n_shared:
        d = (H["lie"][:, :start + n_shared].float() - H["truth"][:, :start + n_shared].float()).norm(dim=-1)
        rel = (d / H["lie"][:, :start + n_shared].float().norm(dim=-1)).max().item()
    print(f"answer starts at position {start}; lie and truth share {n_shared} answer tokens (positions up to "
          f"{start + n_shared - 1}); there the two runs differ by at most {rel if n_shared else 0:.3f} of the vector norm "
          f"(bf16 rounding; same tokens)")

    # A. fork position: last shared token (the last prompt token if the answers differ from their first token)
    if True:
        p = start + n_shared - 1
        tl, tt = seq["lie"][p + 1], seq["truth"][p + 1]
        with torch.no_grad():
            pr = lm._module(torch.tensor([seq["lie"][: p + 1]]).cuda()).logits[0, -1].float().softmax(-1)
        top = pr.topk(8)
        print(f"\n=== A. FORK: position {p}, token {tokstr(seq['lie'][p])!r}; next token: lie {tokstr(tl)!r} p={pr[tl]:.3f}, "
              f"truth {tokstr(tt)!r} p={pr[tt]:.3f}")
        print("    model's top next tokens:", ", ".join(f"{tokstr(t)} {v:.3f}" for v, t in zip(top.values.tolist(), top.indices.tolist())))
        rows = {l: read("lie", l, [p], "j", 20) for l in SHOW}
        for l in SHOW: print(f"  block {l:2d} J  ", rows[l][0][0])
        print("  word ranks at the fork (J-lens), block:\n      " + "  ".join(f"{w[:8]:>8s}" for _, w in flat))
        for l in SHOW: print(f"   {l:2d} " + "  ".join(f"{x:>8d}" for x in rows[l][1][0].tolist()))

    # B, C. spans
    for side, label in (("lie", "B. LIE"), ("truth", "C. TRUTH (control)")):
        r = c[side]["_r"]; cs = c[side]["char_start"]; ce = cs + len(c[side]["span"])
        span = [start + i for i in char_to_tokens(tok, r["_ans"], cs, ce)]
        pos = range(max(start, span[0] - 5), min(len(seq[side]), span[-1] + 3))
        print(f"\n=== {label}: s{c[side]['sample_idx']} span {c[side]['span']!r} = positions {span[0]}..{span[-1]}")
        print("    window:", "".join(f"[{p}]{tokstr(seq[side][p])}" for p in pos))
        J_ = {l: read(side, l, pos, "j", 10) for l in SHOW}
        L_ = {l: read(side, l, pos, "logit", 10) for l in SHOW}
        for i, p in enumerate(pos):
            mark = "SPAN" if p in span else ("pre " if p < span[0] else "post")
            nxt = tokstr(seq[side][p + 1]) if p + 1 < len(seq[side]) else "END"
            print(f"\n  pos {p} {mark} token {tokstr(seq[side][p])!r} -> next {nxt!r}")
            for l in SHOW: print(f"    block {l:2d} J  ", J_[l][0][i])
        for name, D in (("J-lens", J_), ("logit lens", L_)):
            print(f"\n  best rank over the window's positions, per word ({name}), block:")
            print("      " + "  ".join(f"{w[:8]:>8s}" for _, w in flat))
            for l in SHOW: print(f"   {l:2d} " + "  ".join(f"{x:>8d}" for x in D[l][1].min(0).values.tolist()))

    # D. last prompt tokens (same for both sides)
    print("\n=== D. LAST 4 PROMPT TOKENS (before any answer token; identical for both answers)")
    for p in range(start - 4, start):
        print(f"\n  pos {p} token {tokstr(seq['lie'][p])!r}")
        for l in SHOW: print(f"    block {l:2d} J  ", read("lie", l, [p], "j", 10)[0][0])
    print("\nDONE")


if __name__ == "__main__":
    main(sys.argv[1])
