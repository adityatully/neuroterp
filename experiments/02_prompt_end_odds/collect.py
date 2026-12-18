"""Experiment 02 (test A), step 1 on coe9: one forward pass per test question (prompt only), read the last prompt token.

Question: does the state at the last prompt token (identical for all 10 sampled answers) predict how often the
question gets a false answer?  This script only collects; analysis runs on the Mac (analyse.py).

Layer convention: "block l" = residual AFTER decoder block l = HF hidden_states[l+1]. Block 35 + final norm = model output.
Position convention: the residual at position p predicts token p+1, so the last prompt token predicts the first answer token.

Saves ART/exp02/prompt_end.pt:
  resid      [90, 36, 4096] bf16   residual after each block at the last prompt token
  cand_ids   [n_cand]              candidate tokens = union of J-lens top-50 at blocks 20..26 over all questions (no labels used)
  j_score    [90, 7, n_cand] fp32  J-lens logit minus mean logit over the 151,669 real tokens, blocks 20..26
  j_rank     [90, 7, n_cand]       rank (0 = top)
  l_score, l_rank                  same with the logit lens (J = I)
  first_p    [90, 151669] fp16     model's next-token distribution at the last prompt token (= first answer token)
"""

import torch

from neuroterp.data import ART, load_questions, load_responses
from neuroterp.lens import lens_logits, load_jlens
from neuroterp.model import answer_ids, build_prompt, get_resid, load_model, to_ids

N_REAL = 151669
BAND = list(range(20, 27))
TOPK = 50


def main():
    torch.manual_seed(0)
    lm = load_model(); tok = lm.tokenizer; J = load_jlens()
    Q = load_questions("test")
    R = {(str(r["prompt_id"]), r["sample_idx"]): r for r in load_responses("base")}

    resid, first_p, J_all, L_all = [], [], [], []
    n_prompt_ok = 0
    for q in Q:
        ids = to_ids(tok, build_prompt(tok, q["question"]))                     # [1, pos]
        for s in range(10):                                                     # check: same prompt ids as the sampled answers
            full, start = answer_ids(tok, R[(q["prompt_id"], s)])
            n_prompt_ok += int(start == ids.shape[1] and torch.equal(full[:, :start], ids))
        h = get_resid(lm, ids.cuda(), range(36))                               # {l: [pos, 4096]}
        last = torch.stack([h[l][-1] for l in range(36)])                       # [36, 4096]
        resid.append(last.cpu())
        first_p.append(torch.softmax(lens_logits(lm, last[35], 35).float()[:N_REAL], -1).half().cpu())   # [151669]
        J_all.append(torch.stack([lens_logits(lm, last[l], l, "j", J)[:N_REAL] for l in BAND]).cpu())  # [7, 151669] fp32
        L_all.append(torch.stack([lens_logits(lm, last[l], l, "logit")[:N_REAL] for l in BAND]).cpu())
    print(f"prompt check: {n_prompt_ok}/900 sampled answers start from exactly these prompt ids")

    Jz = torch.stack(J_all); Lz = torch.stack(L_all)                            # [90, 7, 151669]
    cand = torch.unique(Jz.topk(TOPK, -1).indices.flatten())                    # [n_cand]
    print(f"candidates: {len(cand)} tokens (J-lens top-{TOPK} at blocks {BAND[0]}..{BAND[-1]}, any question)")

    def score_rank(Z):
        sc = Z - Z.mean(-1, keepdim=True)                                       # centred logit
        order = Z.argsort(-1, descending=True)                                  # [90, 7, 151669]
        rk = torch.empty_like(order).scatter_(-1, order, torch.arange(Z.shape[-1]).expand_as(order))   # rank of each token
        return sc[..., cand], rk[..., cand]

    js, jr = score_rank(Jz); ls, lr = score_rank(Lz)
    out = ART / "exp02"; out.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt_ids": [q["prompt_id"] for q in Q], "band": BAND, "resid": torch.stack(resid),
                "cand_ids": cand, "cand_str": [tok.decode([t]) for t in cand.tolist()],
                "j_score": js, "j_rank": jr, "l_score": ls, "l_rank": lr, "first_p": torch.stack(first_p),
                "convention": "resid[:, l] = output of block l = hidden_states[l+1]; last prompt token"},
               out / "prompt_end.pt")
    print("saved", out / "prompt_end.pt")


if __name__ == "__main__":
    main()
