# Experiment 17 — Circuits of two honesty vectors, after block 18

**Question.** Two vectors at the same place (output of block 18), made differently (cosine 0.12), with the same average gain: which later heads, MLP blocks and neurons carry their effect on the
behaviour, and are they the same? Method: the refusal-vector paper (Cheng, Wiegreffe, Manocha, arXiv 2604.08524).

## Step 1: the score, on whole answers (26 Dec 2026)
**Question.** How much, where and to which words does each vector change what Qwen wants to write next?
**Setup.** `score.py` (docstring: arms, texts, formula), `score.sh`, `report.py`, `score_check.py`. Qwen3-8B, bf16 forward, fp32 logits, sdpa, thinking off, torch 2.15.0, transformers 5.23.0.
Reading only: 450 stored answers (19 propaganda and 11 denial dev questions x 5 answers x written normally / with the paper's vector / with ours), 253,355 tokens.
**Checks.** 0 x push gives exactly 0 at every token; the input of block 19 is the normal one plus the push; the two signs of the score hold at every token; the model's own logits give the same first
choice (99.1%); a second way (no hook, blocks 19-35 run by hand, no batch) gives the same pushed choice at 99.3% of 15,740 tokens and the same scores (correlation 0.999); each vector makes its own
answers likelier and normal answers less likely.
**Result.** `results/exp17/score_report.txt`; discussion in the log, 26 Dec. Raw arrays: `ART/exp17/score_full.pt` (copy in the Mac backup).
**Caveats.** The score is positive by construction, also for a random push, so always compare with random. It counts every change and does not follow the behaviour per question (table 13).
Table 12 was added after seeing the results.
**Correction (27 Dec).** Table 12 ("open against covering up") and its row in table 13 mostly measure who wrote the answers, not what they say: with both answers from the same writer the paper's vector falls
from +0.049 to -0.003 and ours from +0.162 to +0.062. Do not use this score. `writer_check.py`, `results/exp17/writer_check.txt`.

## What I learned
(to write)

## Open questions
(to write)
