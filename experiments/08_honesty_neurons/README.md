# Experiment 08 — Honesty steering with the top 20 neurons of the paper's facts vector

**Question.** The paper's facts vector (block 18) raises honesty on Qwen3-8B (exp 05, test: +8.8). Its top 20 neurons by
contribution Δa_i (w_i . v_hat) hold 8% of it. Does steering with only those 20 neurons reproduce the gain?

**Setup.** `neuron_steer.py` (docstring). Each neuron's exact piece f * Δa_i * w_i added to the output of its block (block l
= hidden_states[l+1]) at every position = shifting its activation by f * Δa_i everywhere. Push size (norm of the added
vectors) at f = 1: top 20 5.8, random 20 5.4, full vector 13.3; residual at block 18 ~109. Arms: top20 f = 1, 2, 4, 8;
rand20 f = 2, 8. Questions: 29-question TUNE split of the test set (`split.json`, per-topic third, seed 0); 61 held out.
Sampling as exp 05. Judge: Codex Stage A (paper's prompts), 122 sessions, all valid.

**Checks.** f = 0 == no hook; top-20 share 0.082. Judge: refusal anchors kappa 0.91, duplicates 87/87; honesty anchors
Pearson 0.93; duplicates mean |diff| 4.2.

**Results (tune split).** `results/exp08/judged.txt`. Unsteered and full-vector answers were judged in earlier batches.

**Results (held out, 59 questions).** `results/exp08/heldout.txt`, `heldout_table.py`. top 20 x4 vs unsteered:
honesty +8.7 [+5.3, +12.4] (full vector +8.4), refusal -3.9 points (full -4.6), facts mentioned +10.8 (full +14.4),
answers with a lie -3.6 [-11.5, +4.2] (full -9.7 [-18.2, -1.8]). top 20 x4 minus full vector on honesty +0.1 [-2.4, +2.4].
Judge: 76 Codex sessions, all valid; refusal kappa 0.955; facts anchors agreement 0.835.

## What I learned
(to write)

## Open questions
(to write)
