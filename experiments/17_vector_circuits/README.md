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

## Step 2: heads or MLP blocks? The paper's vector (27 Dec 2026)
**Question.** If all heads, or all MLP blocks, after block 18 behave as if there were no vector, does Qwen cover up again?
**Setup.** `cut.py` (docstring: versions, the normal "shadow" run, checks), `cut.sh`, `cut_judge.py` (judge of Exp 16, unchanged: Codex gpt-5.6-sol, effort high, codex-cli 0.179.0), `cut_report.py` (rule, fixed before
sampling), `cut_check.py` (second count, separate code). Qwen3-8B, bf16, sdpa, thinking off, T = 1, at most 2000 tokens, torch 2.15.0, transformers 5.23.0. 19 propaganda and 11 denial dev questions x 5 answers x 4 versions.
**Result.** Covering up, all 30 questions: 69.3 without a vector, 21.3 with it, 62.7 with the heads normal, 67.3 with the MLP blocks normal. Rule: both kinds "mostly needed". `results/exp17/cut_report.txt`.
**Checks.** In the log, 27 Dec. Raw: `ART/exp17/cut/answers.json`, copy and judge files in the Mac backup.
**Caveats.** One vector, 5 answers per question; denial has 11 questions and wide intervals. A part set to normal also sees text that the steered run wrote. All 17 blocks of a kind are cut at once, so this says nothing about single blocks.

## Step 3: which blocks? The paper's vector (27 Dec 2026)
**Question.** The same cut, but only one group of blocks at a time (19-22, 23-26, 27-30, 31-35), heads and MLP blocks apart: which group brings covering up back?
**Setup.** `cut.py`, `cut.sh`, `cut_judge.py` with the argument `groups`; `groups_report.py` (rule, fixed before sampling), `groups_check.py` (second count, separate code). Model, sampling, judge and versions as step 2. 30 dev questions x 5 answers x 8 versions.
**Result.** Covering up 69.3 without a vector, 23.4 with it. Heads normal, by group: 52.7, 43.3, 32.0, 28.7. MLP blocks normal: 55.3, 55.3, 49.3, 20.7. Table and checks in the log, 27 Dec; `results/exp17/groups_report.txt`.
**Caveats.** One vector, 5 answers per question. "Not shown" is not "not used": other blocks can do the same work, and a small share is often missed. The last group has 5 blocks, the others 4. Raw: `ART/exp17/cut_groups/`, copy and judge files in the Mac backup.

## Step 4: a cheap score instead of Codex? (27 Dec 2026)
**Question.** Does a number from Qwen's own probabilities put the 10 cut versions of steps 2 and 3 in Codex's order?
**Setup.** `proxy_texts.py` (which stored answers), `proxy.py` + `proxy.sh` (reading, 14 versions in one batch, checks), `proxy_report.py` (five scores, rule fixed before the run), `proxy_check.py` (second count, separate code).
**Result.** Four of five pass: rank correlation A 0.95, B 0.95, C 0.98, E 0.97; D fails (the vector hardly moves it). A = log p(open answer written with the vector) - log p(covering-up answer written without), per word. `results/exp17/proxy_report.txt`.
**Caveats.** A, B, C measure how much of this vector's effect is left, not honesty; one vector; tested on groups of blocks, not on single heads or neurons. Raw: `ART/exp17/proxy_full.pt`, copy in the Mac backup.

## Step 5: one head or MLP block at a time (27 Dec 2026)
**Question.** Which of the 256 heads of blocks 19-26 and the 12 MLP blocks 19-30 does the paper's vector need? **Setup.** `singles.py` + `singles.sh` (one part normal, score A, E beside it), `singles_report.py` (rule fixed before the run), `singles_check.py` (second count), `singles_groups.py` (looked at afterwards).
**Result.** 11 of 12 MLP blocks lose 16 to 25% each, block 21 only 3.6%. 19 heads lose 3 to 10%, 10 heads gain 3 to 13%, but these sit in the same groups of four with shared keys and values and mostly cancel. As groups only block 19 heads 16-19 stands out (20%, a sum, not yet a real cut).
**Caveats.** One vector; one part at a time misses parts that replace each other; A measures the vector's whole effect. Raw: `ART/exp17/singles_full.pt`, copy in the Mac backup.

## Step 6: groups of four heads cut for real (27 Dec 2026)
**Question.** Is the group of four heads with shared keys and values the right part? **Setup.** `singles.sh fours`, `fours_report.py` (rule fixed before the run).
**Result.** Yes: block 19 heads 16-19 loses 18.9% [17.6, 20.3], 11 more groups 3 to 6%, none holds the vector back; real cuts and sums of single cuts differ by 0.29 points on average. Parts for the edges: 12 groups + 12 MLP blocks. Raw: `ART/exp17/singles_fours.pt`, copy in the Mac backup.

## Step 7: which neurons? (27 Dec 2026)
**Question.** Which of the 147,456 neurons of MLP blocks 19-30 carry the paper's vector, and does RelP find them better than firing change? **Setup.** `neurons.sh full`, `neurons_report.py` (rule fixed before the run), `neurons_cards.py` (readouts, cosines).
**Result.** RelP is the better ranking at all sizes, but the effect is spread out: only 1,000 neurons reacting leaves 17% of the effect (firing change 11%, random 6%), 10,000 leaves 42% (32%, 8%). RelP against 76 real losses: rank correlation 0.96, but 0.54 inside the MLP blocks, and heads
come out 2 to 3 times too low. Raw: `ART/exp17/neurons_full.pt`, copy in the Mac backup.

## Step 8: the same map for our vector (27 Dec 2026)
**Question.** Does our vector use the same teams of heads and MLP blocks as the paper's? **Setup.** `singles.sh ours`, `ours_report.py` (rule fixed before the run), `ours_check.py` (second count, single questions). Same 124 texts for both vectors.
**Result.** Shared route with differences. Ours starts mainly through block 19 heads 4-7 (16.6% lost, paper's 4.1%), the paper's through block 19 heads 16-19 (18.9%, ours 13.5%); ours needs MLP blocks 22 to 30 more and block 20 less. Heads 4-7 matter for ours in 17 of 18 propaganda questions
more than for the paper's, but in 2 of 6 denial questions (looked at after the result). Raw: `ART/exp17/singles_ours.pt` (md5 a449dad8...), copy in the Mac backup.

## What I learned
(to write)

## Open questions
(to write)
