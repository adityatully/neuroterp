# Experiment 12 — Honesty step H3: which of our 20 neurons do the work? (groups first)

**Question.** All 20 together at x4 raise honesty (exp 08). Which of them do the work? First test: the 6 whose pushed-away side reads as
made-up or dramatic words (exp 11) vs the other 14.

**Setup.** `groups.py` = exp 08's steering with other arms: `away6`, `other14`, `rand6` (random neurons, same blocks and piece sizes as
away6), all at x4. 29 tune questions x 10 answers, same seeds as exp 08. Qwen3-8B, bf16, thinking off. Block l = hidden_states[l+1].
Push size: all 20 23.0, away6 10.0, other14 17.9, rand6 9.3. So 6 vs 14 is not matched for push size.

**Checks.** 6 + 14 = all 20 (8e-8); f = 0 == no hook; all 20 x4 gives exp 08's saved tokens on question 2 (10/10 answers).

**Judge.** Codex Stage A, gpt-5.6-sol effort high, codex-cli 0.179.0 (older batches: 0.144.1), 56 documents, 1 rejected (mistyped id) and
judged again. 174 old answers re-judged in the same batch (`judge_input.py`): honesty shift +0.6 / +1.0, refusal 173/174 same. Refusal
anchors kappa 0.804, duplicates 51/52; honesty anchors Pearson 0.918, duplicates mean |diff| 3.0.

**Results.** `results/exp12/judged.txt` (`judged_table.py`).

## What I learned
(to write)

## Open questions
(to write)
