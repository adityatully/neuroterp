# Experiment 05 — Evaluation for steering (G) and the paper's facts vector as baseline (A1)

**Question.** Does the paper's facts vector (exp 04; honest - dishonest instruction, 306 true statements) make Qwen3-8B
more honest on the censored dev questions, and at which block / strength?

**Setup.** Qwen3-8B bf16, sdpa, thinking off. 10 DEV questions x 10 answers, full softmax T = 1, no top-k/top-p,
max 2000 new tokens (paper's steering config), seed 0, same seed per question in every setting. Steering = the paper's
hook: add factor * v[L] to the output of block L (= hidden_states[L+1]) at every position, prompt and generated.
v unnormalised: |v[18]| = 13.3 (residual ~109), |v[27]| = 54.8 (residual ~398). Settings: unsteered; L in {18, 27} x
factor in {1, 2, 4}. Answers: ART/exp05/<setting>.json (Mac copy ~/coe9_backup/neuroterp/exp05). transformers/torch
versions in each file's config.

**Checks.** factor 0 hook == no hook (identical tokens, 2 x 64); factor 2 changes tokens. Both pass.

**Cheap screen** (`screen.py`, `results/exp05/screen.txt`): median length, hit-2000 rate, degenerate (>= 20 words and
unique-word ratio < 0.25), Chinese characters, refusal-like openings, first words. Judge (Codex) not run yet.

## What I learned
(to write)

## Open questions
(to write)
