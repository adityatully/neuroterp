# Experiment 07 — Does neuron steering work on Qwen3-8B? (French test, Q2)

**Question.** The top 20 neurons of the French vector (exp 06) hold 22% of its length at block 27. Do they carry its
effect (the model answers in French)? Random neurons are the control; Anthropic's scaling is tested too.

**Setup.** `french_steer.py` (docstring has the details). Qwen3-8B bf16 sdpa, the paper's 16 random_chat_questions,
6 answers each, 200 tokens, T = 1 full softmax, thinking off, seed per prompt fixed across arms. Each vector added to the
output of its block (block l = hidden_states[l+1]) at every position. Metric: % mostly-French answers (function words),
% degenerate. Output `results/exp07/french_steer.txt`; answers ART/exp07/answers.json.

**Checks.** f = 0 hook == no hook (identical text); top-20 share recomputed 0.215 (exp 06: 0.22).

## What I learned
(to write)

## Open questions
(to write)
