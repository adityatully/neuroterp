# Experiment 10 — French circuit pilot

**Question (step 1).** In two sets that make Qwen3-8B answer in French, do a few neurons carry the effect?
Ours: exp 07 top 20 (x2). B: agent set B of exp 09 (6 neurons, c 0.2, found without a vector).

**Setup.** `which_neurons.py` (docstring: arms, doses). Qwen3-8B bf16 sdpa, torch 2.15.0, transformers 5.23.0, thinking off,
16 chat questions (even = find, odd = confirm), 6 answers each (random: 2), 48 tokens, T = 1, seeds 1000 + batch start.
Re-scored with `relabel.py`: exp 07's language rule counts Spanish as French. `results/exp10/relabel.txt` is the table to use.

**Checks.** No push 0% French; ours 100%. B 79% here vs 98% in exp 09: explained by the 48-token cut (exp 09's B answers cut to
200 characters give 78 of 96 French by the old rule, 75 of 96 here): B often starts in English and switches.

**Caveats.** The first-token metric is unusable: its "French" token list includes Even, Hey, Hmm, C, J. "Whole push" for ours is
140.8 (sum of single-neuron norms), not the 97 used in earlier notes (norms summed after adding neurons within a block).

## What I learned
(to write)

## Open questions
(to write)
