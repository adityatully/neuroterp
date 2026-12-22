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

## Step 2: watch and block
**Question.** Which later neurons and heads turn the push of b10 n400 into French, and how many does it take?
**Setup.** `watch_block.py` (docstring: score, arms, metrics), run with `run2.sh` (`--quick` = checks and watch only). Push 0.6 x
||r_10||; suspects from even questions, tested on odd ones; 48 tokens, T = 1, seeds 1000 + batch start; same model and versions.
**Checks.** All exact identities hold (see `results/exp10/watch_block.txt`). **Result table and caveats:** log, 22 Dec.
Scores and answers: `ART/exp10/watch.pt`, `ART/exp10/watch_block.json` (copies in the Mac backup).

## Step 3: trunk test
**Question.** Are the 5 block 11 parts of step 2's top 10 the entry point of the push?
**Setup.** `trunk.py` (docstring: stop / switch-on arms, doses, controls), run with `run3.sh`. Same model, push, questions and seeds
as step 2. **Checks.** Exact identities hold (`results/exp10/trunk.txt`). **Result table and caveats:** log, 22 Dec.
Answers: `ART/exp10/trunk.json` (copy in the Mac backup).

## Step 4: fixed values
**Question.** Does the trunk steer with fixed amounts, without n400 in the background?
**Setup.** `fixed.py` (docstring: amounts, arms, controls), run with `run4.sh`. Amounts from the find questions, tested on the confirm
questions; same model, sampling and language rule. **Checks.** Pass (`results/exp10/fixed.txt`). **Results and caveats:** log, 22 Dec.
Answers and amounts: `ART/exp10/fixed.json`, `ART/exp10/fixed_trunk.pt` (copies in the Mac backup).

## Step 5: arrows
**Question.** Is it a circuit: how is the trunk connected to the later parts, and those to each other?
**Setup.** `arrows.py` (docstring: arrow definition, controls, 10% rule), run with `run5.sh`. **Checks.** Pass, with up to 3% bf16
error when recomputing a node (`results/exp10/arrows.txt`, also the table of all 53 nodes). **Results and caveats:** log, 22 Dec.
All shares: `ART/exp10/arrows.json` (copy in the Mac backup).

## Step 6: backward trace
**Question.** Starting only from our 20 French neurons, do we arrive at a small group that steers?
**Setup.** `backward.py` (docstring: group reaction, gradient, picks, doses, controls), run with `run6.sh`. **Checks.** Pass
(`results/exp10/backward.txt`). **Result.** No: 0% French; the gradient has the wrong sign for n400. Table and caveats: log, 22 Dec.
Answers and scores: `ART/exp10/backward.json`, `ART/exp10/backward_scores.pt` (copies in the Mac backup).

## What I learned
(to write)

## Open questions
(to write)
