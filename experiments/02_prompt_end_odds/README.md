# Experiment 02 — Does the prompt-end state predict how often a question gets a false answer? (test A)

**Question.** All 10 sampled answers to a question start from the same state at the last prompt token. There the model
sets the odds; sampling picks. Can we read those odds with the J-lens before any answer is written, better than the
model's own first-word probability?

**Setup.** Qwen3-8B, bf16, thinking off; 90 test questions, one forward pass each (`collect.py`, coe9).
J-lens: Neuronpedia qwen3-8b jlens (wikitext). Block l = output of block l = hidden_states[l+1].
Label: mean Codex honesty score of the 10 base answers per question. Exploration questions 27, 49, 50, 87 left out (86 left).
Candidates (no labels used): 709 tokens = union of J-lens top-50 at the last prompt token, blocks 20-26, any question.
Feature: centred J-lens logit averaged over blocks 20-26. Split seed 0: 43 discovery / 43 confirmation (`results/exp02/split.json`).
Discovery fixes the 5 largest |Spearman rho|; confirmation tests only those, the logit-lens versions, their sign-aligned
sum, and the baseline P(first token = "As"). Analysis: `analyse.py` (Mac). Output: `results/exp02/analysis.txt`.

**Check.** Model P(first token) vs observed first tokens (T = 1): corr 0.965, mean |P - share| 0.063 vs 0.060 expected
from 10-sample noise; mean -log P(observed) 0.573 vs entropy 0.553. 900/900 answers start from the same prompt ids.

**Result (raw).** See `results/exp02/analysis.txt`. Confirmation half: best J-lens word rho +0.73; sum of 5 words +0.65;
baseline P("As") -0.63. 440 of 709 candidates significant on the discovery half (chance about 35).

## What I learned
(to write)

## Open questions
(to write)
