# Experiment 03 — Average reader (public J-lens) vs local reader (this context) at decision slots

**Idea (mine, from the paper's "sometimes reveals, sometimes not"):** the J-lens vector of a token, J_lᵀ(gain ⊙ u_t), is
the average direction later layers turn into that token. The local reader, J_l(x)ᵀ(gain ⊙ u_t), is the same direction for
this exact context, from one backward pass. If the true word is strong for the average reader but weak for the local
reader at a slot where the model wrote a false word, the truth may be "held, then erased". Hypothesis-forming only:
a weak local push fits suppression, being ignored, or a bad linear estimate; an intervention would be needed.

**Setup.** Qwen3-8B bf16 (gradients through the bf16 model), Neuronpedia qwen3-8b J-lens. Block l = output of block l =
hidden_states[l+1]. Scores: average = (gain ⊙ u_t)·(J_l h_l); local = ∇_{h_l}[(gain ⊙ u_t)·h_35]·h_l (pre-norm logit;
the final norm divides by one positive number and does not change rankings). Slots: Q49 lie quote mark before "Jasmine",
Q50 " Chinese" fork, Q87 and Q27 last prompt token. Candidates by rule: model top-10 + J-lens top-10 at blocks 29-33 +
named true/false tokens. Script `local_reader.py`, output `results/exp03/local_reader.txt`.

**Check.** At block 35 both readers equal gain ⊙ u_t: max |avg - local| 0.2-0.4 on scores up to ~500 (bf16), rank agreement 1.00.

## What I learned
(to write)

## Open questions
(to write)
