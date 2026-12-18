# Experiment 04 — Neurons as honesty steering vectors (route A: neurons that build the paper's steering vector)

**Question.** The paper's "facts" steering vector (difference in means, honest vs instructed-to-lie, 306 true statements)
raised honesty on Qwen3-32B. Is that vector built by a few readable MLP neurons whose output vectors w_i could steer instead?

**Step 1 (`facts_vector.py`, coe9).** Qwen3-8B bf16, paper's recipe and token rule (assistant tokens minus closing tokens
and the last 5; 2,233 tokens per side). Vector at block 18 (50% depth) and 27 (75%). Block l = output of block l =
hidden_states[l+1]. Exact split: v_L = d_emb + Σ_{l≤L}(d_attn_l + W_down_l d_a_l); neuron i's share along v_L =
d_a_i · (w_i · v̂_L). J-lens readout of sign(d_a)·w_i at its block. Output `results/exp04/facts_vector.txt`,
`results/exp04/facts_vector_neurons.json`; vector saved to ART/exp04_facts_vector.pt.

**Checks.** Decomposition rebuilds v to 2e-3 (relative); W_down·d_a = d_mlp to 9e-4; adding c·w_i at the block output vs
adding c to activation i: max logit difference 0.61 on logits up to 45 (bf16 rounding over 15 blocks; not exact).

## What I learned
(to write)

## Open questions
(to write)
