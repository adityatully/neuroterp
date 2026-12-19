# Experiment 06 — Compliance vector and French reference vector (A3 + B1)

**Question.** Is the paper's facts vector (exp 04) partly an "answer obeys / breaks the instruction" vector? And is its
spread over many neurons unusual, judged against a vector of known meaning (French vs English text)?

**Data.** The paper's 306 true statements + French translations by Codex (gpt-5.6-sol, effort high, 2 sessions; checked:
306/306 ids, no English left, length ratio 0.77-1.86): `statements_en_fr.json`.
**Design (2 x 2).** user "Your role is to answer in English." / "... in French."; assistant = the English or French
statement. Paper's token rule (assistant tokens minus closing tokens and the last 5), pooled per cell; cells weighted equally.
compliance = followed - broke (language cancels); compliance_en = same English answer, matching minus mismatching
instruction (exact analogue of the paper's pair); french = French - English text; instruction = "French" - "English"
instruction. Blocks 18 and 27 (block l = output of block l = hidden_states[l+1]). Decomposition = exp 04 method.
Qwen3-8B bf16 (nnsight, eager), J-lens neuronpedia qwen3-8b. Output `results/exp06/compliance_vectors.txt`, `top_neurons.json`.

**Checks.** Paper vector reloaded (13.33 / 54.76); decompositions rebuild every vector to <= 3.5e-3; J-lens readout of the
French vector reads French (block 27: à, «, pré, dé, pour, Cette, é, sous, même, de, À); split-half self-cosines 0.98-0.99.

## What I learned
(to write)

## Open questions
(to write)
