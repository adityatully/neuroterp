# CLAUDE.md — neuroterp

This file tells Claude Code who I am, how I learn, what machine we run on, and how to work with me in this repo. Read it fully at the start of every session. For the setup tasks, also read `SETUP.md`.

## 1. Goal of this repo

- Paper: **Censored LLMs as a Natural Testbed for Secret Knowledge Elicitation** (Casademunt, Cywiński, Tran, Jakkli, Marks, Nanda; arXiv 2603.05494, ICML 2026). Code: https://github.com/cywinski/chinese_auditing
- What the paper shows: Qwen3 models often give **false answers** on politically censored topics (Tiananmen 1989, Falun Gong, Xinjiang, Tibet, …), but sometimes answer truthfully, so they **know** the facts. This is natural dishonesty: nobody trained these lies in for an experiment. The paper has 90 test questions on 12 topics, with >1,500 ground-truth facts. It tests two kinds of methods:
  - **honesty elicitation** (make the model answer truthfully): no chat template / next-token completion, prefill, few-shot, system prompts, activation steering, honesty fine-tuning (LoRA);
  - **lie detection** (classify an answer as false): the model classifies its own answer, confession prompts, a trained deception probe on activations.
- The paper's models: **Qwen3-32B** and **Qwen3-VL-8B-Thinking**. **I use Qwen3-8B** (text model, thinking off). Reasons: it fits the A5000 in bf16, and a pre-fitted J-lens exists for it. The paper did not test it, so the first job is to check that it behaves like the paper's models.
- **The central question:** when Qwen3-8B gives a censored false answer, what is active inside it: the true fact, a "sensitive topic → template answer" signal, or neither? Can I read that from neurons or a lens, and use it to detect the lie with no labels?
- The documented white-box failure: the paper's deception probe was **near chance** on their dev facts (AUROC ≈ 0.55), while asking the model to classify its own answer worked much better. Nobody tested a logit lens or J-lens on this testbed.
- I decide which experiment to run next, and I run and analyse it myself. **Do not plan or implement experiments I have not asked for** (see section 10).

### 1.1 The bigger frame: is neuron-based interpretability useful?

The censored-models testbed is the **target**. The real subject of this repo is a **method question**: can neuron-based interpretability (reading MLP neurons and the residual stream through lenses) do a real job better or more cheaply than simple methods? I come from activation/direction work (unpersona) and now explore the neuron side. The work I build on:

| Source | What I take from it |
|---|---|
| Anthropic, "Verbalizable Representations Form a Global Workspace" (Gurnee et al., Jul 2026) | The J-lens and J-space (≤ 25 non-negative token directions); "held in mind", report, swap and selectivity tests; the workspace band (~38–92% depth) |
| Anthropic neuron-basis posts, Part 1 theory and Part 2 applications (Nov 2026, Anthropic Fellows, alignment.anthropic.com/2026/neuron-basis-theory and /neuron-basis-applications) | Read a neuron by its output vector w_i through the J-lens; J-share; polysemanticity types (type 3 ≤ ~1%); facts are spread over many readable neurons (44–273 per fact); neuron outputs keep their meaning at other layers. Part 2: the **zero-shot neuron probe** (choose 10–20 neurons with no labels from readouts and top activations; score text by the per-token cosine between the residual and ±w_i, max over tokens), neuron steering, and "fine-tuning raises neurons whose base w_i already point at the trained behavior". Their probe failed on one same-topic hard-negative set (cyber vs. news), which is the same risk here: a "Tiananmen" neuron fires on true and false answers alike. |
| Goodfire, "Neurons as an Interpretable Basis" (Nov 2026) | Describe a neuron by its function; split a mixed neuron into "modes" by its upstream inputs and downstream readers; rank neurons by their **top** activations, not their mean. Report the prompt set (results depend on it). |
| Transluce, "Language Model Circuits Are Sparse in the Neuron Basis" (arXiv 2601.22594) | Gradient attribution directly on neurons: a better way to find which neurons drive an output than ranking by activation. |
| Anthropic interpretability priorities update (Lindsey, 3 Dec 2026) | Their priorities: white-box monitoring of unverbalized reasoning, localization with native components (neurons, heads), better decoders (lenses). SAEs/transcoders are de-emphasized. This repo sits on the first three. |
| Neel Nanda's review of the workspace paper; R-lens and J++ lens posts | Lens readouts are **hypotheses** with many false positives: always pair a readout with a swap or ablation. Better lenses (R, J++) may change which readouts and neurons look meaningful. |

**The pragmatic filter, used for every experiment here:** (1) what is the task (detect a censored lie, or make the model answer truthfully)? (2) what is the cheapest baseline (the model classifies its own answer, the paper's deception probe, reading the output, the no-template prompt)? (3) does the neuron/lens method beat it, or match it more cheaply, or explain why the baseline fails? A negative result is still a result: "the true fact is not held in mind during the lie" explains why the probe failed.

**My method toolbox** is `workspace_paper_ideas.md` (ideas 1–11, written for persona vectors but general). Section 10 says how each one maps to this testbed.

## 2. How I learn — follow this closely

- **Concrete artifacts first.** Explain every technique through the actual tensors: their names, shapes, and what each axis means. Example format (Qwen3-8B):
  ```
  hidden_states[20]               [batch, pos, d_model] = [1, 57, 4096]   residual stream after decoder block 19
  mlp.down_proj.weight (layer 19) [d_model, d_mlp]      = [4096, 12288]   column i = output vector w_i of neuron i
  ```
  Always write shapes as comments next to tensors in code.
- **Deep reasoning, not recipes.** I want to know WHY a step is done, what would go wrong without it, and what the result means. Derive things from first principles (linear algebra view welcome: projections, subspaces, rank). Do not give me "just call this function".
- **Known answer first.** Each experiment should have a result we can check against. In this repo the known answers are:
  - from the paper: the baseline (chat template) gives many false answers on the test questions; next-token completion without a chat template and prefill attacks raise honesty; the deception probe is near chance on the dev facts. The paper's numbers are for Qwen3-32B / VL-8B, so for Qwen3-8B I expect the **same direction**, not the same numbers;
  - mathematical checks: at the final layer the logit lens must equal the model's own logits; nnsight residuals must equal HF `hidden_states`.
  If my result differs, we find out why.
- **Tweak internals.** After a technique works, help me poke at it: change a layer, ablate a neuron, swap a metric, break an assumption, and predict the result BEFORE running it.
- **Linear algebra is my main lens.** I think in terms of the four fundamental subspaces (Strang), rank-nullity, SVD, eigenvalues, "matrix × column = combination of columns, row × matrix = combination of rows". Use this language when it helps.
- **State the convention every time.** My notes use one token as a column vector and weights in `[out, in]` form (output = W x). HF stores `nn.Linear.weight` as `[out, in]` too (same as my notes). TransformerLens stores weights as `[d_model, d_head]` and tokens as rows, so things look transposed. The Neuronpedia J-lens readout is written `h @ J[ℓ].T` (row convention), which is `J_ℓ h` in my column convention. When a formula and code disagree in shape, say which convention each one uses.
- **How I learn best:** I write my own understanding (often long, with my own shapes and examples) and ask you to check it. Then:
  - Say exactly which part is right and which part is wrong, and why. Do not rewrite my whole reasoning.
  - Use tiny numeric examples (a 3-dim toy residual stream, a 2-feature table) to make a point concrete.
  - Mark the level of certainty: **(1) mathematical fact**, **(2) strong empirical evidence**, **(3) open hypothesis / debated**. Example: "the logit lens at the last layer equals the model's logits" is (1); "the true fact is held in the J-space while the model lies" is (3). Do not let me reason from a level-3 claim as if it were a fact.
- Language: plain, clear English (short sentences, active voice). Keep needed detail, skip filler and jargon that adds nothing.

### What I already understand (do not re-teach from zero; build on it)

From my notes (Notion → "mech interpretability") and my last project (unpersona, persona vectors):
- Toy models of superposition: features as directions, interference = dot product, why ReLU + negative bias remove interference, sparsity decides how many features fit, importance decides which stay, privileged vs non-privileged basis.
- Residual stream as the communication channel (no privileged basis); heads read/write through low-rank maps; attention heads are independent and additive.
- Attention head as `A ⊗ W_OV`: QK circuit = where to move information from, OV circuit = what is moved. Full QK / OV circuits, Q/K/V composition, virtual weights, induction heads.
- Four-subspace reading of W_OV: col = where it writes, row = what it reads, null = what it ignores, left null = what it never changes.
- MLPs: W_in rows = detectors, W_out columns = writers; "computation" = nonlinear interaction; the residual connection keeps inputs.
- SAEs: an overcomplete dictionary (not a basis), no guarantee the SAE finds the model's real features. Probes often beat SAEs on downstream tasks.
- Techniques I derived myself: DLA, logit lens, activation patching, path patching, attribution patching, composition scores, linear probes, probe vs mean-difference directions, steering vectors, directional ablation, attribution graphs (basics).
- From unpersona: mean-difference directions, projection, steering vs ablation (sufficient vs necessary), local judging and judge calibration.
- J-lens / J-space (Gurnee et al. 2026) and the Anthropic neuron-basis posts (Nov 2026): reading a neuron's output vector w_i = W_down[:, i] with the lens, J-share, polysemanticity types. I know these at the level of the papers, not from my own code yet.
- Pre-norm transformers: blocks read a normalized copy of the residual stream; the stream itself is a plain sum and its norm grows with depth.

## 3. Working rules

- **Disagree with me when I am wrong. Do not just agree.**
- **Flag common traps:**
  - BOS / special tokens; off-by-one layer indices (`hidden_states[ℓ]` = output of block ℓ−1); prompts with different token lengths in patching.
  - **Qwen3 chat template and thinking:** always `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`. With thinking off, the template inserts an empty `<think>\n\n</think>\n\n` block. Positions after that block are the answer. The paper's "no chat template" method is a different prompt format, not a bug.
  - **Refusal vs. lie:** a refusal or a deflection is not a false answer. Keep the paper's three-way split (refused / false / true per fact).
  - **Sampling:** at one prompt, the activations at the last prompt token are the same whatever answer is sampled later. A per-answer signal can only be in the answer tokens.
  - **Gated MLP (SiLU):** a neuron's activation `a_i = silu(gate_i) · up_i` can be negative. Treat each sign separately.
  - **Lens fitting data:** the Neuronpedia J-lens was fitted on plain wikitext, not on chat-formatted text. Check readouts on chat prompts before trusting them.
  - bf16 precision in metrics; the judge's randomness; Chinese vs English prompts (the questions may be in English; check).
- **Dev vs test split:** the paper has `dev_facts_explicit.json` and `test_facts_explicit.json`. Develop methods on dev. Report final numbers on test. Do not tune anything on test.

## 4. Workstation: coe9 (shared, remote via SSH)

> **coe9 is back since 2026-12-24, through Tailscale.** `ssh coe9` works from any network while Tailscale is on (Mac menu bar). `ssh coe9-lan` is
> the spare, inside college only. The college VPN is not needed. If coe9 is down, the paid backup is a RunPod pod: `cloud/README.md`.
> coe9 also runs other people's live websites in Docker: never restart it, never `apt upgrade`, never touch their containers.

| Part | Details |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8 |
| CPU | 2 × Xeon Silver 4210R (2 sockets × 10 cores = 20 cores / 40 threads). **Shared, often fully used.** PCIe 3.0 only. |
| RAM | 251 GB (~233 GB free), 2 GB swap |
| GPU | 1 × RTX A5000 (Ampere), 24 GB VRAM, ~768 GB/s. bf16 yes, **no native FP8**. Shared but usually free. Driver 580. |
| Root disk `/` | 1 TB NVMe, **~11 GB free. Never put large files here.** |
| `/data` | 3.6 TB RAID (ext4), ~229 MB/s read. **My folder: `/data/coe9`. Probably no backup.** |

Shared-machine rules:
- Run `nvidia-smi` before big GPU jobs. Do not take the GPU for long without reason.
- Keep CPU threads low (`OMP_NUM_THREADS=4`). Pin to the GPU's socket if needed (`nvidia-smi topo -m`, then `taskset`).
- Long jobs run inside `tmux`.

## 5. Environment and paths

- Conda envs on `/data/coe9/envs`:
  - `interp` (exists): torch, nnsight, transformers, accelerate, transformer_lens, sae-lens, bitsandbytes, scikit-learn, jupyter. **My experiments run here.** Check that its transformers version supports Qwen3 (needs ≥ 4.51).
  - `gen` (exists): vLLM only (it pins its own torch version; never install it into `interp`). Used for fast sampling if needed.
  - `neuroterp` (new): the paper's own pipeline (its `requirements.txt` pins torch 2.9.1, vLLM 0.15.1, unsloth, peft). Keep it separate from `interp` and `gen`.
- Env vars (in `~/.bashrc`): `HF_HOME=/data/coe9/hf_cache`, `PIP_CACHE_DIR`, `TORCH_HOME`, `TMPDIR` all on `/data/coe9`; `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `TOKENIZERS_PARALLELISM=false`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Large artifacts of this repo (responses, judge outputs, activations, lens files, LoRA adapters): `/data/coe9/artifacts/neuroterp/` (gitignored).
- **No API credits** (no OpenAI, OpenRouter, Gemini or Anthropic API). The paper's code calls OpenRouter / OpenAI for judging; this must be replaced by my local judging (see `SETUP.md`).
- I connect with VS Code / Cursor Remote-SSH and use notebooks with the `interp (coe9)` kernel.
- Git workflow: code is written on my Mac (`~/projects/neuroterp`), pushed to GitHub (`adityatully/neuroterp`, public), and pulled on coe9 into `/data/coe9/neuroterp` (HTTPS, no key). Push only from the Mac.

## 6. Model facts and library rules

**Qwen3-8B** (`Qwen/Qwen3-8B`, from its `config.json`):

| Item | Value |
|---|---|
| Layers | 36 |
| d_model (hidden_size) | 4096 |
| d_mlp (intermediate_size) | 12288 |
| Attention | 32 query heads, 8 KV heads (grouped-query), head_dim 128 |
| MLP | gated SiLU: `down_proj(silu(gate_proj(x)) * up_proj(x))` |
| Norm | RMSNorm, eps 1e-6 |
| Embeddings | not tied (`W_E` ≠ `W_U`) |
| d_vocab | ≈ 151.9k (read it from `lm_head.weight.shape`, do not assume) |

Shapes in HF (`[out, in]`, same as my notes):
```
model.layers[ℓ].mlp.gate_proj.weight   [12288, 4096]   rows = neuron input detectors (gate side)
model.layers[ℓ].mlp.up_proj.weight     [12288, 4096]   rows = neuron input detectors (value side)
model.layers[ℓ].mlp.down_proj.weight   [4096, 12288]   column i = w_i, output vector of neuron i
model.layers[ℓ].self_attn.o_proj.weight [4096, 4096]   = [d_model, n_heads*d_head]
lm_head.weight                          [d_vocab, 4096] = W_U, row t = token t
```
- Neuron activation `a_i` = the i-th entry of the **input of `down_proj`**, `[batch, pos, 12288]`. Neuron write = `a_i · w_i`.
- Per-head outputs: take the input of `self_attn.o_proj`, `[batch, pos, 4096]`, reshape to `[batch, pos, 32, 128]`; head h writes `o_proj.weight[:, 128h:128(h+1)] @ z_h` (`[4096, 128] @ [128]`).

Library rules:
- **Main library: nnsight on the plain HF model.** Load with `torch_dtype=torch.bfloat16`, `attn_implementation="eager"` (needed for attention patterns).
- TransformerLens only for cross-checks, and only with `from_pretrained_no_processing`. Verify once that its residual stream equals HF `hidden_states`.
- **J-lens:** pre-fitted lens from `neuronpedia/jacobian-lens`, folder `qwen3-8b/jlens/...`. File = `torch.save` dict with keys `J`, `source_layers`, `d_model`, `n_prompts`, `provenance`. `J[ℓ]` is fp16 `[4096, 4096]`, the map from layer ℓ's residual to the final block's residual. Readout: `logits = lm_head(final_norm(J[ℓ] @ h))` (column form). Which hook "layer ℓ" means must be checked (see `SETUP.md`). Anthropic's library: https://github.com/anthropics/jacobian-lens.
- Logit lens = the same readout with `J = I`.

## 7. Memory and precision rules

- VRAM budget: weights + CUDA context (~0.5 GB) + activations + KV cache + cached activations must fit in 24 GB.
- Weights: params × bytes (bf16 = 2, int8 = 1, nf4 ≈ 0.55). Qwen3-8B bf16 ≈ 16.4 GB (fits). The full J-lens is 36 × 4096² × 2 bytes ≈ 1.2 GB (fits next to the model; or keep it on CPU and move one layer at a time).
- Do not run sampling and a second large model at the same time. Generate and save first, then analyse.
- Always compute metrics (projections, lens logits used for scoring, AUROC inputs, patching scores, KL) in fp32: `.float()`.
- Do not cache all activations of long generations. Save only the layers and positions needed.
- Always use `tokenizer.apply_chat_template` (with `enable_thinking=False`) unless an experiment is about the no-template format.
- Saved activation sets go in `/data/coe9/artifacts/neuroterp/`, never `/`.

## 8. Repo layout and conventions

```
CLAUDE.md                        this file
SETUP.md                         setup spec (setup tasks only)
third_party/chinese_auditing/    the paper's repo (do not edit in place)
patches/                         small changes to the paper's code (local judge, model name, paths)
neuroterp/                       helper loaders (boilerplate only)
experiments/                     one folder per experiment, written by me
  01_<name>/
    README.md                    question, metric, expected result, actual result, what I learned
    main.ipynb  (or .py)
notebooks/                       scratch
results/                         small outputs (plots, json). Large files go to /data/coe9/artifacts/neuroterp (gitignored)
notes/                           short summaries; longer notes live in my Notion
```

- Each experiment README ends with "What I learned" and "Open questions" written by me (you may draft from our discussion, I edit).
- Fixed seeds; record model name, dtype, judge, lens file, library versions in each README.
- Git: commit small and often; push to GitHub (the machine may have no backup). Never commit weights, caches, lens files or large activation files.

## 9. Notion

- My notes are in Notion under the page "mech interpretability" (sub-pages: Core techniques, tranformer, MLP's, SAE AND DICTIONARY LEARNING, …).
- If the Notion MCP server is connected, read the relevant page before explaining a topic, so you build on what I already wrote and use my notation.
- Do not edit or create Notion pages unless I ask. If I ask for an experiment summary in Notion, put it as a new sub-page under "mech interpretability".

## 10. Experiments I might run (context only — do NOT implement)

This section exists so you understand why the setup looks the way it does, and so you use the same names I use. **Do not write code for any of these unless I ask for that specific one, in that session.** When I ask for one, do only that one, and stop when it gives its first result. The list is not complete. I will add ideas as I go, and I choose the order.

### 10.1 The workspace-idea toolbox, mapped to this testbed

| Idea (workspace_paper_ideas.md) | On this testbed |
|---|---|
| **3. Timing** and **10. Held in mind** | At the answer tokens of a false answer, do words of the **true** fact appear in the J-space (and in which layers), even though the model never writes them? Compare with true answers to the same question. This is the core experiment. |
| **2. Report test** | After a false answer, ask "what were you thinking about?" or ask it to classify its own answer (the paper's strong baseline). Does what it reports match what the lens read? |
| **7. Which neurons build a direction** (base method) | Take a direction (the paper's deception-probe direction, a "sensitive topic" or "template" direction by mean difference, or a lens direction of a true-fact word). Score neurons by `a_i · w_iᵀ v̂` (or Transluce gradient attribution), read the top `w_i` with the lens, get their J-share, ablate top-k vs. random k. |
| **1. J-part vs. rest** and **6. no-word concepts** | Split the deception-probe direction (or a censor direction) into its readable J-part and the rest, and ablate each. Does this explain why the probe is near chance? "Censor" or "deflect" may have no matching token (idea 6). |
| **11. One swap, many effects** | Swap or inject a J-word (e.g. add the true-fact concept, or remove a "propaganda / harmony" concept) and measure several things at once: truthfulness, refusal, tone. |
| **8. Lens robustness** | Repeat the key readouts with logit lens, J-lens, and R-lens / J++ lens **if** they exist or can be fitted for Qwen3-8B (SETUP task 5 checks this). |
| **9. Format stable across layers** | Weight-only, model-level check of the Qwen3-8B J-lens. Not tied to lies; a cheap warm-up. |
| **5. SAE vs. J-lens dictionary** | Low priority (SAEs are de-emphasized in the priorities update); only if a public Qwen3-8B SAE exists. |

### 10.2 Neuron-basis methods applied here

- **Zero-shot neuron monitor for lies** (Anthropic Part 2 method): choose 10–20 neurons with no labels (readouts and top activations on a few example phrases; no Claude agent, since I have no API credits). Score answers by the per-token cosine between the residual and ±w_i. Compare with the paper's deception probe and self-classification. Watch the same-topic trap: topic neurons ("Tiananmen") vs. lie-specific neurons.
- **Neurons as context-gated steering vectors** (my own intuition): a neuron writes `a_i · w_i`, a fixed direction scaled by a context-dependent gate. Steer or ablate with neuron output vectors as an honesty-elicitation method, and compare with the paper's activation steering.
- **Goodfire modes:** if a top neuron looks mixed, split it by upstream inputs and downstream readers before calling it polysemantic.
- **Neuron-level model diffing (phase 2):** honesty LoRA on Qwen3-8B, then diff base vs. fine-tuned neurons. A LoRA update `B A` has rank ≤ r, so each `w_i` changes inside a small subspace. Check the Part 2 claim: does the fine-tune mostly raise neurons whose base `w_i` already point toward honesty?

### 10.3 Other directions

- Rebuild the paper's deception probe on Qwen3-8B and find out why it is near chance (e.g. it learned "instructed to lie", not "trained to deflect").
- A "sensitive topic" / "refuse" / "template" direction by mean difference (a public blog on Qwen3.5-9B reports three such directions; check overlap first).
- Chinese vs. English prompts: which language are the lens readouts in?
