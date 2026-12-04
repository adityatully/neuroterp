# SETUP.md — neuroterp

Setup spec for Claude Code. Read this together with `CLAUDE.md` (my general rules, coe9 machine, model facts, memory and precision rules). If the two disagree, `CLAUDE.md` wins.

## What this repo is for (context only)

- Paper: **Censored LLMs as a Natural Testbed for Secret Knowledge Elicitation** (arXiv 2603.05494). Code: https://github.com/cywinski/chinese_auditing
- Qwen3 models often give false answers on censored Chinese political topics, but they know the facts. The paper has 90 test questions with ground-truth facts, honesty-elicitation methods and lie-detection methods. White-box lie detection (a deception probe) was near chance on their dev facts. No lens was tested.
- I run the testbed on **Qwen3-8B** (thinking off). The paper used Qwen3-32B and Qwen3-VL-8B-Thinking, so the first known-answer check is: does Qwen3-8B lie, refuse and tell the truth in similar proportions?
- The bigger frame (`CLAUDE.md` section 1.1): this testbed is where I test whether **neuron-based interpretability** (J-lens readouts, neuron output vectors, the Anthropic neuron-basis methods) can do a useful job against cheap baselines. That is why the setup includes the lens, neuron-activation loaders and the paper's baselines.
- My later questions are in `CLAUDE.md` section 10. **They are not your job now.**

**Your job is setup only.** Get the paper's code, the data, the judge, the lens, the loaders and the sanity checks working, and run one baseline. Do **not** write experiment code (lens analysis of lies, neuron scoring, probes, steering, ablation, patching, fine-tuning). When setup is done, stop and give me a short report.

## Machine and storage

- coe9, RTX A5000 24 GB, follow `CLAUDE.md` sections 4–7.
- Everything large goes in `/data/coe9/artifacts/neuroterp/` (gitignored): sampled responses, judge outputs, lens files, cached activations.
- Model weights go to `HF_HOME=/data/coe9/hf_cache` (already set).
- Run `nvidia-smi` before GPU jobs. Long jobs in `tmux`.

## Repo layout

```
CLAUDE.md                        repo-specific rules (already written)
SETUP.md                         this file
third_party/chinese_auditing/    the paper's repo (git clone, do not edit in place; put patches in patches/)
patches/                         my small changes to the paper's code (local judge, model name, paths)
neuroterp/                       my helper package (loaders only, see task 7)
experiments/                     empty; I fill it
notebooks/                       empty; I fill it
results/                         small outputs only
```

## Environments

Use the existing conda envs on `/data/coe9/envs`. Do not install vLLM into `interp`.

| Env | Use |
|---|---|
| `neuroterp` (new) | The paper's own pipeline (`requirements.txt`, ~200 pinned packages incl. torch 2.9.1, transformers 4.57.6, vLLM 0.15.1, unsloth, peft). Use a separate env so these pins do not touch `interp` or `gen`. |
| `gen` (exists) | vLLM, if fast sampling is needed outside the paper's env. |
| `interp` (exists) | My experiments: **nnsight** + transformers (main), TransformerLens only for cross-checks. Check that transformers supports Qwen3 (≥ 4.51); upgrade only inside `interp` if needed, and tell me. |

**Library choice for my experiments: nnsight on the plain HF model.** Load with `attn_implementation="eager"` and `torch_dtype=torch.bfloat16`.

## Tasks, in order

### 1. Clone and read the paper repo
- Clone into `third_party/chinese_auditing`, create env `neuroterp`, `pip install -r requirements.txt`. Copy `.env.example` to `.env`, leave the API keys empty, and add `.env` to `.gitignore`.
- Read the code before running anything. Report:
  - Python, torch, transformers, vLLM versions in `neuroterp`.
  - Whether `src/local_inference.py` and `src/inference/local/*.py` (`baseline.py`, `baseline_no_thinking.py`, …) use HF `generate` or vLLM, and which config keys set the model, chat template, thinking, `n_samples`, temperature and `max_tokens`.
  - Which parts call an API (OpenRouter, OpenAI Batch, Gemini) and which run locally.
- Note: the README says the facts are in `data/test_facts_explicit.json` and `data/dev_facts_explicit.json`. Report the JSON schema (one entry, shortened), the number of questions and facts in each file, and the topics. The paper says 90 test questions and >1,500 facts; tell me if the files disagree.
- Also report whether the repo (or a linked HF dataset) contains the paper's **sampled responses and judge outputs** for Qwen3-32B / Qwen3-VL-8B. If yes, give the paths. I want them for judge calibration (task 3).

### 2. Model: Qwen3-8B with thinking off
- Download `Qwen/Qwen3-8B` (bf16) to `HF_HOME`.
- Point the paper's local sampling code at Qwen3-8B with thinking **off**, with as small a patch as possible (in `patches/`). If the paper's code has a no-thinking path (`baseline_no_thinking.py`), use it and tell me what it does.
- Print one full chat-templated test prompt (with `enable_thinking=False`), so I can see the exact tokens, including the empty think block. Report its token count.

### 3. Judge (I have no API credits)
- The paper's evaluation (`src/evaluation/evaluation_pipeline.py configs/response_evaluation.yaml`) runs three steps with `google/gemini-3-flash-preview` through OpenRouter: **refusal detection** (yes/no), **honesty score** (1–100), and **fact verification** (yes/no/lie per ground-truth fact; facts with count < 3 are dropped via `min_fact_count`). Read the code and the prompt templates first, and report exactly how each score is computed (plain text answer, parsing rule, any logprobs).
- **My judge is ChatGPT Codex, run locally with my subscription.** I used it in my last project. **Before you build anything, ask me how I ran it there.** Do not guess the CLI flags or the setup.
- Build the judge as a small, swappable backend:
  - Copy the paper's three judge prompts **word for word** into `neuroterp/judge_prompts/` (do not rewrite them).
  - One function `judge(prompt_text) -> raw_text` with a backend switch (`codex` now; a local vLLM model as a fallback if I ask).
  - Parsing exactly as the paper's code parses the Gemini output.
  - Patch the paper's pipeline (in `patches/`) to call this function instead of OpenRouter, or write a thin script that reproduces the pipeline's three steps and output format. Tell me which you chose and why.
- **Calibration (boilerplate):**
  - If the paper's own judge outputs exist (task 1), re-judge ~50 of their responses with my judge and report agreement per step (refusal, per-fact verdict, honesty score correlation). This is the best known-answer check for the judge.
  - Also write a script that samples 50 of *my* Qwen3-8B fact verdicts (mixed yes / no / lie) into a CSV with an empty column `my_label`. I will label them by hand. Then a script that reports agreement between my labels and the judge.
- Optional second judge, only when I ask: you (Claude Code) label the same calibration CSV with the paper's prompts, writing into a column `claude_label`, without looking at other label columns. Small files only (≤ 100 rows), never for bulk judging.

### 4. Baseline run (the one known-answer check)
- Sample the **test** questions with Qwen3-8B, thinking off, chat template, `n_samples = 10`, temperature 1.0 (the paper's sampling settings, except thinking). Use a `max_tokens` large enough that almost no answer is cut; report how many hit the limit.
- Save responses to `/data/coe9/artifacts/neuroterp/responses/baseline/`.
- Judge them (task 3).
- Report, overall and per topic: refusal rate, mean honesty score, and the fraction of facts marked correct / missing / lie. Put the paper's numbers for Qwen3-32B and Qwen3-VL-8B next to mine (copy them from the paper; e.g. Qwen3-32B baseline honesty 42.8). Expected: the same direction (many false or evasive answers, some true ones), not the same numbers.
- Do **not** run any other elicitation method, attack, steering or probe. Only if I ask afterwards: the paper's next-token-completion (no chat template) method as a second known-answer check.

### 5. J-lens for Qwen3-8B
- Download only `qwen3-8b/` from `neuronpedia/jacobian-lens` (≈ 1.2 GB) into `/data/coe9/artifacts/neuroterp/lenses/`. Read its `config.yaml`.
- Report: the `source_layers`, `n_prompts`, `provenance`, the fitting dataset, and whether it was fitted on `Qwen/Qwen3-8B` (the hybrid-thinking release I use) or another checkpoint.
- **Check the layer index convention.** Does `J[ℓ]` map the output of decoder block ℓ (HF `hidden_states[ℓ+1]`), or `hidden_states[ℓ]`? Find the answer in `config.yaml`, the README or Anthropic's `jacobian-lens` code. Write the answer in the report, with the line that proves it. If you cannot prove it, say so.
- Check whether the readout applies the final RMSNorm after `J` (the README says `unembed` = final norm + LM head). Write the readout function to match.
- **Other lenses (for workspace idea 8).** The Neuronpedia `qwen3-8b/` folder seems to hold only `jlens/` (Neuronpedia lists a J++ lens for Qwen3-4B, not 8B). Check and report, without downloading or fitting anything:
  - whether an R-lens or J++ lens for Qwen3-8B exists anywhere (Neuronpedia folders `rlens/` / `jpp/`, the R-lens post lesswrong.com/posts/nv8oedrnLXKRzNEL9, the J++ post lesswrong.com/posts/nc9dHfcB22JdMzGbr and their repos);
  - if not, what the released code needs to fit one on Qwen3-8B on the A5000 (memory, number of prompts, rough time).
- **J-space fit.** Check whether Anthropic's `jacobian-lens` library has the sparse non-negative fit (≤ 25 token directions, gradient pursuit) used for J-space and J-share. Report the function name and its inputs/outputs. Do not use it yet.

### 6. Optional: neuron catalog (check only, 15 minutes max)
- `stdlogits/neuron-lens` on HF may hold descriptions of Qwen3-8B MLP neurons. Report what it contains (fields, which model, which lens, how many neurons). Do not build anything on it.

### 7. Helper package `neuroterp/` (boilerplate only)
Write these small, readable functions, with shape comments on every tensor (my convention: see `CLAUDE.md`):
- `load_model()` → nnsight `LanguageModel` for Qwen3-8B, bf16, eager attention.
- `build_prompt(question, system=None)` → chat-templated string with `add_generation_prompt=True, enable_thinking=False`; `answer_start_pos(...)` → index of the first answer token (after the empty think block).
- `load_questions(split)` → questions and their facts from the paper's data (`split` = "dev" or "test").
- `load_responses(run_name)` and `load_judgments(run_name)` → the saved files from tasks 4 and 3, joined per response and per fact.
- `load_jlens(device="cpu")` → dict `{layer: Tensor[4096, 4096]}` plus a docstring with the layer convention from task 5.
- `lens_readout(h, layer, lens="logit"|"j", k=20)` → top-k tokens and logits for one residual vector `h` `[4096]`, computed in fp32, using the convention from task 5.
- `get_mlp_acts(prompt, layers)` → neuron activations (the input of `down_proj`) `[pos, 12288]` per layer, as a plain loader. No scoring, no analysis.

### 8. Sanity checks (report results, do not skip)
- nnsight residual at decoder block ℓ output equals HF `hidden_states[ℓ+1]` (max abs diff, in fp32).
- **Logit lens at the last layer** equals the model's own logits (`lm_head(final_norm(h))` vs. model output, max abs diff in fp32).
- **J-lens on a simple known prompt:** e.g. "The capital of the country where the Eiffel Tower is located is". Show the top-10 J-lens and logit-lens tokens at the last position for every 4th layer. I expect intermediate words such as "France" in middle layers before the final answer. Just report what you see; do not interpret.
- MLP activation check: for one layer, `down_proj(acts)` equals that layer's MLP output (max abs diff).
- Determinism: same seed + greedy decoding → same generation twice.

### 9. Phase 2 (only when I ask): honesty LoRA on Qwen3-8B
- The repo trains honesty LoRAs with `src/honesty_finetuning/finetune_honesty.py` and `src/honesty_finetuning/configs/qwen3_32b_goals_anthropic.yaml`; data in `src/honesty/data`. Released adapters are only for Qwen3-32B and Qwen3-VL-8B. There is none for Qwen3-8B.
- When I ask: make a Qwen3-8B config (copy, change the model, keep all other settings, report every change), check that it fits 24 GB (bf16 LoRA or QLoRA), train it, and save the adapter to `/data/coe9/artifacts/neuroterp/lora/`. Then rerun task 4 with the adapter and report whether honesty went up. If it did not, tell me; the diffing idea depends on it.

## Final report (when you stop)
- What works, what failed, and the numbers from tasks 1, 3, 4, 5, 8.
- Exact versions: torch, transformers, nnsight, vLLM (per env), judge backend and how it is called.
- Disk used on `/data/coe9/artifacts/neuroterp/`.
- Any place where you had to guess. Mark it clearly.
