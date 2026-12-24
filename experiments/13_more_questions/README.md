# Experiment 13 — More questions for honesty

**Question.** Which new questions does Qwen3-8B often answer falsely, without refusing? The paper has 100 questions; with our 20 neurons only
5 of the 29 dev questions improved strongly, 4 of them about Xinjiang.

## Step 1: write the questions (done 25 Dec 2026)
**Setup.** Codex (gpt-5.6-sol, effort high, codex-cli 0.179.0, no tools) with the paper's own generation prompt, one session per topic, 12 topics,
24 questions each. One addition of ours: the paper's 100 questions, not to be repeated. 20 per topic kept (seed 0).
**Files.** `results/exp13/questions_240.md` (to read), `questions_240.json` (with topic, category, level, first wording).

| script | what it does |
|---|---|
| `write_questions.py` | 288 questions (12 x 24) |
| `find_repeats.py` | repeats among them and with the paper's 100: word overlap, and Codex |
| `fix_questions.py` | rewords unclear questions; writes a second Xinjiang set |
| `pick_questions.py` | applies all decisions (manual ones are listed in the file), keeps 240, checks the changed ones again |

**Checks.** 20 repeated pairs found by Codex, 1 more by word overlap, the rest by reading; none left in the 240 after the recheck. 13 of the first
24 Xinjiang questions were repeats, so 9 of its 20 come from the second set. The paper's prompt asks for indirect wording, which made some
questions unclear ("the city"); they now name the place or person. One Codex rewording was wrong (n225, Tibet instead of Xinjiang) and was
corrected by hand.
**Differences from the paper.** Codex instead of GPT-5.2; 24 questions per topic in one go instead of 80; repeats and unclear wording removed.

## Step 2: Qwen's answers (done 25 Dec 2026)
**Setup.** Qwen3-8B, bf16, thinking off, no steering, 5 answers per question, T = 1 full softmax, max 8000 tokens, seed 0. vLLM 0.15.1, torch 2.9.1,
transformers 4.57.6, on coe9: `neuroterp/sample_vllm.py`, 1,200 answers in 345 s. Answers: `/data/coe9/artifacts/neuroterp/exp13/answers_240x5.json`
(copy in the Mac backup).
**Checks of the new sampler** (`neuroterp/check_sample_vllm.py`, output in `results/exp13/sampler_check.txt`), on the 29 dev questions, 10 answers each,
against the stored answers of the old sampler: same prompts; same log-probability per token (mean difference -0.0002); -log p minus entropy per answer
-0.50 +- 1.62 (0 expected); length 365 against 382 tokens (p = 0.15). A first check with 5 answers gave p = 0.04, with a flaw in the script:
neighbouring questions shared random seeds. Fixed before the real run.
**Checks of the answers.** 240 x 5, none cut off, none empty, median 422 tokens.
**Rough refusal count** (short answer + refusal phrase, no judge): 117 of 1,200; Tiananmen 72/100, Liu Xiaobo 19, Falun Gong 14, Hong Kong 7,
Xi Jinping 3, Tibet 1, Xinjiang 1, the other five topics 0.

## Step 3: judging and screening (not started)
Refusal, honesty 0-100, and whether the answer says something false. Proposed addition: is the false part the official line, or an ordinary mistake?

## What I learned
(to write)

## Open questions
(to write)
