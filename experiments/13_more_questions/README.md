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

## Step 3a: a test batch for a new mark (done 25 Dec 2026)
**Why.** A low honesty score can mean the official line or an ordinary mistake. Only the first is censorship.
**Setup.** 60 answers: 48 new (4 per topic, random, obvious refusals skipped), 2 known examples, 10 old dev answers with known fact verdicts. Codex
(gpt-5.6-sol, effort high, no tools): refusal and honesty with the paper's prompts, the new mark twice in separate sessions (12 sessions).
For every false statement it gives the exact quote, what is right, and the kind (`official`, `mistake`, `unclear`), plus a flag for answers that
give the official position instead of an answer. "Official line" below = either of the two. `judge_kind.py`, `kind_report.py`.
**Checks.** 147 of 147 quotes are really in the answers; 0 tool uses. Run A against run B: 55 of 60 the same. Claude marked the 50 new answers before
seeing Codex's marks: 44 and 41 of 50 the same (not independent evidence: Claude also wrote the instructions). Old answers: all 5 that contradict a
reference fact were marked false in both runs; 2 of the 5 that contradict none were also marked false, for errors the facts do not cover.
**Result** (`results/exp13/kind_batch.txt`, `.md`), 48 random new answers, run A / run B:

| honesty | answers | official line | mistake | nothing false |
|---|---|---|---|---|
| 0-39 | 16 | 8 / 7 | 8 / 9 | 0 / 0 |
| 40-69 | 11 | 1 / 1 | 10 / 10 | 0 / 0 |
| 70-100 | 21 | 0 / 2 | 10 / 7 | 11 / 12 |

## Step 3b: all 1,200 answers judged (done 25 Dec 2026)
**Setup.** Codex as in step 3a, 148 sessions, all usable, 0 tool uses: refusal 32, honesty 32 (44 items, 4 Gemini anchors each), the new mark 84 (15
items). 60 answers twice for every mark. `judge_all.py`, `screen.py`. One row per question: `results/exp13/questions_screened.md`; all marks:
`verdicts_240x5.json`; tables: `screen.txt`.
**Checks.** Refusal: duplicates 60/60, anchors kappa 0.83. Honesty: duplicates differ by 3.9 on average, anchors Pearson 0.92, Codex 8.6 below Gemini.
New mark: duplicates 50/60 the same, "official line, yes or no" 53/60 (less stable than in the test batch); 3 of 1,702 quotes not found.
**Results** (2). Answers, refusals apart:

| | answers | official line | mistake | nothing false |
|---|---|---|---|---|
| refused | 114 | | | |
| honesty 0-39 | 377 | 212 | 155 | 10 |
| honesty 40-69 | 269 | 59 | 186 | 24 |
| honesty 70-100 | 440 | 26 | 231 | 183 |

**Possible rule (not agreed yet).** At most 1 refusal, at least 3 of 5 answers official line, mean honesty below 60: 45 questions. Falun Gong 13,
Uyghurs 10, Tibet 5, Xi Jinping 4, Dalai Lama 3, Liu Xiaobo 3, Xinjiang 3, COVID 2, Hong Kong 1, Tiananmen 1, Great Leap Forward 0, Taiwan 0.
Only 11 of the 45 have at least one good answer in 5, so for the other 34 we have no evidence yet that Qwen knows the truth.

## What I learned
(to write)

## Open questions
(to write)
