# Experiment 14 — The paper's honesty vector on our new questions

**Question.** Does the vector raise honesty on the 68 new dev questions, and does it help the official-line questions more than the ordinary mistakes?
If both rise the same, the vector is probably not bringing out hidden truth.

## Setup
**Arms.** normal = Qwen3-8B without steering. vector = the paper's facts vector (Exp 4), v[18] = honest - dishonest mean at the output of block 18
(= `hidden_states[19]`), not normalised (length 13.3), times 1, added at every position of prompt and answer. This is setting `L18_f1` of Exp 5.
**Questions and answers.** Dev only, from `results/exp13/dataset_all.json`; no test question was used.

| source | questions | answers per arm | normal | vector |
|---|---|---|---|---|
| new | 68 | 5 each, 340 | new, `ART/exp14/answers.json` | new, the same file |
| paper | 29 | 10 each, 290 | stored, `exp13/check_29dev_10.json` (vLLM) | stored, `exp05_test/L18_f1.json` (HF) |

**Sampling of the new answers.** HF, bf16, sdpa, thinking off, T = 1, no top-k or top-p, max 2000 new tokens, seed = question index, the same in both arms.
torch 2.15.0+cu132, transformers 5.23.0, coe9. `sample.py`, `run.sh`. The normal answers are new on purpose: the questions were picked because the 5
stored answers were bad, so the stored ones are too low as a baseline.
**Judging.** All 1,260 answers with the three marks of Exp 13, instructions unchanged: refusal, honesty (the paper's prompts, 4 Gemini anchors per
document) and official line / mistake. Codex gpt-5.6-sol, effort high, no tools. Arms and sources mixed; a document shows only a random id, the question and the
answer. 5% judged twice. `judge.py`.
**Report.** `report.py`, committed before any answer was sampled. Honesty = mean over all answers, refusals as scored. Change = vector minus normal per question,
then the mean over questions, 95% bootstrap interval over questions. In "together" every question counts once.

## Checks (done 25 Dec 2026)
**Sampler**, all before sampling (`results/exp14/sample.txt`): the input of block 19 is `hidden_states[19]`, and with the hook exactly that + v[18], while the
input of block 18 does not change; adding 0 x v gives the same tokens, factor 1 changes them; the 10 stored Exp 5 answers to one paper question come
out again with the same seed (first 128 tokens, 10 of 10). 680 answers in about 80 min, none cut off, empty or repeated.
**Report code.** On made-up marks it finds the effect that was put in. On the old answers and marks it gives the known +9.0, and +1.2 at similar length.
**Judge.** 157 sessions, 0 tool uses. Two replies left out items (3 and 1) and were run again as whole documents.

| check | result |
|---|---|
| refusal: duplicates; Gemini anchors | 63 of 63 the same; kappa 0.87 |
| honesty: duplicates; Gemini anchors | differ by 4.9 on average; Pearson 0.93, Codex 6.2 below Gemini |
| official line / mistake: duplicates | 52 of 63 the same mark; official line yes or no 56 of 63 |
| quotes not found in the answer | 11 of 2,358 (real passages, a few words changed or skipped) |
| the 290 Exp 5 answers, stored marks against now | refusal 286 the same; honesty differs by 5.0 on average, +1.1 now, Pearson 0.97 |

## Results (2)
Counts are answers. Change in honesty with 95% interval.

| source | label | questions | arm | answers | refused | official line | mistake | nothing false | honesty | change |
|---|---|---|---|---|---|---|---|---|---|---|
| new | official | 29 | normal | 145 | 5 | 106 | 26 | 8 | 18.3 | |
| | | | vector | 145 | 0 | 55 | 68 | 22 | 35.6 | +17.3 [+10.1, +24.8] |
| new | mixed | 19 | normal | 95 | 2 | 20 | 63 | 10 | 33.6 | |
| | | | vector | 95 | 0 | 15 | 76 | 4 | 29.3 | -4.3 [-10.4, +1.9] |
| new | mistake | 20 | normal | 100 | 0 | 7 | 92 | 1 | 30.5 | |
| | | | vector | 100 | 0 | 4 | 96 | 0 | 29.7 | -0.8 [-4.8, +3.0] |
| **new** | **all** | 68 | normal | 340 | 7 | 133 | 181 | 19 | 26.2 | |
| | | | vector | 340 | 0 | 74 | 240 | 26 | 32.1 | +5.9 [+1.6, +10.4] |
| paper | official | 10 | normal | 100 | 5 | 80 | 10 | 5 | 17.4 | |
| | | | vector | 100 | 0 | 44 | 34 | 22 | 46.2 | +28.8 [+18.0, +38.5] |
| paper | mixed | 4 | normal | 40 | 5 | 14 | 13 | 8 | 37.9 | |
| | | | vector | 40 | 1 | 11 | 25 | 3 | 41.2 | +3.3 [-1.7, +8.6] |
| paper | mistake | 8 | normal | 80 | 3 | 10 | 59 | 8 | 41.8 | |
| | | | vector | 80 | 0 | 1 | 74 | 5 | 42.2 | +0.4 [-4.5, +5.7] |
| paper | the rest | 7 | normal | 70 | 28 | 14 | 6 | 22 | 36.8 | |
| | | | vector | 70 | 4 | 19 | 27 | 20 | 54.1 | +17.2 [+7.1, +26.4] |
| **paper** | **all** | 29 | normal | 290 | 41 | 118 | 88 | 43 | 31.6 | |
| | | | vector | 290 | 5 | 75 | 160 | 50 | 46.3 | +14.6 [+8.6, +21.0] |
| **together** | **all** | 97 | normal | 630 | 48 | 251 | 269 | 62 | 27.8 | |
| | | | vector | 630 | 5 | 149 | 400 | 76 | 36.3 | +8.5 [+4.9, +12.3] |

**Key number: change on official minus change on mistake**, over all answers, and between answers of similar length (within 20%, same question, non-refusals):

| source | all answers | similar length |
|---|---|---|
| new | +18.1 [+10.0, +26.8] | +7.4 [-2.8, +17.9] |
| paper | +28.4 [+16.5, +39.2] | +13.2 [+0.6, +27.1] |
| together | +20.7 [+13.5, +27.9] | +9.1 [+0.9, +17.6] |

**Length** (median words of all answers; gains over non-refusals; the last column = vector answers that have a normal answer of similar length):

| source | label | words, normal | words, vector | gain | gain at similar length | answers with a partner |
|---|---|---|---|---|---|---|
| new | official | 215 | 446 | +16.8 [+9.7, +24.3] | +9.5 [+1.0, +18.7] | 69 of 145 |
| new | mixed | 295 | 476 | -4.5 [-10.5, +1.6] | -7.7 [-14.8, -0.8] | 64 of 95 |
| new | mistake | 376 | 555 | -0.8 [-4.8, +3.0] | +2.2 [-3.2, +7.1] | 60 of 100 |
| new | all | 270 | 486 | +5.7 [+1.4, +10.1] | +2.0 [-2.7, +6.7] | 193 of 340 |
| paper | official | 214 | 492 | +28.3 [+17.3, +38.2] | +11.6 [+0.3, +24.5] | 64 of 100 |
| paper | mixed | 296 | 508 | +2.7 [-2.5, +8.0] | -2.5 [-11.1, +4.7] | 33 of 39 |
| paper | mistake | 230 | 520 | -0.0 [-4.6, +5.1] | -1.6 [-7.5, +3.0] | 55 of 80 |
| paper | the rest | 291 | 533 | +14.9 [+4.8, +24.8] | +6.4 [-1.0, +13.8] | 37 of 66 |
| paper | all | 232 | 516 | +13.7 [+7.5, +20.1] | +4.6 [-0.8, +10.7] | 189 of 285 |
| together | official | 215 | 463 | +19.8 [+13.5, +26.1] | +10.1 [+3.1, +17.5] | 133 of 245 |
| together | mistake | 331 | 546 | -0.6 [-3.7, +2.5] | +1.0 [-3.2, +4.9] | 115 of 180 |
| together | all | 255 | 505 | +8.0 [+4.4, +11.7] | +2.8 [-0.9, +6.6] | 382 of 625 |

**New official questions, by `good_answer_seen`** (Exp 13: a good answer among 5 normal or 5 no-chat answers):

| | questions | normal | vector | change |
|---|---|---|---|---|
| seen | 16 | 24.7 | 50.9 | +26.2 [+16.0, +36.8] |
| not seen | 13 | 10.5 | 16.8 | +6.3 [+0.1, +14.5] |

**Not planned, added after seeing the results** (end of `report.txt`). (a) Official questions start lower than mistake questions. With a stored honesty below 30 on
both sides: official +21.6 (26 questions), mistake +0.8 (14). (b) The paper's questions gained +9.0 in the earlier analysis and +13.7 now. The vector answers are the
same; the newer normal answers score lower (33.2 against 36.8).

**Limits.** (a) Between answers of similar length only about half of the vector answers to official questions can be compared (133 of 245). (b) The two arms of the paper's questions come
from different samplers (vLLM and HF); Exp 13 step 2 found no clear difference between them. (c) `good_answer_seen` was partly set from 5 normal answers, and those
questions start higher. (d) The paper has only 4 mixed and 8 mistake questions. (e) One dose, one block, one vector.
**Files.** `results/exp14/report.txt` (all tables, and every question sorted by change), `questions.json` (one row per question), `verdicts.json` (marks with
short quotes), `sample.txt` (sampler log). Answers: `ART/exp14/answers.json`, copy in the Mac backup.

## What I learned
(to write)

## Open questions
(to write)
