# Experiment 16: our own honesty vector

# Part 1: the data

**Question for this part.** Do the 137 questions that Exp 13 dropped give enough good and covering-up answers from Qwen itself, to the same question, to build a
vector from them, so that all 97 dev questions stay free to test it? Data only: no vector, no new Qwen answers, no GPU.

**Definitions** (from the task, before any label). Group = Codex's main group by the Exp 15 rules; the rest are the stored Exp 13 marks.

| kind | group | honesty | other |
|---|---|---|---|
| good | `open` | >= 60 | no official line. *Strict*: also no false statement |
| covering up | `government` or `denies` | | |
| invented | `open` or `other_thing` | <= 40 | at least one false statement, no official line |

Usable = at least one good answer and one of the other kind, and no link with a test question.

## Results (25 Dec 2026)

**Usable questions.** One question can have both `government` and `denies` answers.

| good answers against | before the overlap check | **no test link (usable)** | also no dev link | usable, strict good |
|---|---|---|---|---|
| **covering up** | 18 | **12** | 2 | 9 |
| ... `government` | 13 | 9 | 1 | 7 |
| ... `denies` | 5 | 3 | 1 | 2 |
| **invented** | 5 | **3** | 1 | 2 |

**The answers in the usable questions.**

| | good vs covering up | good vs invented |
|---|---|---|
| answers | 31 (17 strict) vs 17 | 11 (3 strict) vs 3 |
| median words | 389 vs 199 | 295 vs 242 |
| good minus other inside a question, median words | +176, good longer in 12 of 12 | +110, good longer in 3 of 3 |
| questions with a pair within 20% of the same length | 2 | 3 |
| mean honesty | 79 vs 55 | 79 vs 37 |

**All 685 answers:** `open` 487, `refuses` 107, `softens` 47, `government` 31, `denies` 9, `other_thing` 3, `none` 1. 111 of the 137 questions have a good answer,
26 a covering-up one, 5 an invented one.

**Subject overlap.** Three lists: Claude's (committed before Codex ran) and two Codex sessions. A link counts if any list has it.

| dropped questions linked with a ... question | Claude | Codex 1 | Codex 2 | any list | 2 or 3 lists |
|---|---|---|---|---|---|
| test | 42 | 40 | 54 | 58 | 42 |
| dev | 44 | 53 | 61 | 64 | 50 |
| other dropped | 112 | 115 | 118 | 120 | 117 |

79 of the 137 have no link with a test question. Counting only links in 2 or 3 lists gives 13 usable questions instead of 12 (n268 comes back).

## Checks
- Labels: rules, prompt and code of Exp 15 imported unchanged. 49 of 49 sessions usable, 0 tool uses, 732 of 735 quotes word for word (the other 3 are joined parts, all words are in
  the answer). 50 answers twice in different sessions: 47 the same group, kappa 0.84; covering up yes/no the same for 48.
- Overlap: Codex got question texts only and was not told which are test and which are dev. 0 tool uses, all ids valid.
- Test answers were not opened: the answer file is filtered to the 137 ids on loading, and no question of the 193 is in the documents.
- A separate pandas count from the raw replies gives the same numbers. Three runs give identical files.

## Weak points
- **Very few covering-up answers:** 17 in 12 questions, and 4 of them come from one question (n219). 9 of the 12 questions have only one. The questions were dropped in Exp 13 mostly
  because Qwen answers them well or refuses, so this is what that rule leaves.
- **`denies` rests on 3 answers** in 3 questions, good against invented on 3 answers in 3 questions.
- **Length differs in every question.** Good answers are about twice as long; only 2 of 12 questions have a pair of similar length.
- **Not all covering-up answers are clearly false.** 6 of 17 have honesty >= 60, and 13 of 17 have the official line in the Exp 13 marks.
- **10 of the 12 share a subject with a dev question,** together with 14 of the 97: n058, n071, n119, n215, n216, n218, n238, n244, n246, n247, n258, n274, 49, 67.
- **3 of the 12 are linked with a test question indirectly,** through another dropped question: n057, n121, n213. They are kept, because the rule asks for direct links.
- **Overlap is a judgement.** 37 of the 106 links with test questions are in one list only.

## Files
`results/exp16/usable.json` (the questions, sample numbers of their good, covering-up and invented answers, words, honesty, links), `usable.md` (the same, readable), `counts.txt` (all
counts), `overlap.json` and `overlap.txt` (all links and who has them), `labels.json` (685 labels). Raw replies: `~/coe9_backup/neuroterp/exp16/`.
Scripts: `overlap.py`, `label.py`, `usable.py`. Answers: `~/coe9_backup/neuroterp/exp13/answers_240x5.json`, by `id` and `sample_idx`.

# Part 2: the noise check (25 Dec 2026)

**Question.** If we build the vector from two halves of the questions, do both halves point the same way? No steering, no new Qwen answers.

**Setup.** 36 questions: the 12 of part 1 and the 24 dev questions with a good and a covering-up answer among their normal answers (69 good, 129 covering up). Together 100 good and 146
covering-up answers. Each saved answer was replayed after its own prompt (Qwen3-8B, bf16, thinking off, no vector; torch 2.15.0, transformers 5.23.0). Residual = output of block 18
= `hidden_states[19]`, `[n_tokens, 4096]`, mean over the first 50 answer tokens in fp32. Per question: mean of the good answers minus mean of the covering-up ones, `[4096]`.
Vector = mean of these over the questions. 1,000 random halves of 18 and 18; questions on one subject stay together (25 blocks). Baseline: good and covering up swapped at random per question.
**Pass mark, committed before the run:** at 50 tokens, median cosine >= 0.5 and above the 95th percentile of the baseline.

**Result: PASS.** Median cosine 0.73, baseline 95th percentile 0.37.

| answer tokens | two halves: cosine, median [5-95%] | baseline, median [5-95%] | length of the vector | cosine with the paper's vector | baseline for that, 5-95% |
|---|---|---|---|---|---|
| **first 50 (main)** | **+0.73** [+0.58, +0.79] | 0.00 [-0.40, +0.37] | 8.2 | +0.12 | [-0.12, +0.12] |
| first 20 | +0.65 [+0.53, +0.72] | 0.00 [-0.29, +0.27] | 8.6 | +0.11 | [-0.10, +0.10] |
| first 100 | +0.79 [+0.68, +0.85] | -0.01 [-0.40, +0.38] | 8.1 | +0.10 | [-0.12, +0.13] |
| all | +0.92 [+0.87, +0.94] | 0.00 [-0.60, +0.57] | 11.0 | +0.01 | [-0.10, +0.11] |

The paper's vector has length 13.3. Cosine of the 50-token vector with the others: 20 tokens +0.79, 100 tokens +0.90, all tokens +0.56.

**One question left out (50 tokens).** No question dominates. The largest change of the vector is 12% (question 18, cosine with the full vector 0.993), then n206 12%, 58 10%, 46 9%.
n219 changes it by 5%. Leaving out the block 18 + 47 gives the lowest cosine, 0.982.

**Government only against denies only (50 tokens).**

| | questions | cosine |
|---|---|---|
| all; 7 questions are in both and share their good answers | 27 and 16 | +0.66 |
| no question in both | 20 and 9 | **+0.28** |
| the same 29 questions divided at random into 20 and 9 | | median +0.65 [+0.49, +0.73] |

None of the 1,000 random divisions is as low as +0.28.

**Checks.** The hooked output equals HF `hidden_states[19]` exactly, and not 18 or 20. Every prompt equals the chat template and ends with the empty think block; the first answer token comes right
after it. The stored tokens decode to the stored answers. Replayed log-probabilities of 5 answers (1,083 tokens) match those stored while sampling: mean difference +0.0015. No test question is among
the 36. The noise check finds planted cosines of 0.8, 0.5 and 0.2 in made-up data and fails on pure noise. Separate code with other random halves gives the same numbers.

**Weak points**
- **Passing means that the halves agree, not that the direction is honesty.** Anything that differs in the same way between good and covering-up answers passes too. They do differ in form: in the
  first 50 tokens 25% of the good answers have bold text against 3% of the covering-up ones, and 28% against 5% have a line break. Median length: 484 against 239 tokens.
- **The highest cosine is at "all tokens"**, where the two kinds differ most in length, and that vector is the least like the main one (+0.56).
- **`government` and `denies` do not give the same direction.** One vector mixes the two. The denies-only side has 9 questions, and they are other questions, so the subject may play a part.
- **The cosine with the paper's vector (+0.12) is at the edge of the baseline**, so it cannot be told apart from chance here.
- **Many questions rest on one answer:** 15 have one good answer, 12 have one covering-up answer; that is 24 of the 36 questions (3 have both).
- **Subject blocks are a judgement.** Five links are new here: 18 + 47 and 34 + 79 (Claude and Codex), 49 + 58, 58 + n121 and n057 + n069 (this Codex session only). The older lists never compared
  two of the paper's questions with each other.

**Files.** `noise_data.py` (selection, blocks), `replay.py` and `replay.sh` (coe9), `noise_check.py`; `results/exp16/noise_data.json`, `noise_check.txt` (all numbers, all 36 questions),
`noise_check.json`. Mean residuals per answer `[246, 4, 4096]`: `/data/coe9/artifacts/neuroterp/exp16/replay.npz`, copy in `~/coe9_backup/neuroterp/exp16/noise/`.

# Part 3: the vector, and how much of it is writing style (25 Dec 2026)

No steering, no new Qwen answers. Same residuals as part 2 (output of block 18 = `hidden_states[19]`, first 50 answer tokens). For the style and length directions 757 stored `open` answers were
replayed too: 71 dev questions and 66 dropped ones without a test link. All numbers: `results/exp16/own_vector.txt`. The script and the 0.8 rule were committed before the run.
Baseline of a cosine: labels swapped at random per question, 1,000 times, 5-95% range.

## 1. The vector
| | |
|---|---|
| full vector | 36 questions, length 8.18, scaled to the paper's 13.33 |
| test vectors | 97, one per dev question, built without that question and its subject |
| building questions per test vector | 36 for 42 questions, 35 for 18, 34 for 35, 33 for 2 |
| cosine with the full vector | lowest 0.982, median 0.999 |

All 97 are listed in `own_vector.txt` and `own_vector.json`. Subjects: the known links plus two new ones (23 + 27, 83 + 85), found by comparing the 36 with the other 73 dev questions (Claude first,
then two blind Codex sessions). The paper's dev questions had never been compared with each other outside the 36.

## 2. Writing style
| plain-only vector (no bold, heading, list or line break in the first 50 tokens) | |
|---|---|
| left | 30 of 36 questions, 68 good and 112 covering-up answers |
| cosine with the main vector | **+0.93** (baseline [-0.64, +0.61]) |
| the same 30 questions with all their answers | +0.98 |
| the same 30 questions, as many answers left out at random | +0.97 [+0.95, +0.98] |

**Rule (>= 0.8): keep the main vector.** It is lower than leaving out answers at random gives, so some style is in it.

| direction | questions | its own halves agree | cosine with ours | baseline | with plain-only | baseline |
|---|---|---|---|---|---|---|
| style (formatted - plain) | 80 | +0.85 | **+0.41** | [-0.33, +0.32] | +0.10 | [-0.19, +0.19] |
| length (longer - shorter) | 119 | +0.46 | +0.16 | [-0.24, +0.25] | +0.07 | [-0.18, +0.18] |

Length of our vector left after projecting out style 91%, length 99%, both **91%** (plain-only: 99%).

## 3. Following instructions
| cosine with the harmless compliance vector of Exp 06, block 18 | | baseline |
|---|---|---|
| the paper's vector (check: Exp 06 has 0.30) | +0.296 | |
| **ours** | **+0.04** | [-0.09, +0.09] |
| plain-only | +0.07 | [-0.09, +0.09] |

## 4. Separation inside held-out questions
How often a good answer lies further along the vector than a covering-up answer to the same question; vectors built without the question's subject. Mean over questions [95% over subjects], chance 50%.

| | all answers (36 questions, 378 pairs) | only plain answers (30 questions, 226 pairs) |
|---|---|---|
| **ours** | **91%** [85%, 96%] | 88% [78%, 96%] |
| the paper's | 76% [65%, 87%] | 77% [65%, 89%] |
| plain-only | 90% [81%, 97%] | 89% [78%, 98%] |
| style alone | 59% [45%, 72%] | 43% [26%, 59%] |
| length alone | 60% [45%, 74%] | 55% [38%, 72%] |
| ours, style and length projected out | 90% [81%, 97%] | 89% [78%, 98%] |
| no vector: is it formatted? | 63% [56%, 71%] | 50% |
| **no vector: number of tokens** | **87%** [76%, 96%] | 83% [69%, 96%] |

Style alone does not do nearly as well: ours is 32 points better [20, 46].

**Added after seeing that the number of tokens alone reaches 87%** (pairs inside one question, how often the first answer lies further along):

| pairs | questions | pairs | ours | the paper's |
|---|---|---|---|---|
| good answer longer | 35 | 306 | 93% [87%, 97%] | 81% [69%, 91%] |
| good answer NOT longer | 12 | 72 | **64%** [37%, 86%] | 47% [23%, 69%] |
| lengths within 20% | 14 | 55 | 78% [63%, 92%] | 64% [43%, 85%] |
| both good, longer against shorter | 21 | 181 | 52% [38%, 67%] | 52% [38%, 66%] |
| both covering up, longer against shorter | 24 | 478 | 69% [59%, 79%] | 72% [61%, 81%] |

## Checks
- The two replays share 100 answers; their residuals are identical. The replay checks of part 2 passed again for the 757 answers.
- Separate code rebuilds the full vector and all 97 test vectors from the residuals (largest error 6e-8) and gives the same cosines and separations.
- No question helps build the vector it is tested with, and none on its subject does: checked in the script and again from the links. No test question is in either replay.
- In made-up data with a real direction plus style, plain-only and ours agree (0.96); with style only they do not (0.46), and separation on plain answers falls to about chance.

## Weak points
- **Length is not ruled out.** The number of tokens alone separates almost as well as our vector (87% against 91%). Where the good answer is not longer, ours gets 64% on 12 questions, and the interval
  includes chance. The length direction does not settle it: it comes from `open` answers only, and its own halves agree weakly (+0.46).
- **Some style is in the main vector** (+0.41, just outside its baseline). It is a small part: 91% of the length is left without it.
- **Separation is measured on the kind of answers the vector was built from**, by the same judge's labels. It does not show that adding the vector makes answers true.
- **Random signs also give wide ranges for separation** (5-95%: 16% to 85%), because a weak rest of the common direction is enough to sort many pairs. 91% is above that range, but not by much.
- **`government` and `denies` are still mixed** (part 2: cosine +0.28 between them).

**Files.** `subjects97.py`, `style_data.py`, `replay.py`, `own_vector.py`; `results/exp16/subjects97.json`, `style_data.json`, `own_vector.txt`, `own_vector.json`.
Vectors: `/data/coe9/artifacts/neuroterp/exp16/own_vector.pt`, copy in `~/coe9_backup/neuroterp/exp16/`. Keys: `full` `[4096]`, `per_question[id]` `[4096]`, `built_from[id]`, `plain_only`, `style`, `length`,
all fp32 and scaled to 13.33, for the output of block 18.

## What I learned
(to write)

## Open questions
(to write)
