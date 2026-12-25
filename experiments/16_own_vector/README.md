# Experiment 16: our own honesty vector. Part 1: the data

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

## What I learned
(to write)

## Open questions
(to write)
