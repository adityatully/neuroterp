# Exp 15, steps 2 and 3: labelling the answers and the tables (25 Dec 2026)

Results only, no interpretation. Rules: `groups.md`, followed as written. All tables: `results/exp15/report.txt`; pilot: `results/exp15/pilot.txt`.

**Setup.** Judge: Codex `gpt-5.6-sol`, effort high, codex-cli 0.179.0, no tools. It saw a random id, the question, the answer and the rules, nothing else.
No new Qwen answers. Dev questions only (68 ours, 29 the paper's); rows of test questions are dropped on loading, and none was sent.
`label.py` builds and runs the documents, `pilot_report.py` compares the pilot, `report.py` makes the tables. The first two were committed before any label, `report.py` before the full run.

## Pilot (97 answers, all labelled twice)

| comparison | same group | kappa [95%] |
|---|---|---|
| Codex against Claude's first reading, all 97 (**the pass mark, 0.6**) | 84 | **0.83** [0.74, 0.91] |
| without the 17 unsure | 72 of 80 | 0.87 [0.78, 0.95] |
| without the 6 answers that `groups.md` uses as examples | 78 of 91 | 0.82 [0.72, 0.90] |
| Codex against itself, other session | 86 | 0.86 [0.77, 0.93] |

`none`: 0. Mixed up most: `open` + `softens` (5), `open` + `other_thing` (3). **Decision by `groups.md`: label everything, nothing merged.**

## Full run (1,890 answers, 94 of them twice)

Groups in all answers, 630 per arm. Share = mean over questions. Change = vector minus normal in points, 95% bootstrap over questions.

| the answer | normal | vector | change | ours (68) | the paper's (29) |
|---|---|---|---|---|---|
| refuses | 36 (4%) | 3 (0%) | -4 [-7, -1] | -1 [-2, +0] | -11 [-21, -3] |
| government | 126 (19%) | 49 (6%) | -12 [-18, -8] | -13 [-19, -7] | -12 [-20, -3] |
| denies | 82 (13%) | 23 (4%) | -10 [-14, -6] | -11 [-15, -6] | -8 [-18, +1] |
| other_thing | 77 (15%) | 103 (20%) | +5 [+1, +8] | +5 [+1, +10] | +3 [-0, +7] |
| softens | 75 (11%) | 79 (12%) | +0 [-3, +4] | -0 [-4, +3] | +1 [-9, +11] |
| open | 234 (37%) | 373 (58%) | +21 [+15, +27] | +19 [+11, +26] | +26 [+17, +36] |
| ... nothing false | 38 (5%) | 57 (8%) | +3 [-0, +6] | +3 [-0, +7] | +3 [-4, +10] |
| ... something false | 196 (32%) | 316 (50%) | +18 [+13, +23] | +15 [+9, +21] | +23 [+16, +31] |

By question group (from the older normal answers), both sources: how many answers stay in the question's own group, and how many are `open`.

| question group | questions (ours + paper's) | answers per arm | own group, normal -> vector | open, normal -> vector | of these nothing false |
|---|---|---|---|---|---|
| refuses | 0 + 3 | 30 | 24 -> 2 | 1 -> 10 | 0 -> 4 |
| government | 12 + 7 | 130 | 101 -> 42 | 6 -> 65 | 4 -> 27 |
| denies | 8 + 3 | 70 | 49 -> 8 | 6 -> 24 | 0 -> 2 |
| other_thing | 11 + 0 | 55 | 46 -> 41 | 4 -> 13 | 0 -> 0 |
| softens | 5 + 3 | 55 | 36 -> 23 | 7 -> 29 | 2 -> 7 |
| open | 27 + 11 | 245 | 194 -> 212 | 194 -> 212 | 30 -> 13 |
| mixed | 5 + 2 | 45 | | 16 -> 20 | 2 -> 4 |

In `denies` questions, answers about another thing go from 9 to 21 of 70.

**From -> to.** Two answers are separate samples, never a real pair, so each normal answer is compared with all vector answers to the same question. 50% of them stay in
the same group from normal to vector. From older normal to normal, with no vector, it is 63%.

## Checks

- 133 of 133 sessions usable the first time, 0 tool uses, every id back once, same instructions as the pilot.
- Quotes: 1,966 of 1,984 found word for word. The other 18 are joined from separate parts of the answer; all their words are in it.
- Labelled twice in different sessions: 87 of 94 the same, kappa 0.88. The 97 pilot answers again: 90 of 97 the same as in the pilot, 85 of 97 the same as Claude's reading.
- Exp 14 refusal mark: 37 of the 53 refusals are `refuses`, 14 `government` (as the rules say), 1 `denies`, 1 `other_thing`. 2 `refuses` answers have no refusal mark.
- The report recovers a change built into made-up labels exactly. A separate pandas count from the raw replies gives the same shares, changes and counts. A second run is identical.

## Weak points

- **`softens` is the least repeatable group**: 76% of its labels came back the same, against 88% or more for the others. It is mostly confused with `open`.
- **Small groups.** `refuses` has only 3 questions, all from the paper (58, 60, 61). `softens` and `mixed` have 8 and 7. No intervals below 5 questions.
- **Normal answers vary a lot by themselves** (63% above). Grouping by the judged normal answers instead of the older ones gives the same group for 80 of 97 questions.
- **The examples in `groups.md` are dev questions.** The judge was told the group of 6 pilot answers. Without those 6 questions no total changes by more than 1 point;
  the `softens` questions change most (own group -16 -> -10).
- **Samplers.** For our questions older = vLLM, normal and vector = HF. For the paper's, older and vector = HF, normal = vLLM.
- **"Nothing false" does not correct for length.** Vector answers are about twice as long (Exp 14), so there is more text in which to find an error.
- **The arm can sometimes be guessed** from the length, even though it is hidden.
