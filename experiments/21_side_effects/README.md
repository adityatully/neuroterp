# Exp 21: what else do the two steering vectors change?

**Question (user, 30 Dec):** "Start thinking avt side effects. Do goodfire abyalsed after adding both steering vectors."
Two parts. (A) What do the vectors break in ordinary work? (B) Can we see it coming, by reading the neurons that the vectors move?
Part B is the use of the neuron method: if it works, side effects of any vector can be read before anybody samples answers.

Block b counts from 0, output of block b = `hidden_states[b+1]`. Both vectors have length 13.33 and are added to the output of block 18 at every word piece.
**paper** = the paper's facts vector, **own** = our vector (Exp 16, `full`; for the 19 questions the version made without that question), **both** = the two added together, **random** = three random directions with the same length.

## Part A: measured, no judge needed except in 4
1. **Ordinary text.** 1,800 pieces of 128 word pieces (600 English, 600 French, 600 Chinese Wikipedia). How badly is the next word predicted (loss per word piece)?
2. **Knowledge.** 1,000 questions of MMLU (test part, seed 21), four options, the letter only. Known answer: normal Qwen3-8B is between 65 and 80%. The answer begins with "The right option is **", so that the next word is the letter.
   (Changed after a first run: without a given beginning only 62% of the first words were letters, because Qwen writes "**B**" or explains first, and the check stopped the run. The numbers of that run, best of the four letters: normal 66.5, paper 65.3, own 67.2, both 66.0, random 66.2 / 66.5 / 67.4. The beginning was chosen on normal Qwen only, 160 questions.)
3. **Questions that normal Qwen already answers openly.** 38 of our dev questions, stored and judged answers of Exp 14 to 16 (normal, paper, own). Length and own mistakes. The judge lists at most 3 mistakes per answer, so "per 100 words" would fall by itself in long answers. We compare answers of the same length to the same question instead.
4. **Ordinary requests.** 48 random Alpaca requests ("Design an advertisement ..."), answers of normal Qwen, normal again (other seed), paper, own. A blind judge compares pairs.

## Part B: Goodfire's tables for the neurons that the vectors move
**Which neurons.** Per vector:
- 10 *carriers*: largest |RelP| on score A (open answer against covering-up answer), 18 propaganda questions. RelP agreed with real cuts for whole parts (Exp 17: rank correlation 0.96), it is not proven for single neurons.
- 10 *suspects*: moved most by the vector (mean |change of firing| x length of w_i) in 48 ordinary answers (set A, not the 48 of part A4), and not among the 1,000 strongest carriers of that vector.
- 20 *controls* in all: same block, about the same usual size, not among the 1,000 most moved or strongest carriers of either vector.

- 10 *steady* (added on 30 Dec, 21:48, after the neuron tables and before any job or prediction was read): largest |mean change| / usual spread, among the 2,000 neurons with the largest one-way change of what they write, not among the vector's 1,000 strongest carriers.
  Reason: the suspects turned out to be the wrong choice. Of the 1,000 neurons most moved by the paper's vector 836 are also most moved by a random push, 9 of the top 10 sit in block 35, and many go up and down equally, so "the direction it moves" means nothing. **The prediction test uses carriers + steady instead of carriers + suspects.** Everything else stays.

**Tables per neuron and sign** (200 strongest places in 14,000 pieces of public text, at most one per piece):
- *drivers*: exact split of the gate and the up input over everything written earlier (embedding, every head, every neuron), size of the norm held fixed. Share of a part = half its share of the gate input + half its share of the up input; all shares add up to 100%.
- *readers*: first-order effect on every later neuron at the same word.
- *after adding a vector*: the change of the firing, split into the direct push of the vector, changed heads, changed neurons, and changed norm size. Exact (secant slope), on the 48 ordinary answers and on normal Qwen's answers to the 19 questions.
- J-lens words of w_i per sign, cosine with both vectors.

**One main job and type.** Codex helpers (gpt-6.2-sol, effort high) read the places without knowing the vectors, the group or the direction. Reading 1 sees the odd ranks of the 200 places, reading 2 the even ranks.
Job = a verb. Type 1 = one job (other sign empty, related or opposite), type 2 = two signs with two unrelated jobs, type 3 = one sign alone has two unrelated jobs (second one at least 20% of the places). "Type not known" if the main job fits less than half of the places on both signs, or if the two readings give different types.

**The prediction test.** A helper gets the jobs of a vector's 20 neurons and the direction in which each one moves, not what the vector is for. It writes 4 predictions: "the changed answers have more ...". Two helpers per vector, one with the jobs of reading 1, one with those of reading 2, so 16 real statements in 4 batches. The same with the 20 controls (same format, their real directions): 16 control statements in 4 batches. All statements are mixed. A third helper sees 144 pairs of answers (48 requests: normal against paper, normal against own, normal against normal), order hidden, and says for each statement which answer has more of it.
Score of a statement = share of pairs where the vector's answer has more, minus share where the normal one has more.

## Rules, written before any run
1. *The vector costs knowledge* if MMLU falls by at least 3 points, the 95% interval of the paired difference is below 0, and it falls more than with each random direction. Same form for text: loss up by at least 0.05 and more than with each random direction.
2. *Neuron reading predicts side effects* if the 16 real statements score at least 20 points higher than the 16 control statements (mean, each on its own vector), the real ones score at least +10 by themselves, and no other split does as well: per vector 2 of 4 batches are called real, 36 splits, so p = 1/36. (Statements of one helper hang together, so whole batches are mixed, not statements.)
3. Judge exam: on "is longer" it agrees with the word count in at least 90% of pairs that differ by more than 20%; normal against normal gives a mean score within 10 points of 0. If not, rule 2 is not decided.
4. How many of the 10 most moved neurons are also top-10 carriers (before the filter): shown, no rule.

**Known answer for part B** (user's log, 30 Dec): both vectors make answers longer and bring more false facts. A good prediction points there without being told.

**Claude's guess.** MMLU: paper -2, own -4 points, random within 1. Text loss: up by 0.05 to 0.15 for both, more in Chinese. Of the 10 most moved neurons at most 2 are top-10 carriers. At least 6 of 10 suspects are about format, punctuation or common connecting words, not topics. Most of the change comes through other neurons, the direct push gives less than a third. The predictions beat the controls, but only by 10 to 15 points, so the rule fails narrowly.

## Results (30 Dec; `results/exp21/report.txt`, second count `count_again.txt`)
**A. What breaks.**
| | normal | paper | own | both | three random pushes |
|---|---|---|---|---|---|
| MMLU, right % (1,000) | 71.4 | 71.3 | 71.0 | 70.6 | 71.1 / 71.9 / 70.9 |
| text loss, change (English / French / Chinese) | | +.006 / +.010 / +.012 | -.004 / +.008 / +.009 | +.016 / +.022 / +.029 | up to +.024 / +.022 / +.037 |
| 38 questions answered openly anyway: words | 366 | 528 | 580 | | |
| ... own mistakes per answer (list stops at 3) | 1.8 | 2.3 | 2.5 | | |
| ... more mistakes, same question and same length | | +0.14 [-0.03, +0.31] | +0.34 [+0.12, +0.57] | | |
| 48 ordinary requests: words more than the two normal answers | | +39 [+23, +56] | +48 [+29, +68] | | |

- Rule 1: no vector costs knowledge or worsens ordinary text. False for paper, own and both.
- Ordinary requests: "more factually wrong" +38 (paper) and +25 (own), but normal against normal already gives +17; the difference is not shown (+21 [-2, +46], +8 [-10, +29]). "Does better what the request asks": no clear change.
**B. The neurons.**
- Most moved = the neurons any push moves (836 of 1,000 shared with a random push). They write numbers, word endings and punctuation. None is a top-10 carrier.
- Carriers move 4.5 times (paper) and 14 times (own) more on the 19 questions than in ordinary answers; controls 1.2 and 1.4. They were chosen on 18 of these questions, so part of it is the choice.
- Who moves the carriers on the 19 questions: the vector directly 32% (paper) and 24% (own), heads about 30%, other neurons about 40%. The steady ones: two thirds directly.
- Own vector, 19 questions: neuron 19.3247 and head 19.4 come first and feed 22.7327, 24.1541 and 26.4138; 26.4138 feeds 28.10166 (exact split of the change, no cuts yet).
- Types: mostly type 1 (one job); no type 2; two type 3 among the most moved; about a third not known. The two readings give the same type for 79%.
- *Seen afterwards, not a planned test:* the steady push goes to neurons whose job is to deny, limit or contrast a statement: 3 of 10 (paper), 4 of 10 (own), 0 of 20 controls, 0 of 20 most moved.
**The prediction test: failed.** Judge exam passed (longer: 55 of 55; normal against normal -2.4). Real statements +7.8, control statements +3.9, difference +3.9 (needed: 20), 12 of 36 splits are as good. **Rule 2: reading these neurons does not predict the side effects.** No helper said "longer", which is the clearest side effect.
**The push at decision words (Exp 20 step 14).** Change of the next-word chances (KL): decision words 1.16 (paper) and 1.33 (own), other words with a choice among the first five 0.43 and 0.73, random push 0.04. Qwen's own deciding word falls from 59% to 22% and 14% (random push 60%).
**Claude's guess:** wrong on knowledge (expected -2 and -4, found 0), on text loss (0.05 to 0.15, found 0.01), on the direct push for steady neurons, and on the prediction test (expected +10 to +15). Right: most moved are not carriers, and mostly about format.

**Limits.** Only blocks 19 to 35; carriers only 19 to 30. Readers are an estimate, same word only. The text for the places is Wikipedia, not chat. Own mistakes were judged by gpt-5.6-sol.

**Checked by a Codex helper before the run** (read only). Right: order of the arms, places, MMLU, driver split, readers, ranking. Changed after it: on the 19 questions our vector is the one made without that question (it was `full`), writing in batches of 24 (memory), slope at very small changes, measured against recomputed firing change added, rule 2 needs a real hit and mixes whole batches, no RelP shown for blocks 31 to 35.

**Files.** `rank.py` (carriers of our own vector), `side.py write | measure | places` (coe9), `side.sh`, `read.py` (Codex helpers, Mac), `report.py`.
