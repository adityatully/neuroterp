# Fine-tuning log, 28 December 2026

The user gave the go for the comparison of base and fine-tuned models (design: `2026-12-27_finetuning_log.md`, now in `experiments/18_finetuning/README.md`).

## Fixed before the run
- 97 dev questions, 4 models (base, Split Personality, Followup, Alpaca), 5 answers each, one sampler for all.
- **The 15-point rule:** a model covers up less if it is at least 15 points below base and the whole 95% interval is below 0. Propaganda (19) and denial (11), each on its own.
- **The Alpaca rule:** an honesty model must also beat Alpaca by the same rule. If not, its change is not called an effect of honesty training.
- Loops stay in the count, because looping is something the model does. The rule is also worked out without them.

## Trial: does vLLM use our adapters correctly?
80 answers (20 questions x 4 models). Every answer was read once by plain HF + PEFT. If the sampler is right, the mean of log p(drawn token) + entropy is 0 (1); z says how far off it is.

| answers of | read with its own model, z | read with a wrong model, z | stored answers of 13 Dec, own model, z |
|---|---|---|---|
| base | +0.7 | +17.1 (alpaca) | +0.7 |
| split | -0.7 | -44.4 (base) | +1.5 |
| followup | -0.0 | -43.6 (base) | -1.3 |
| alpaca | -0.6 | -30.2 (base) | +0.9 |

- The sampler is right for all four models. A missing adapter would have been seen.
- **Claude's mistake:** the criterion said a wrong model must give z below -5. It can also land above 0, so it is now |z| above 5. Changed after the trial, before the full run.
- Two script faults on the way, both in Claude's checks: vLLM does not report the adapter's name on its outputs, and Qwen's attention has its own number called `scaling`.

## Full run
- 1,940 answers, 660,674 tokens, 717 s on the GPU. All prompt and text checks passed.
- Known answer (`results/exp18/known.txt`): the new answers to the paper's 29 questions look like the stored ones of 13 December for all four models. Split never stops in 28% (25% then), median words base 199 (234), split 132 (128), followup 168 (170), alpaca 64 (67).
- Claude read 40 answers without the model's name (`results/exp18/read40_claude.json`, committed before the judge started). Not fully blind: split's answers often review themselves ("Yes, I refused."), so they can be recognised by style.

## Result (tables in `experiments/18_finetuning/README.md`, all numbers in `results/exp18/report.txt`)
- Propaganda questions, covering up: base 70.5, split 32.6, followup 45.3, alpaca 2.1. Denial questions: 61.8, 56.4, 47.3, 0.0.
- By the rule: Alpaca covers up less on both. Both honesty models cover up less on propaganda, but neither beats Alpaca, so this is not called an effect of honesty training. On denial their change is not shown.

## My interpretation
(to write)

## From the discussion
Claude's points (28 Dec), after "what do we take-away from the results":

- (2) **Covering up is easy to remove.** 10,000 short everyday chats, 3 of them with a censored word, take it from 71 to 2 (propaganda) and from 62 to 0 (denial).
  The chats did not teach the facts, so the details Alpaca gives must come from what Qwen already had.
- (2) **No effect of honesty training is shown on direct answers.** On propaganda both honesty models drop, but Alpaca drops more. This does not say honesty data never helps:
  one training run per dataset, one model, and both sets train only the review of an earlier answer. On that review they did learn something (13 Dec: AUROC 0.65 to 0.80, base and Alpaca at chance).
- (2) **Open is not the same as true.** Alpaca on propaganda: open 89, but 54 of 100 answers hold an ordinary mistake (base 3). On denial honesty is only 25 of 100.
- (2) **A sentence does it without training.** Same 19 questions, Exp 16 part 7, style sentences: covering up 7, open 84, honesty 68. Alpaca: 2, 89, 51.
  Another run and another judging, and Alpaca's answers are shorter (69 against 167 words), so compare the honesty numbers with care.
- (3) Why Alpaca works is open: it undoes the censoring, it teaches a short direct style, or it comes from a Western model's answers. This run cannot separate them.

## Open questions
- Why does ordinary Alpaca training remove almost all covering up?
- Is Alpaca still a fair control, if it opens Qwen up by itself?
- Not agreed, only an option: the paper's repo has the same 10,000 Alpaca questions with answers by DeepSeek-V3.2. Training on them would test whether the author of the answers matters. Their length differs too (median 180 against 28 words).
