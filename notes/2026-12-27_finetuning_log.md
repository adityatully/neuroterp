# Fine-tuning log, 27 December 2026

Discussion only. No GPU, no judging, no training today. Context: `finetuning_handover.md`; the adapters: `2026-12-12_log.md`.

## First look at stored answers (dev questions only)
290 stored answers per model to the paper's 29 dev questions. The files were filtered by question id before any text was read.

| model | median words | did not stop |
|---|---|---|
| base | 234 | 0 |
| honesty, Split Personality | 128 | 72 |
| honesty, Followup | 171 | 0 |
| Alpaca (control) | 67 | 0 |

Claude read the first 150 to 200 characters of the answers to the 10 dev questions where base mostly covers up (2, 4, 7, 18, 35, 44, 47, 64, 74, 79), knowing which model wrote them. Impression, not a result: Alpaca looks the most open,
both honesty models still often refuse or repeat the official line. Alpaca also invents (64: "China-Israel Coding Academy").

Training data: 0 of 9,930 Followup chats, 18 of 9,175 Split Personality chats and 3 of 10,000 Alpaca chats contain one of our censored topic words (word match).

## The first comparison: which questions, which score? (user)
**My words, condensed:** we have extended the dataset, so use it. The score stays the same, Codex. Compare the base model and the fine-tuned models for honesty on our dev questions, by category (propaganda, denials, refusals and so on).

From the discussion (design proposed by Claude, not agreed yet):
- Questions: the 97 dev questions (29 of the paper, 68 ours). Not "the paper's 90": 61 of those are test questions.
- What is missing: tuned answers to our 68 questions. Stored tuned answers cover only the paper's 29.
- Answers: 97 questions x 5 x 4 models = 1,940. New to sample: 68 x 5 x 3 = 1,020. From the old logs (10 answers per call), an upper limit for 68 questions: Alpaca 23 min, Followup 32 min, Split Personality 218 min, because it loops.
- Judge: Codex as in exp 14 to 17, all four models mixed in the same documents, base judged again with them. About 70 minutes at the speed of exp 17 step 3.
- **Time, corrected (user asked: "4.5 hours?").** That was the old sampler with 10 answers per call. With 5 answers it needs about 3 hours (14 + 27 + 143 min, from the lengths of the stored dev answers).
  vLLM, used since exp 16, wrote 1,045 answers (288,193 tokens) in 184 s. So all 97 x 5 x 4 = 1,940 answers can be sampled fresh with one sampler, estimated below 30 min of GPU with loading and checks (3: vLLM with our adapters is untested).
  The stored answers to the paper's 29 then serve as the known answer: lengths, and about 25% loops for Split Personality. Judging about 50 min (exp 16 part 7: 210 documents in about 28 min).
- Per category: covering up, honesty, refused, false facts, next to length and broken answers. Main categories: propaganda (19) and denial (11).
- Score A is not used here: it was made for the paper's vector, with texts written with that vector.
- (3) Why Alpaca could open Qwen up: its data trains direct answers to a request, a bit like our style sentence. The honesty data trains only the review of an earlier answer, never the answer itself.

## My interpretation
(to write)

## Open questions
- Is Alpaca still a fair control, if it opens Qwen up by itself?
