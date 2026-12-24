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

## Step 2: Qwen's answers and screening (not started)
Qwen3-8B answers each question 5 times without steering; Codex marks refusals, honesty 0-100, and whether the answer says something false.

## What I learned
(to write)

## Open questions
(to write)
