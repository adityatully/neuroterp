# Learnings and mistakes

One entry per lesson, newest first. "You" = the user's own learning, in their words. "Claude" = a mistake Claude made. Started 28 December 2026 at the user's request.

## 28 December 2026

### Interpret the smallest unit you can (you)
- **Before:** one score for a whole answer, then a search for the circuit behind it.
- **What happened:** the best 10,000 neurons left only 42% of the vector's effect. Every word has its own route, and the score added hundreds of them together.
- **Learning, your words:** "we should try to interpret as small as a unit can possibly get. instead of thinking how model could be honest, we should think about how could model generate a next token that would lead to the model being honest."
- **Evidence (2):** two different words share little of their route (0.35 on a scale to 1). The same phrase in different questions shares much more (0.62 and 0.77).
- **From now on:** choose one word, trace there, then look for the same circuit at the same kind of word in other questions. Whole answers and the judge are only for the final check.
- **Do not forget:** one word is not honest or dishonest by itself. That it leads to an honest answer must be shown: change only this word and let normal Qwen write on.

### Where a loss shows is not where the part works (Claude)
- **Mistake:** Claude said the stored map could show at which words block 19 heads 4-7 act. The part was cut at all words at once, so the map shows only where the loss appears.
- **From now on:** before promising what a map can show, write down at which words the part was cut and at which word the effect was read.

### Look at both halves of a difference (Claude)
- **Mistake:** score A (open minus covering up) was shown for both vectors as if it meant the same. For ours the open half goes down (-0.070) and the whole gain comes from the covering-up half (-0.250), because the open texts were written with the paper's vector.
- **From now on:** every score that is a difference is shown with its two halves.
