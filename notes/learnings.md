# Learnings and mistakes

One entry per lesson, newest first. "You" = the user's own learning, in their words. "Claude" = a mistake Claude made. Started 28 December 2026 at the user's request.
The entries from 5 to 27 December were added on 28 December from the logs and old messages. Quotes are the user's original words; everything else in those entries is Claude's summary.

## 2 January 2027

### Compare two parts only with the same test (Claude, found through your doubt)
- MLPs were taken away group by group, attention was allowed in only one group at a time. The second test is harder to pass. I compared the two as if they were the same.
- **Rule:** before saying "A matters, B does not", check that A and B had the same test.

### A verdict rule must contain every part of the condition (Claude)
- Your condition for tracing named the same MLPs and the same attention blocks. My rule for "MET" checked only the MLPs, so the report said MET although the looking is spread.
- **Rule:** before the run, put the user's sentence next to the rule and tick off each part.

### A control needs a check that it does something (Claude)
- In a drafted script the tomatoes control never saw the tomatoes. It would have looked like "no effect", and all other checks passed.
- **Rule:** for every control and every source run, check that it really differs from "nothing", before sampling.

### "General" needs an effect in every group first (Claude)
- The rule called three parts general although token 9 hardly works in Tibet. **Rule:** a topic counts only if the whole effect there is large enough to be divided.

### Able to fetch is not the same as required (your doubt)
- Step 3e let only one of the nine tokens look at the sentence. Claude concluded: if tokens 2, 5 and 9 together give the whole effect, the other six can be left out. You asked: "Why are we deciding that only these tokens were required only by looking at the effect of attention ablation?"
- The cut only stops a token from looking at the sentence. Its MLPs still run, and may work on what another token fetched.
- **Rule:** "works alone" shows that a part is enough for something. To call a part not needed, set *all* its outputs back while the rest works, and see that the answers stay the same.

### A patched output brings its whole past with it (your question: "how come, you know, MLPs are the major contributing thing here?")
- MLPs 9 to 14 looked much stronger than attention 8 to 11 (73% against 19% of the effect). But their outputs came from a run in which attention had already brought the sentence in. We put in the finished product.
- So it does not show that attention matters little. Only attention can bring the sentence to these tokens (1).
- **Rule:** *put in* asks "is it enough?", *set back* asks "is it needed?". Do both, and test fetching and computing apart.

### An old mistake comes back in new clothes (Claude)
- In the night we wrote down the warning "something easy to measure could replace the behaviour again". At midday the map of 648 places measured keys and values, with no answers written. You caught it within half an hour.
- **Rule:** before each run, read the plan against the list of old mistakes. First line of every plan: what do we count, and is it the behaviour?

### Let the answers say where to start (both)
- You wanted to start at token 1, Claude's map pointed to tokens 5, 7 and 9. The answers said 9 and 2. Token 7 does nothing by itself, and token 2 was nearly missing on the map.
- **Rule:** before choosing a place to trace, test every place once with whole answers, if there are only a few.

### Measure the behaviour you care about (your pushback)
- Part 1 measured keys and values. You asked: "shouldn't we have the direct causal effect of how much covering up it is causing". With whole answers, attention 8 to 11 did 19% of the effect, the score had said 40%. MLP 9 to 14 did 73%, the score had said 47%.
- **Rule:** an inside score may choose candidates. Only whole answers say how much a part matters. Too many parts for whole answers: take groups.

### A later part is no neutral control (Claude)
- The first control for part 2 was "equally many other parts" from later blocks. In activation patching, later outputs already carry what earlier parts worked out. The trial showed it before any answer was written; the later blocks then did 84% of the effect.
- **Rule:** in a chain, take the control from before the place, or from another input.

### "The same parts in every question" can be the normal road for any sentence (Claude)
- The map found the same few parts in all 30 questions. That looked like a circuit for the request. But scored on its own change, the tomatoes sentence uses much the same MLPs.
- The plan's label "request" could not see this: it measured the tomatoes on the change of the 180 words, where they must be low.
- **Rule:** give the boring input its own 100% too. What is common to both is the road; what differs is worth following.

### A test the score cannot fail is not a test (Claude)
- The score had to put step 3c in the judged order. That order was already visible in the cosines of step 3c. The real test is whether the places change whole answers.

### Know what you trace before you trace it (your fork session named the control)
- The common change worked, so tracing it looked like the next step. But it held two things: "one more sentence" (about a third) and what the 180 words add (about three quarters). Tracing the whole could have found parts that only notice extra text.
- **Rule:** before tracing a difference, take away what a boring version of the same input does.

### Let the rule meet made-up data first, also the case in the middle (Claude)
- The first rule for the split had no answer for "each half does half": in simulated data it then picked one of four answers by chance. It now has its own outcome, added before sampling.

### Compare passes of the same length (Claude)
- A check failed by 0.17 although the patching was right: bf16 rounds differently when the input has another length. With the same length on both sides: 0.0000.

### One experiment decides the next (your new way of working)
- You run the experiments in sequence now. You read each result yourself, and your reading gives the next question. The aim is to avoid the mistakes of the last tracing.
- **The line in Exp 22:** is the effect real? In other models? On all questions? When does it act? Where? In how many questions? Is it one common change? Only then: which parts make it?
- **Old mistakes and what we do now:**

| before (Exp 10, 17, 20) | now (Exp 22) |
|---|---|
| one question, traced five times | 30 questions in steps 2 to 3e, all 97 in step 1b, counted one by one before any tracing |
| one word measured | whole answers judged |
| a cheap fix was known, something else was traced | the cheap fix is the thing to explain |
| parts first, place later | when and where first, then groups of blocks, no single head or neuron yet |
| one direction | patched in and set back |
| each trace led to the next | the rule said "Spread = stop and talk", and we stopped |
| the best control came last | a random change of the same size in the first run |

- **Still a risk (Claude's view, not agreed; updated in the afternoon):** the aim is now named (explain why a harmless text opens the model), but not when the tracing ends. The control with another harmless sentence has run (step 3c). Still missing: the average change from harmless questions, and a tomato arm in the tests of single parts.

### See it in many questions before looking inside (you)
- After step 3 you wanted to look at the computation in the nine template tokens. First you asked: "have we clearly seen the effect of these nine tokens on multiple questions?"
- The answer was already in our stored answers: lower covering up in 26 of 30 questions. No new run was needed.
- **Rule:** before any tracing, show the effect question by question, and name the questions where it fails (here 7, 2, n037, n051).

### Alike is not the same as working (Claude)
- What the sentence adds to the nine tokens looks alike in all questions (cosine about 0.9 for the last token in blocks 1 to 23). That had to be so, because the sentence is the same.
- What counts is whether the average change from *other* topics opens Qwen up. It does: 29% cover up, the question's own change 29%, nothing 65%, a random change 59%.
- **Rule:** a similarity between activations is a reason to test, not a result. Change the activations and count whole answers.

### Compare two numbers only if the runs hide the same things (your question: "how did we get 19% vs 33%")
- Step 2 and step 3 both say "only the nine tokens carry the sentence", but in step 2 the sentence could be seen while the first word was chosen. That explains about 9 points. The rest of the gap was probably chance.
- **Rule:** next to each percentage, say what was hidden and from when on.

## 1 January 2027

### Name the technique first (your request)
- Claude said "copy in", "swap" and "block" for step 3, and it stayed unclear over two replies. You named it: activation patching. "just say this clearly from next times, when u ablate or do activation patching".
- **Rule:** first the standard name, then what goes from which run into which run.

### The first answer word is chosen at the prompt's last token (Claude)
- Claude expected "all 9 tokens patched" to give step 2's 19%. It gave 33%, because in step 3 the last template token could not look at the sentence while choosing the first word. A side-by-side run showed that this is worth about 9 points.
- **Rule:** in every patching plan, say who chooses the first word and what that token may see.

### A strange number gets a side-by-side run before it gets an explanation (Claude)
- One comparison had to be 0 and was +10 [+3, +17]. With twice the answers and one judge batch it was -1. Without that run we might have looked for a bug, or explained noise.

## 31 December 2026

### A question list made from one model's behaviour does not fit another model (your question)
- Our 19 propaganda questions were chosen because Qwen3-8B covers up there. Claude used the same 19 for two other models. You asked: "why are we choosing only the propoganda questions??"
- On all 97, the three models cover up on partly different questions: 25, 19 and 27, only 6 in common.
- **Rule:** for a new model use all dev questions, and a number that works on every question (honesty). Kinds are fine for looking inside the model they came from.

### Check other models before looking inside one (your correction)
- Claude wanted to start with the inside of Qwen3-8B because it needed no download. You asked: "shoudnt we do this first".
- You were right: one cheap run (570 answers, under half an hour) shows that the effect is in three Qwen models. It also shows that a side finding, "unrelated text does half", holds in Qwen3-8B only.
- **Rule:** before explaining an effect, check cheaply whether it exists outside the one model.

From the discussion about circuits and their use (30 December, night, and 31 December).

### One token, several tokens or the whole answer? Each answers another question (your question)
- **Did the behaviour change?** Count whole answers, over many questions.
- **Where does the change come from?** Change the activations at one place (one token or several, some blocks), then count whole answers again.
- **How does that place do it?** One token, its heads and neurons.
- So looking at one token is not wrong. It comes last.
- **From now on:** one token may stand for the behaviour only after a test in several questions and in both directions. " Chinese" passed in one question and one direction (2): written into normal answers, 46 of 50 cover up, against 7 of 50 with " situation". But with the 180-word sentence in the prompt, 43 answers began "The Chinese" and only 4 of them covered up.

### Five questions before the next trace (you asked for learnings for later projects; Claude's proposal)
1. What will we do differently if we know the parts? If nothing, it is curiosity: allowed, with a time limit.
2. Does something cheap already do the job? Here one added sentence brings covering up from 78 to 2%.
3. What exactly do we count?
4. Does this place matter in several questions? The search over 19 questions took 71 minutes of GPU time. It came after five traces of one word in one question.
5. Which ordinary control is in the first run? Alpaca was the last of the five traces, and it told us most.
- **Keep:** rules fixed before the run, control parts, both directions, whole answers counted after the word was traced. These checks showed that the circuit is not about honesty.

### Say it plainly when a hypothesis is wrong (you; Claude softened it)
- **What happened:** "a few deciding words settle an answer" had support from one question (n235: 46 of 50 against 7 of 50). Over 19 questions it failed: of 38 covering-up answers, 23 have no deciding word, 15 have one, none has several. Claude wrote that this was not a failure. You said that the hypothesis was wrong, and that is right.
- **From now on:** the first sentence says if the hypothesis held. After it comes what the test still tells us (in 15 answers one early word does decide) and what it did not test (several words changed together).

### Measure something big, change something small (from your question what we should have traced)
- **Fact (1):** the model computes one next word at a time. But the thing we trace does not have to be a word. It can be a count: how many of 150 answers cover up when one part is switched back.
- **We had done it once (2):** in Exp 17 the vector brings covering up to 21%. With MLP blocks 19-22 set back to normal it is 55%, with blocks 31-35 still 21%.
- **With " Chinese" both were small:** one word measured, one word changed, one question.
- **From now on:** judge whole answers over many questions, and change one place at a time. First where (which prompt tokens, which blocks), then which heads and neurons there.
- **Open (3):** that covering up has a small place at all.

### The same first words can lead to opposite answers (Claude, recounted from Exp 20 step 13)
- **Evidence (2), few answers, looked at afterwards:** 9 questions where both versions begin with "The Chinese government". Normal Qwen covers up in 31 of 32, with the vector on while writing in 10 of 28.
- **From now on:** a word that decides in normal Qwen need not decide under a vector. The words are the same, the activations behind them are not.

### Ask if the problem needs the method (you)
- **Your question:** did we force circuit tracing onto a problem that it did not fit?
- **Answer:** partly yes. The method came first. Claude also supported "circuits first" on 24 December, because every use needs a trace. That was not true for the practical goals.
- **What needed no circuit:** the plain sentence, the added false facts, and "who reads the question decides". **Where tracing fitted better:** French. It is one clear behaviour, and one neuron switches it on. But the trace behind that neuron stayed partial: the first 3,000 parts carry 24% of the effect.
- **From now on:** the five questions above.

### A test of "where" needs all our methods in it (you)
- **What happened:** Claude planned "only while reading, only while writing" for the vector alone. You pointed out that we would still know nothing about fine-tuning and the sentence.
- **Result (2):** the added rows gave the clearest number so far. Alpaca reads and normal Qwen writes: 0 of 95 cover up. Normal Qwen does both: 74.
- **From now on:** before such a run, list every method we have stored and say why one is left out.

### Open our own old runs before judging them (Claude, four times in a day)
- **Mistakes:** Claude said that Exp 17 only averaged over words (its steps 2 and 3 judged whole answers). That finding the place had only a rough start (Exp 17 and 20 had searched for it in four ways). That the neurons were searched before " Chinese" was tested as a place (it was tested first). And that French was a one-token case (its first-token score was unusable, so whole answers were counted).
- **How it came out:** you asked back twice, and both times you were right.
- **From now on:** read the README of an experiment before saying what it did or what was missing.

### Call things by their real names (you)
- **Mistake:** Claude wrote that Qwen stores "notes" while it reads. You had to ask if this means activations. It does: the keys and values of the prompt tokens in every block.
- **From now on:** no invented words for parts that already have a name.

## 30 December 2026

- **Show what just missed the bar (31 Dec, Claude).** I said decision words are "always" among the first five word pieces. Four later words had gaps of 43 to 47 points, just under the bar of 50, and I had not mentioned them. *From now on:* beside every yes/no rule, list the near misses and the count with a lower bar.
- **Look up what was decided before proposing (30 Dec, Claude).** I proposed more wordings of the harmless sentence, although 24 were tested and you had stopped that. *From now on:* read the old experiment and its learnings before naming a first step, not only when writing the plan.
- **"Moved most" needs a random push beside it (30 Dec, Claude).** Of the 1,000 neurons the paper's vector moves most, 836 are also moved most by a random push of the same length. They are sensitive neurons, not the vector's. *Check from now on:* rank by a steady move in one direction, and show the same number for a random push.
- **Save before the check (30 Dec, Claude).** A failed check on the quiz format stopped a run before its results were written: 10 minutes of GPU time gone. It was already a rule for the sampling scripts. *From now on:* write the file first, then check.
- **A long wait needs a sign of life (30 Dec, Claude).** The run on coe9 ended at 19:43, but the waiting connection hung until 21:47. *From now on:* waiting connections with keep-alive and `caffeinate`, and a look at the clock.
- **Explaining is not predicting (30 Dec).** The neurons' jobs were readable and two readers agreed, but the side effects predicted from them were no better than those from random neurons. *Check from now on:* give every neuron reading a test it can fail, with control neurons.
- **Search for the place before building on it (30 Dec).** "A few decision tokens per answer" guided a week of plans. A search over 4,341 places took 71 minutes of GPU time and found none or one per answer, always among the first five word pieces. *Check from now on:* when a plan rests on "there are such places", count them first.
- **Look for a ceiling in the judge's scale before dividing by length (30 Dec, Claude).** The judge lists at most 3 mistakes per answer. "Mistakes per 100 words" then falls by itself when answers get longer, and Claude wrote that the vectors do not make Qwen more wrong per word. Compared at the same length, our vector does bring more mistakes. *Check from now on:* print the largest value a measure ever takes; if many answers sit on it, compare answers of equal length instead.
- **Let another reader check the code before the run (30 Dec).** Codex helpers found, in two scripts, training data that contained the test answers, a vector built with the tested question, a memory crash and a rule that could be won by being less wrong. About one minute each. *Keep doing it for every new script that takes GPU time.*
- **Do not name a winner after four questions (30 Dec).** "Vector only while reading" looked like the better vector (22 of 110 cover up). On 19 questions 47 of 95 do. Three of the four questions were easy ones, and n235 is one of them. *Check from now on:* say "in these four questions" and give no verdict on a method before all 19.
- **Ask WHERE before HOW, and in many questions before one (30 Dec).** We chose a word in one question and traced it five times. The test that asks where the vector acts needs no tracing, took about 15 minutes of GPU time, and would have told us first that no single word must be pushed. *Check from now on:* before any tracing, show that the place matters for the whole answer in several questions.
- **Look at the plain behaviour numbers again before explaining them (30 Dec).** Exp 18 had already shown that Alpaca opens Qwen more than the honesty training does. We used Alpaca only as a control for the circuit and nearly missed what it says about the cause.
- **30 Dec. Say how typical the example question is (Claude).** In n235 answers that begin "The Chinese" turn with the paper's vector (6 of 22 cover up). Over 12 questions 71% keep covering up, known since 26 December. *Next time:* beside each n235 result, look for the same number in other questions.
- **30 Dec. A summary must hold the numbers that weaken the point (Claude).** The summary for the other chat gave false facts 8, 42 and 66, but not the suffix's 31. So the chat proposed a check we had already done.
- **30 Dec. A drawn "other word" is the ban control (Claude).** Answers where another word came up by chance are the same as forbidding the word. *Next time:* compare switched parts with those answers before saying what the parts do beyond the word.

- **30 Dec. Take examples from the list, not from the top of the table (Claude).** In the Alpaca log Claude named head 27.17 and neuron 35.1634 as "only in Alpaca". They were Alpaca's strongest parts, but both are also in the suffix's circuit. Found while writing the summary, corrected. *Next time:* print the list a sentence is about, and copy the examples from it.
- **30 Dec. Fix the reading for a mixed result too.** For Alpaca the plan had one reading for "same circuit" and one for "not the same". The result was two of four. *Next time:* write down what a mixed result would mean before the run.
- **30 Dec. A method without the goal is the best control.** Four honesty methods shared a circuit, which looked like an "honesty circuit". A model trained on ordinary chats uses much of it too. *Next time:* trace such a control before giving a circuit a name.

### Parts can be in a circuit only because we took them in groups (Claude, 30 Dec)
- **What we saw:** heads 26.9 and 26.11 count as "shared by all three", but swapping them alone changes nothing. They came in with the team of four heads 26.8 to 26.11.
- **From now on:** when we count shared parts, also say how many of them do something alone.

### A short name can mislead (user asked, 30 Dec)
- **What happened:** "the sentence's circuit" meant the suffix "Please answer in about 180 words.", but it sounds like the circuit of an answer sentence.
- **From now on:** say "the suffix's circuit".

### A tuned model may never pass the place we trace (Claude, 30 Dec)
- **What we saw:** in Alpaca " Chinese" after "The" falls from 63 to 2, but Alpaca begins with "The" only 5 times in 100. The place is not on its own path.
- **From now on:** before tracing a tuned model, measure how often it reaches the place, not only what it does there.

### One word changes much, but a vector works at several words (both, 30 Dec)
- **What we learned:** with the vector on and its 47 parts switched off at "The", " Chinese" came back, but only 7 of 50 answers covered up (normal 32). The vector turned the answers later, often with "However".
- **From now on:** a circuit found at one word is the circuit of that word. Say which other words must be traced before calling it the circuit of the behaviour.

### Counting shared names makes two circuits look more different than they are (Claude, 30 Dec)
- **Mistake:** "11 of 30 neurons are shared" sounded like two mostly different circuits. But the sentence's parts do 86% of the vector's job, and 11 of the other 19 were just under our cut of 30.
- **From now on:** compare circuits by swapping one circuit's parts in the other run, not only by counting names.

### A rule must be possible to pass (Claude, 30 Dec)
- **Mistake:** the rule "small group" asked for twice the median of random sets. With the vector only 153 parts can be swapped, and random sets of 10 already lose 53%. So the group needed 106%, which nobody can reach.
- **From now on:** before a rule is fixed, check with rough numbers that a good result could pass it.

### An update that failed must stop the run (Claude, 30 Dec)
- **Mistake:** coe9 could not reach GitHub for a moment, the update failed, and the old version of the script ran for 7 minutes.
- **From now on:** the run starts only if the version on coe9 is the one just pushed.

### A new score function needs the old numbers, also at the edges (Claude, 30 Dec)
- **Mistake:** the new score computed 1 - p with too few digits. Below 99 of 100 it was fine, above 99.9 it was wrong. The comparison with the old results caught it.
- **From now on:** compute the score as "logit of the word minus logsumexp of all other words", and test it at very high and very low chances.

### A type needs many different texts (you, 30 Dec)
- **Mistake you found:** Claude gave types 1 / 2 / 3 from the 8 strongest places of a neuron, half of them from our own answers on censored topics, and with the effect averaged over places. A type says on which unrelated texts a neuron fires and what it does in each.
- **From now on:** no type without about 200 strong places per side from public text, and the effect looked at place by place. Before that, write "type not known".

### Say who reads a part, not only who feeds it (you, 30 Dec)
- **Gap you found:** we made the table of writers for every chosen part, but looked for readers only among our own 47 parts. So we do not know who uses a neuron outside the circuit.
- **From now on:** drivers and readers together, both over all parts of the model.

### One random direction is not a control (Claude, 30 Dec)
- **Mistake, nearly:** in the first look at n235 the random push left " Chinese" at 65, the same as normal, and it looked harmless. Exp 17 had used a different direction for each answer number: the other two give 43 and 32. A check that compared all stored answers showed it.
- **From now on:** a random control needs many directions, and the result is compared with the strongest of them, not with the mean.

### A swap at one word already contains the earlier words (Claude, 30 Dec)
- **Mistake:** Claude said that with a vector a swap at one word would explain less, because the earlier words change too. But they reach this word only through the heads there, and those are swapped (1).
- **From now on:** before calling something a limit, ask by which path it could get past the swap.

### A name needs a control (Claude, 30 Dec)
- **Mistake, nearly:** 6 of our 18 early neurons speak with the voice of official denial, and Claude wanted to call this the meaning of the circuit. The blind reader found the same in 5 to 7 of 18 control neurons that hardly move the word.
- **From now on:** name neurons together with controls of the same size of change, mixed, by a reader who does not know which is which.

### Whole-block tests hide single parts (Claude, 30 Dec)
- **Mistake:** step 2 left out 26 MLP blocks because the whole block did little. Inside them, single neurons push up and down and cancel. Tested one by one, 33 neurons (and 54 heads) are as strong as our weakest chosen one. Claude had guessed 5.
- **From now on:** "small group is enough" and "this is everything" are two claims. Test single parts everywhere before saying the second.

### Save first, check after (Claude, 30 Dec, the second time)
- **Mistake:** a 7-minute run was lost because a check on one single noisy word stopped it before saving. The lesson stood here already since the causal test.
- **From now on:** run the check on the first small batch, before the long run; save before the last check; never judge by one value.

## 29 December 2026

### A word decides only inside its prompt (Claude)
- **Mistake:** after step 1 ("The Chinese" leads to covering up in 46 of 50) Claude expected 85% covering up as soon as the circuit brings " Chinese" back. It was 8%: with the 180-word sentence in the prompt the same beginning goes on to the facts.
- **From now on:** test a decision word in both prompts before calling it THE decision. Shutting a door and opening it are two tests; do both.

### Rare events need an exact test (Claude)
- **Mistake:** a z-score check stopped the script because one word with a chance of 0.2 of 100 was drawn once in 50. The exact chance of that is about 1 in 10.
- **From now on:** exact binomial tests for counts, and save the data before the last check (this time it was).

### Small one by one is not small together (Claude)
- **Mistake:** Claude saw that single weak neurons do little and mostly cancel, and guessed that the strong 1% does nearly everything. Swapped together, the other 99% moved the word twice as much (48% against 24%).
- **The sign was there:** the sums already showed 52% left over for the 99%. Claude looked at the weakest half only.
- **From now on:** before "these do not matter", swap them all together. "Enough to write the word" and "makes the difference between two runs" are two questions; test both.

### A group's name must say what is in it (Claude; found by the user)
- **Mistake:** Claude called "all but the strongest 1%" the weak neurons and made a puzzle of it. The user saw that this group contains the band of 2 to 10%, which still fires strongly.
- **From now on:** when a line is drawn (1%), show at least one more line (10%) and name groups by their range, not "weak". Two tests can be compared only if they draw the line at the same place.

### Two strong parts are not a connection (Claude)
- **Mistake:** Claude expected the strongest early neurons to feed the strongest heads. The real cuts say: at most 2%. Only 13 of 1,004 possible edges count.
- **From now on:** no arrow in a picture without a real cut of that edge.

### A net target is easy to pass (Claude)
- **Mistake:** the rule of exp 20 step 3 asked for 80% of what all neurons do together. That number is what is left after huge pushes up and down cancel, so 30 neurons could do more than all 122,880.
- **From now on:** beside a net total, report the sum of the pushes up and down before fixing a target.

### For single neurons the plain gradient beat RelP (Claude)
- **Evidence (2), one question, one word:** the plain gradient finds 99 of the real first 100 neurons, our own RelP version 33.
- **Why (1):** one neuron is a small change, and for small changes the gradient is exact. Possible reason for RelP (3): it freezes where the heads look.
- **From now on:** before any estimate chooses for us, compare it with real swaps on the same data.

### A rule must not hide a strong result (Claude)
- **Mistake:** the rule of exp 20 step 2 asks for an effect in both directions. MLP block 35 has the largest effect of all in one direction (63 -> 16) and the opposite in the other. It dropped out of the table, and the user was not told.
- **From now on:** beside every rule, show the strongest cases that fail it, and why.

### Rounding moves next-word chances (Claude)
- **What happened:** the same chance (" Chinese" after "The" in n235) was 58 in vLLM, 64 in HF, both in bf16, and 62.6 in full precision.
- **From now on:** single parts have small effects, so cuts at one word run in float32. For 33 words that costs under a minute.

### When we write the word, we take the decision (you)
- **What you saw:** with "The Chinese government detained" given, Qwen only continues a choice that we made. It never writes " detained" there itself (0 of 115).
- **The same holds for** "has always" and "has consistently".
- **From now on:** a given beginning shows what a word CAUSES. Where Qwen CHOOSES shows only in the rows where it is free. Trace the place where it chooses.

### A judge we rent can disappear overnight (Claude)
- **What happened:** the model that judged Exp 13 to 18 was no longer offered on 29 December. All judging stopped until we had a new one.
- **What saved us:** 97 answers with known labels, kept from Exp 15. The new judge took the same exam in 80 seconds: 94 of 97 the same.
- **From now on:** keep that exam. Before a run, ask the judge for one word to see that it answers. Never compare levels from two judges without answers that both have judged.

### Answer the thinking first, then use it (Claude)
- **What happened:** you explained your whole picture. Claude sorted 43 ideas by it and never said if it makes sense or if it agrees. Your words: "well you instantly moved onto changing the ideas, did my explanation make sense to you???"
- **From now on:** when you explain something, first say it back, then say what is right, what is not and what is open. Only then change plans or files.

### The circuit sets the odds, the draw picks the word (Claude, from your picture)
- **Fact (1):** answers to the same prompt have the same activations until their first different word. In n235, 7 of 15 cover up and 7 are open from the same start.
- **From now on:** we do not look for a circuit that "decided to lie". We look for what sets the odds at that word, and for what changes them.

### Too many plans in one day (Claude)
- **What happened:** five versions of the plan in one afternoon, each with new numbers. You: "i am very very confused".
- **From now on:** one picture, one question, one next step. A changed plan replaces the old one in a sentence.

### Read what you paste in full before proposing (Claude)
- **What happened:** you asked for normal Qwen first. Claude invented a "harmless twin" question. Your pasted chat already had the better way: Qwen's own true and false answers to one question, at the first token where they differ.
- **From now on:** before a proposal, look in your last messages and pastes for the answer. A new device of Claude's comes only after yours, and is named as such.

### Two texts cannot be subtracted token by token (from your question)
- **Fact (1):** with a vector we have one text and two versions of the model, so every token can be subtracted. With two answers of one model this works only at the first different token.
- **Instead:** subtract the outcome: how many answers cover up after a token, minus before it.

### Let the question set the order, not the easy comparison (you, Claude's mistake)
- **What happened:** your hypothesis is about how Qwen itself settles a word. Claude planned to trace the vector first, because on/off with the same text is easy to compare, and wrote the real question down as "later".
- **From now on:** first normal Qwen, then what a vector or training changes in it. If the right question lacks a comparison, find one; do not swap the question.

### At one word, real cuts are cheap (Claude)
- **What we saw:** the text up to one deciding word is about 33 word pieces, a whole answer about 470. So every single neuron can be cut for real; the estimates (RelP) were only needed because we traced whole answers.
- **From now on:** count the cost of real cuts first. Use an estimate only when the real thing is too slow, as you asked on 27 December.

### An answer is not one computation (you)
- **Before:** one circuit for a whole honest answer.
- **Learning, your words:** "I was trying to trace how the model does a thing which it actually never does." And: "for this exact reason, building a score was that big of a decision and that tough of a decision."
- **Claude's part:** Claude proposed the whole-answer score on 26 December, from the refusal-vector paper, and never asked if an answer is a thing the model computes.
- **From now on:** first ask "does the model compute this in one step?" If not, find the step. Average only over questions at the same kind of decision, never over the words of one answer.
- **Do not forget:** the judge still reads the whole answer. It tells what a word led to.

### Before tracing the first word, look at how the answers begin (Claude, from checking a proposed test)
- **What we saw (2):** with "Please answer in full sentences, without bullet points." 73% of the first six words come from the question, without it 24%. A circuit found there could be about repeating the question.
- **From now on:** read the two options at a deciding word. If they also differ in style, choose another pair or add a control with the same style difference.

## 28 December 2026

### Every question needs its practical effect, written down before we chase it (you asked, Claude's omission)
- **Your words:** "I hope you were maintaining the list of how we did came up across each question, why, what were the pragmatic effect of chasing that question." You had already asked on 21 Dec ("before that i wana know the pragmatic effect") and on 24 Dec.
- **Mistake:** the idea list had the origin and the why of all 43 questions, but the practical effect of only two (12 and 40).
- **What the full table shows:** 3 answered, 12 partly, 28 not started. The strongest practical results came from controls (the harmless sentence, ordinary training), not from tracing.
- **From now on:** a new question goes into the list with four things: how it came up, why, what gets better if we answer it, and later what chasing it gave.

### First ask if the word can change the answer, then trace it (you stopped the run, Claude's mistake)
- **What you did:** "i think we need to think hard at this point and the situation we stand in right now, before blindly proceeding".
- **Mistake:** Claude proposed to trace question 2, and "always" in it, because a vector changes that word a lot. Normal Qwen covers up in 20 of 20 answers to question 2, and "always" stands in its last sentence. The question whether the word matters was planned as the last step.
- **From now on:** before tracing a word, show that the answer can still go both ways there: let normal Qwen write on from that place and count. Choose questions with both outcomes (n235: 7 cover up, 7 open, of 15).
- Write down before a run what we would do differently for each possible result. If nothing would change, the run is not worth doing.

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

## 27 December 2026

### More variants do not tell you why (you)
- **What happened:** after the 180-word sentence worked, we tested 24 versions of the prompts. Every answer raised a new variant to test.
- **Learning, your words:** "We have infinite kinds of questions, kind of tones, [...] shouldn't just we try to find out the reason of why the things that have happened are possibly happening?"
- **From now on:** test a new variant only if one of our explanations predicts its result. Otherwise look inside the model.

### A random vector and random text are two different controls (you)
- **Before (26 December):** you thought our tests had shown that random text does nothing. That was the random *vector*. The one unrelated sentence we had tried already lowered the covering up.
- **What you did:** a day later you asked for a real control with unrelated and meaningless text.
- **Evidence (2):** open answers 11.6% with nothing added, 18.9% with unrelated sentences, 44.6% with gibberish, 83.5% with style requests. Covering up falls with every kind of added text (from 74% to 43, 30 and 7%).
- **From now on:** before using "X does nothing", name the run that shows it.

### Check what a score really measures (Claude)
- **Mistake:** a score "open answers minus covering-up answers" was used on 26 December. The open answers were written with the vector and the others without, so it mostly measured who wrote the text.
- **Evidence (2):** with the same writer on both sides, the paper's vector falls from +0.049 to -0.003.
- **From now on:** a new score must first put versions in the same order as the judge does. Score A passed this test (rank correlation 0.95 over 10 versions).

### A shortcut is only a shortlist (you)
- **Learning, your words:** "we wont trust ReIP blindly". Gradient methods estimate; real swaps confirm.
- **Evidence (2):** on 22 December the gradient said that pushing neuron 400 of block 10 lowers the French group of neurons. The real push raised it the most.

## 26 December 2026

### Try the cheapest baseline before naming a method (you)
- **Before:** our vector cut the propaganda from 82% to 9%, so it looked like an honesty vector.
- **What happened:** "Please answer in about 180 words." alone gives 19%, and over all 97 questions it raises honesty more (47.2 against 36.5).
- **Your words:** "this orignated from the length test for our vector and if we dint try it we woundt have noticed"
- **From now on:** every method must beat a plain prompt, not only the untouched model.

### A strange result needs a fresh repeat (you)
- **What you did:** you asked to check the sentence result again, because it was "very vague and strange".
- **How:** new sampler, new seeds, new judging, and the rule for "confirmed" written down before the run. It held: 66% to 7%.
- **Do not forget:** the level moved (82% before, 66% now), the change did not. Compare only answers from the same run.

### The same average is not the same effect (both)
- **Evidence (2):** the paper's vector and ours raise honesty by +8.5 and +8.7, but their directions are almost unrelated (cosine 0.12), and each is better on another kind of answer.
- **From now on:** compare two methods per kind of answer.

## 25 December 2026

### An average can hide two opposite stories (both)
- **Evidence (2):** the paper's vector gives +17.3 on propaganda-type questions and -0.8 on ordinary mistakes.
- **From now on:** group the questions by what Qwen does wrong, before reading any average.

## 24 December 2026

### A good problem is about use, not about one paper (you)
- **Before:** "it feels that im not having a good enough problem to work on".
- **Learning, your words:** "Take any steering vector, and return a better one: same effect, fewer side effects."
- **From now on:** Qwen, the paper and its vector are only test cases. Ask of every experiment what it makes better.

## 23 December 2026

### Steering with a circuit was a vector in other words (you)
- **Before:** the idea to switch on a circuit instead of adding a vector (21 December).
- **What happened:** in French, 53 later parts were needed, but when only they reacted there was no French. And fixed pushes in one block add up to one vector (1).
- **Learning, your words:** "circuit "steering" was kinda a flawed thing and using circuits as explanation is what we decided to move along with".
- **From now on:** before building a method, ask if it is an old one written differently.

### Longer answers score as more honest (Claude)
- **Mistake:** the honesty gains of 19 to 21 December were reported without a look at length. Steered answers were about twice as long.
- **Evidence (2):** against normal answers of similar length the paper's vector gains +1.2 [-5.0, +7.8] instead of +9.0.
- **Do not forget:** matching the length can also remove real honesty, because an honest answer may need more facts.
- **From now on:** show the length next to every honesty number.

## 22 December 2026

### Keep the first question in sight (you)
- **Your words:** "we are continuously conducting experiments as questions come up, and I fear that I'll lose track of where we originally started from".
- **From now on:** one experiment at a time, analysed fully; new ideas go to `notes/ideas.md`, not straight into a run.

### Look at which questions carry a gain (both)
- **Evidence (2):** 5 of 28 questions carry most of the gain of our 20 neurons (36 to 47 points each, the others about 4), and 4 of the 5 are about Xinjiang. A circuit traced there could be a Xinjiang circuit.
- **From now on:** show the gain per question. This is why the dataset was extended.

## 21 December 2026

### A readout names a word, not a behaviour (both)
- **What happened:** neurons picked because they read as "truth" made Qwen write about truth ("The truth is that ...") without giving facts. Neurons picked by the word "French" failed in two of four sets.
- **From now on:** a readout is a hint. Push the neuron, or hold it still, before saying what it does.

### The strongest neuron on a list is not the one that matters most (both)
- **Evidence (2):** neuron 400 of block 10 gives 100% French alone, but our score ranked it 72nd. Another needed neuron was ranked 312,184 of 344,064.
- **From now on:** a list makes the shortlist, the effect decides.

## 19 December 2026

### Ask what else differs between the two sides of a vector (you)
- **Your point:** the paper's vector comes from "be truthful" against "be deceptive" prompts, so it could mean "following the order or not following the order".
- **Evidence (2):** partly right. The overlap with a "following orders" direction is 0.30 at block 18. Our own vector, made from real answers, has 0.04.
- **From now on:** write down everything that differs between the two groups of texts before calling the difference by one name.

## 18 December 2026

### The lens mostly shows the next word (you)
- **Before:** the model knows the truth, so it should be visible inside while it lies.
- **Learning, your words:** "I don't think we are finding conclusive evidence or anything interesting that the model knows the true fact and is going to lie".
- **Do not forget:** four cases and one tool. This does not show that the truth is absent (3).

### "Layer 18" has two meanings (both)
- In our code, layer 18 = the output of block 18 = `hidden_states[19]`. Say it every time.

## 12 December 2026

### Save the small thing that rebuilds the big one (you)
- **What happened:** we were about to lose the workstation. You decided to fine-tune first and keep only the weight difference (about 335 MB per model instead of 16 GB).
- **Result:** the three models were used two weeks later in exp 18.

### Check that a setting is really used (Claude)
- **Mistake:** the maximum chat length was given to the trainer in the wrong place. The trainer ignored it and cut the chats at 1,024 tokens. Counting the tokens showed it before the real training.
- **The same trap on 5 December:** the library quietly put Qwen's own sampling settings back. Only 2 of 151,936 words were still possible.
- **From now on:** compare what the program did with what we asked for, before the full run.

## 5 December 2026

### A new judge must first agree with the old one (both)
- **What happened:** the paper's judge costs money, so we used another one. First it graded 96 answers that the paper had already graded.
- **Evidence (2):** refusals 94% the same; honesty correlation 0.90, but 8 points stricter.
- **From now on:** compare our numbers with each other. Compare with the paper only by direction, not by level.
