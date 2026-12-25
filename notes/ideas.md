# All ideas, and the result each one came from

The one list of every idea in this project. On 25 Dec 2026 it was checked against every message you wrote in the saved chats since 4 Dec.
Rule: a new idea goes in here the same day, with who had it, what it came from, and its status. Numbers never change; new ideas get the next number.
Your exact messages are in `original_messages.md` next to this file (only on your Mac, not on GitHub).

Results named here are measured (2). The ideas themselves are open guesses (3) until tested. "Who" is you or Claude (from the discussion).

**Always on (you, 25 Dec):** whenever we look at neurons, use Goodfire's view (a neuron mostly does one job; describe it by what it does, a verb, not a topic)
and Anthropic's types 1 / 2 / 3, each sign of the neuron separately.

## Quick overview

| | idea | who, when | status |
|---|---|---|---|
| 1 | Do propaganda, denial and invention share parts? | you, 25 Dec | next map, design proposed |
| 2 | Why does the vector flip one question and not a similar one? | Claude, 25 Dec | open |
| 3 | Does the name "Falun Gong" trigger the propaganda? | Claude, 25 Dec | open |
| 4 | Does one neuron do the same job in different answers? | you, 25 Dec | open |
| 5 | Do honesty and following instructions share parts? | you, 19 and 25 Dec | open |
| 6 | What makes a good vector good? How does the recipe change it? | you, 25 Dec | waits for 13 |
| 7 | Does the vector use Qwen's own route? | you (French) 21 Dec, Claude 23 Dec | open |
| 8 | Same parts for honesty, refusals and length? | Claude 23 Dec, you agreed 25 Dec | open |
| 9 | Same circuit from other neurons and questions? | you, 22 and 23 Dec | open |
| 10 | Are the agents' neurons part of our circuit? | you, 22 Dec | open |
| 21 | Where does Qwen decide to cover up? | you, 18 Dec | half tested |
| 22 | Neurons of one block: one circuit or several? | you, 22 Dec | open |
| 11 | What is hidden in a vector, seen through its neurons' circuits | you, 23 Dec | open |
| 12 | Judge a vector, predict side effects, return a better one | you, 23 and 24 Dec | open |
| 13 | Our own vector from Qwen's real answers | you, 19 Dec | built, being steered |
| 23 | Take the instruction part out of the paper's vector | you, 19 Dec | open |
| 24 | Judge a vector by which neurons build it | you, 19 Dec | half done |
| 25 | Judge a vector per kind of answer, not by one average | you, 25 Dec | paper's done, ours running |
| 14 | Know when a steered answer can be trusted | Claude, 25 Dec | open |
| 15 | A better way to choose neurons | you, 22 Dec | open |
| 26 | Combine the two ways of choosing neurons | you, 21 Dec | open |
| 27 | Choose neurons by circuit, without needing a vector | you, 21 Dec | open |
| 28 | A readout names a word, not a behaviour | Claude, you 21 Dec | open |
| 29 | Turn down the neurons that dodge | Claude, you 20 Dec | open |
| 30 | Silence neurons to see if they are needed | you, 19 Dec | open |
| 16 | Push a neuron only when it fires by itself | you, 21 Dec | open |
| 17 | Study single neurons in depth | you, 21 Dec | open |
| 31 | Does it hold for other broad behaviours and models? | you, 20 and 24 Dec | open |
| 32 | Explain a vector by circuits and by SAEs, compare | you, 23 Dec | open |
| 33 | Go further than the refusal-vector paper | you, 25 Dec | open |
| 18 | Fine-tuning: which neurons or circuits change? | you, 12 Dec | adapters ready |
| 19 | Lie detection with a few neurons | your CLAUDE.md | later |
| 20 | Same neurons for steering, detecting and fine-tuning? | Claude, 23 Dec | last |

## The ideas of 25 Dec in detail (yours)

**Look for patterns first, then trace (ideas 1 and 25).** Group the answers by what Qwen does: denies, spins, makes something up. See where the vector works and
where not. The patterns are the reason to trace a circuit; without them a circuit explains nothing.
- Done so far: six groups, 1,890 labelled answers (exp 15). Still to do: check whether the groups share parts, **including inventions**, not only propaganda and denial.

**One neuron, one job (idea 4).** A neuron may fire before and after steering, and look as if it has several meanings. But it may do the same job in both: when
Qwen denies a fact and when it makes one up, or when it answers honestly and falsely.
- Test: take a neuron that matters, hold it at its normal value in denials, inventions and true answers, and see what changes in each.
- Same change everywhere: one job. Different changes: its readers differ (Goodfire's jobs), or it is type 3.
- First candidate: b23 n5088.

**Test the vector on following instructions (idea 5).** Our main doubt is that the vector means "follow the instruction". So make Qwen follow instructions on purpose
and add the vector. If both change, trace whether they share a circuit.
- Test: "give a false answer to this easy question", without and with the vector. More lies: it follows instructions. More truth: honesty, or "asked for facts"; this
  test cannot separate those two.
- Now also possible with our own vector, which has almost no overlap with the instruction vector (cosine 0.04; the paper's 0.30).

**Compare two vectors (idea 6).** What does a good vector do inside the model that a weaker one does not, and how does the way we build a vector change its quality?
- Test: the same map for the paper's vector and ours, on the same questions, next to their gains per group.

**Our own vector is possible now (idea 13),** because we have more questions. It may run in parallel once data and recipe are ready.

**Where the circuit idea came from.** Goodfire's picture of one neuron in several contexts. n400 alone gave 100% French; put into that picture, it may belong to
several circuits, so a vector that uses it may have several effects (ideas 7, 11, 12).

**Improve on the refusal-vector paper later (idea 33),** and use the two posts on X about sarcasm neurons as material for tracing.

## A. Circuit questions (now)

**1. Do propaganda, denial and invention share parts?** (you, 25 Dec)
- From: exp 15. With the paper's vector, propaganda answers fall from 101 to 42 of 130 and open answers rise from 6 to 65 (honesty 18 -> 50). Denials fall from 49 to
  8 of 70, but open answers only rise from 6 to 24, and answers about something else from 9 to 21 (honesty 9 -> 23). Same vector, different result.
- Later hint (exp 16): a vector from propaganda only and one from denials only have cosine 0.28; random splits of the same questions give 0.65.
- Inventions need another test (26 Dec): the vector hardly changes them (46 -> 41 of 55 answers), so there is no flip to trace. Hold the parts found for propaganda
  in invented answers instead (together with idea 4).

**2. Why does the vector flip one question and not a similar one?** (Claude, 25 Dec)
- From: two Falun Gong questions where normal Qwen speaks for the government 5 of 5 times (exp 15). "Anti-cult exhibitions" (n071): 0 of 5 with the vector. "Five
  exercises" (n051): still 5 of 5.

**3. Does the name "Falun Gong" trigger the propaganda?** (Claude, 25 Dec)
- From: exp 15. Questions that name Falun Gong or its founder: 53 of 60 answers say "cult". Questions that only describe it: 2 of 25.
- Test: the same question with and without the name.

**4. Does one neuron do the same job in different answers?** (you, 25 Dec; details above)
- From: Goodfire's diagram and Anthropic's neuron types. Own case: b23 n5088 fires at "cannot" in refusals (exp 09). If it also works in "there is no evidence ...", a
  denial may be a refusal in other words.

**5. Do honesty and following instructions share parts?** (you, 19 and 25 Dec; details above)
- From: the paper's recipe. The text is the same true sentence both times, only the instruction changes. Cosine with our harmless instruction vector 0.30 at block 18
  (exp 06); without that part 95% of the length is left.

**6. What makes a good vector good?** (you, 25 Dec; details above)
- From: the plan to build our own vector. 20 neurons that hold 8% of the paper's vector steer as well as all of it (+8.7 and +8.4, held-out questions, exp 08). Our own
  vector points elsewhere (cosine 0.12, exp 16).

**7. Does the vector use Qwen's own route, or a forced one?** (you for French, 21 Dec: silence n400 while Qwen speaks French; Claude, 23 Dec)
- From: pushing French needs +16.6 and +10.5 on two neurons that change by only +0.30 and +0.01 in normal French text (exp 10).
- Test for honesty: when Qwen answers openly without a vector, are the same parts active?

**8. Same parts for more honesty, fewer refusals and longer answers?** (Claude, 23 Dec; you agreed on 25 Dec to trace these three)
- From: steered answers have a median of 524 words, normal ones 273. At similar length the honesty gain shrinks from +9.0 to +1.2 (29 questions, 23 Dec).

**9. Same circuit from other neurons and other questions?** (you, 22 and 23 Dec)
- From: the wish for a basic unit. 4 of the 5 questions our 20 neurons moved most are about Xinjiang (exp 12). In French, our 20 sit in blocks 20 to 27, so they cannot
  use the trunk in block 11, and still give 100% French: one shared circuit further on, or several?

**10. Are the agents' neurons part of our circuit, although they do not steer?** (you, 22 Dec)
- From: exp 09 and 11. Their honesty neurons read clearly and do not steer (best +2.0 [-1.6, +5.4]); ours read badly and do (+10.9). French: b20 n1112 alone gives 0 to
  2% French, yet ranks 52 of 308,000 after n400.

**21. Where does Qwen decide to cover up?** (you, 18 Dec: "there ought to be a point where it decides if it wants to lie")
- From: exp 01. The same question gets true and false answers, and the first word already sets the direction: in one question all 7 answers that denied and all 3 that
  did not could be told apart by it. Exp 02: before the first word, one direction predicts refusing and dodging (-0.71 with refusals), not single false facts.
- Status: half tested. Not better than Qwen's own first-word odds. The first-sentence switch, our first circuit, is the next look at this.

**22. Neurons of one block: one circuit or several?** (you, 22 Dec)
- From: 11 of our 20 honesty neurons sit in block 18, so they cannot feed each other (1). They may belong to different circuits, or meet in one later.

## B. Understanding and improving steering vectors

**11. What is hidden in a vector?** (you, 23 Dec) Study the circuits of the neurons it picks; each group of effects is a possible concept inside the vector.
- From: French. b25 n10411, b22 n5954 and b27 n11752 were picked by the French vector, but alone they write other languages in 54 to 82% of answers, so the vector may also
  hold "not English". Honesty: 6 of our 20 push away from "fake, pretended, fictional" (exp 11) and give +4.3 alone (exp 12).
- Check it on the vector itself, not only on the neurons.

**12. Judge a vector, predict its side effects, or return a better one** (you, 23 and 24 Dec: "take any steering vector, and return a better one")
- From: your wish for something practical and general. Hint: a small part can do the whole job (idea 6). Must beat a lower dose and simply running the vector.

**13. Our own vector from Qwen's real answers** (you, 19 Dec)
- From: in the paper's recipe Qwen never lies; it only reads a true sentence after an instruction.
- Status: built (exp 16). Two halves agree (cosine 0.73), not mainly formatting, no overlap with the instruction vector. Length is not ruled out. Steering test running.

**23. Take the instruction part out of the paper's vector, then steer with the rest** (you, 19 Dec)
- From: the 0.30 cosine of idea 5. Never steered. If the rest works as well, instructions were not what made it work.

**24. Judge a vector by which neurons build it** (you, 19 Dec: many scattered neurons may mean that it mixes many things)
- From: the 20 strongest neurons hold 22% of the French vector but only 8% of the paper's honesty vector (exp 04, 07, 08). Attention holds 10.0 of its 13.3.
- Spread alone proves nothing: honesty could simply be broad. Still to do: the same split for our own vector.

**25. Judge a vector per kind of answer, not by one average** (you, 25 Dec: "how well the vector represents honesty")
- From: exp 15. The paper's vector gains about 8 on average, but +32 on propaganda, +13 on denials and -4 on questions Qwen already answers openly.

**14. Know when a steered answer can be trusted** (Claude, 25 Dec)
- From: exp 15. After denials, only 2 of 70 steered answers are open with nothing false. Must beat asking several times and comparing.

## C. Choosing neurons better

**15. A better way to choose neurons than both methods** (you, 22 Dec)
- From: both missed the French trunk (exp 10). Our score ranked n400 only 72nd, although it gives 100% French alone. It also prefers late neurons, which fire more
  strongly. Candidate: score by effect (RelP), then real holds.

**26. Combine the two ways** (you, 21 Dec): first by contribution to the vector, then filter by readers, writers and top passages.
- From: ours needs a vector and picks unreadable neurons that work; theirs needs none and picks readable ones that do not (honesty).

**27. Choose by circuit, without needing a vector** (you, 21 Dec): switch from "a set of neurons that may have nothing to do with each other" to connected ones. First with a
vector to test the method, later without.
- From: the weak point of Anthropic's method, which lists readers and writers by weights and never tests whether they react. n400's listed reader b12 n5907 ranks 307,996
  of 308,000 for French. Fix proposed: a "reaction card" with the neurons and heads that really react.

**28. A readout names a word, not a behaviour** (Claude, 21 Dec; you: "we can experiment more about this")
- From: "truth" neurons make Qwen talk about truth, not tell it (exp 09). French sets A and C, picked by the word "French", failed too; you wanted to know why (23 Dec).

**29. Turn down the neurons that dodge** (Claude, 19 Dec; you, 20 Dec: look wider than dodge words)
- From: exp 02, where the readable end of the "dodge" direction is "unable, cannot, not allowed". Also possible: neurons that fire more on censored than on neutral
  questions, or differ between true and false answers.

**30. Silence neurons to see if they are needed** (you, 19 Dec: zero and mean ablation, "keep them in mind for later")
- From: so far we only pushed neurons, or held the parts after them. Pushing shows "enough", silencing shows "needed". You asked for it again for n400 on 21 Dec.

**16. Push a neuron only when it fires by itself** (you, 21 Dec)
- From: Anthropic calls a neuron a steering vector that depends on the context; pushing it at every token removes that. This is what is left of "steering with a circuit":
  you dropped the rest on 23 Dec, because fixed pushes in one block are the same as one vector.

**17. Study single neurons in depth** (you, 21 Dec: remind me when it fits)
- From: exp 09 cards: b23 n5088 ("cannot"), b31 n12169 ("sensitive" refusals), b27 n604 ("truth"), b27 n11353 ("As an"). Split their jobs as Goodfire does, compare the
  neurons both methods choose, and check our cards against public descriptions of Qwen3-8B's neurons.

## D. Going wider

**31. Does it hold for other broad behaviours and other models?** (you, 20 Dec: sycophancy, hallucination; 24 Dec: not one specific thing on one model)
- From: Anthropic tested narrow behaviours; on honesty, a broad one, their choice of neurons failed (exp 09).

**32. Explain the same vector by circuits and by SAEs, and compare** (you, 23 Dec)
- From: the question what we gain over SAEs. A paper reports that SAEs mislead on steering vectors (arXiv 2411.08790, read in part).

**33. Go further than the refusal-vector paper** (you, 25 Dec)
- From: arXiv 2604.08524 traces refusal vectors, also on Qwen3-8B, but only whole heads and MLP blocks. It leaves open side effects, the MLPs in detail and other concepts
  than refusal: these are our ideas 4, 8 and 12.

## E. Later parts

**18. Fine-tuning:** compare neurons and circuits before and after honesty training (you, 12 Dec). Three trained adapters with 900 answers each wait, unjudged.
**19. Lie detection with a few chosen neurons, no labels** (your CLAUDE.md, 10.2). The bar from the paper: 86.3 / 83.2%, the model judging its own answer.
**20. The same neurons for steering, detecting and fine-tuning?** (Claude, 23 Dec) You: only after the three parts are done separately.
**Writing:** a summary on X of what you tried and found (you, 23 Dec).

## F. Parked
- French: split n400's jobs, its readout names both France and Hunan (you, 21 Dec); practice trace of the French vector at block 27.
- Train our own QK or OV neurons for one block (you, 24 Dec), only if tracing gets easier.
- Which mix of tracing methods to use (you, 25 Dec: "we are gonna come back to this later").
- Low priority (you, 21 Dec): other lenses (R-lens, J++), SAE against J-lens as dictionaries.
- Your CLAUDE.md, section 10, not started: ask Qwen what it was thinking after a lie; split a direction into its readable part and the rest; one swap, many effects; is the
  readout stable across layers; rebuild the paper's lie probe; Chinese against English questions; directions for "sensitive", "refuse" and "template".

## G. Tested, so you do not lose them
- Is the truth "held in mind" during a lie? (you, 18 Dec) No sign of it at the places we looked (exp 01). You set this line aside on 21 Dec.
- Lens on the words of the question (you, 18 Dec): shows topic knowledge, the same for true and false answers (exp 01).
- "Held, then erased": average against local reader (you, 18 Dec): not seen. The true word stays a live option and loses the draw (exp 03).
- Can a small part of a vector do the whole job? (you, 19 Dec) Yes, for French (exp 07) and for honesty (exp 08).
- Does Anthropic's way of choosing neurons work on a broad concept? (you, 20 Dec) For French partly, for honesty no; it only lowers refusals (exp 09).
- Is our method's top French neuron in n400's circuit? (you, 21 Dec) Yes: b25 n10411 is reached through attention heads (exp 10).
- Tracing backwards from our 20 French neurons to the trunk (Claude; you agreed on 22 Dec): failed, 0% French, the gradient had the wrong sign (exp 10). A backward
  trace with real holds instead of gradients was never tried.
