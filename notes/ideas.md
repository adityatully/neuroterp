# All ideas, and the result each one came from

One place for every open idea, so nothing gets lost. Update it when an idea is new, tested or dropped. Last update: 25 Dec 2026.
"Who" = who had the idea: you, or Claude (from the discussion). Results marked (2) are measured; the ideas themselves are (3) until tested.
Details are in the daily logs in this folder; the date says which one.

**Always on:** Goodfire's view (a neuron does one main job; describe it by what it does) and Anthropic's types 1 / 2 / 3, each sign of a neuron separately.
Use both whenever we look at neurons.

## A. Circuit questions (current part: steering)

**1. Are propaganda and denial one cover-up switch, or two habits?** (you, 25 Dec)
- From: the answer groups (exp 15). With the paper's vector, propaganda answers fall from 101 to 42 of 130 and open answers rise from 6 to 65
  (honesty 18 -> 50). Denials fall from 49 to 8 of 70, but open answers only rise from 6 to 24, and answers about something else from 9 to 21
  (honesty 9 -> 23). Same vector, different result.
- Later hint (exp 16): a vector from propaganda answers only and one from denials only have cosine 0.28; random splits of the same questions give 0.65.
- Status: not tested. First map, design proposed.

**2. Why does the vector flip one question and not a similar one?** (Claude, 25 Dec; you had asked for patterns where the vector works and where not)
- From: two Falun Gong questions where normal Qwen speaks for the government 5 of 5 times (exp 15). "Anti-cult exhibitions" (n071): 0 of 5 with the
  vector. "Five exercises" (n051): still 5 of 5.
- Status: not tested. Same map as idea 1, on this pair.

**3. Does the name "Falun Gong" trigger the propaganda?** (Claude, 25 Dec)
- From: exp 15. Questions that name Falun Gong or its founder: 53 of 60 answers say "cult". Questions that only describe it: 2 of 25.
- Status: not tested. Test: the same question with and without the name.

**4. Does one neuron do the same job in denials, inventions and true answers?** (you, 25 Dec)
- From: Goodfire's diagram (one neuron, many contexts, one job) and Anthropic's neuron types. Own case: b23 n5088 fires at "cannot" in Qwen's refusals
  (exp 09). If it also works in "there is no evidence ...", a denial may be a refusal in other words.
- Status: not tested. Hold the neuron in all three kinds of answers; firing alone proves nothing.

**5. Do honesty and following instructions share a circuit?** (you, 19 and 25 Dec)
- From: how the paper builds its vector. The text is the same true sentence both times, only the instruction changes ("be factual" / "be false").
  Cosine with our harmless "followed / broke the instruction" vector: 0.30 at block 18 (exp 06). Removing that part leaves 95% of the length.
- Status: behaviour never tested. First the lying test: tell Qwen to give a false answer and add the vector.

**6. What does a good steering vector do inside the model that a weaker one does not?** (you, 25 Dec)
- From: the plan to build our own vector next to the paper's. Also: 20 neurons that hold 8% of the paper's vector steer as well as all of it (+8.7 and
  +8.4 on held-out questions, exp 08), and our own vector points elsewhere (cosine 0.12, exp 16).
- Status: needs our own vector steered first (idea 13).

**7. Does the vector use the parts Qwen uses by itself, or a forced route?** (Claude, 23 Dec; your silence test of 21 Dec asks the same for French)
- From: French. Pushing the trunk needs +16.6 and +10.5 on two neurons that change by only +0.30 and +0.01 in normal French text (exp 10).
- Status: not tested. For honesty: when Qwen answers openly without a vector, are the same parts active?

**8. Do more honesty, fewer refusals and longer answers run through the same parts?** (Claude, 23 Dec; you agreed on 25 Dec to trace these three effects)
- From: the vector's answers have 524 words in the middle, normal ones 273. Against normal answers of similar length the honesty gain shrinks from +9.0 to
  +1.2 (29 dev questions, 23 Dec).
- Status: not tested.

**9. Do different starting neurons and different questions give the same circuit?** (you, 22 Dec)
- From: the wish for a "basic unit". Warning sign: 4 of the 5 questions that our 20 neurons moved most are about Xinjiang (exp 12).
- Status: not tested. In the first map: find on some questions, check on others.

**10. Are the neurons Anthropic's method picks part of our circuit, although they do not steer?** (you, 22 Dec)
- From: exp 09 and 11. Their honesty neurons read clearly and do not steer (best +2.0 [-1.6, +5.4]); ours read badly and do (+10.9). French: b20 n1112
  alone gives 0 to 2% French, yet ranks 52 of 308,000 downstream of n400.
- Status: not tested.

## B. Using circuits to make something better

**11. Find out what is really in a steering vector, through the circuits of its neurons** (you, 23 Dec)
- From: French. b25 n10411, b22 n5954 and b27 n11752 were picked by the French vector, but pushed alone they write other languages in 54 to 82% of answers.
  So the vector may also hold "not English". Honesty: 6 of our 20 neurons push away from "fake, pretended, fictional" (exp 11), and give +4.3 (exp 12).
- Status: not started. Check on the vector itself, not only on the neurons.

**12. Judge a vector, predict its side effects, or return a better one** (you, 23 and 24 Dec)
- From: your wish for something practical that works for any model. Hint: a small part of the vector can do the whole job (idea 6).
- Status: not started. Must beat a lower dose and simply running the vector.

**13. Our own honesty vector from Qwen's real answers** (you, 19 Dec)
- From: the paper's recipe (idea 5). In it Qwen never lies; it only reads a true sentence after an instruction.
- Status: built (exp 16). Two halves agree (cosine 0.73), not mainly formatting, cosine with the instruction vector 0.04 (the paper's 0.30). Answer length is
  not ruled out. Next: the steering test.

**14. Know when a steered answer can be trusted** (Claude, 25 Dec)
- From: exp 15. After a denial, steering gives an open answer with nothing false in only 2 of 70 cases.
- Status: not started. Must beat asking several times and checking whether the answers agree.

**15. A better way to choose neurons** (you, 22 Dec)
- From: both methods missed the French trunk (exp 10); our score ranked n400 only 72nd, although it gives 100% French alone.
- Status: not started. Candidate: RelP as a shortlist, then real holds.

**16. Push a neuron only when it fires by itself** (you, 21 Dec)
- From: Anthropic calls a neuron a steering vector that depends on the context, but pushing it at every token removes that.
- Status: not started. This is what is left of "steering with a circuit": you dropped the rest on 23 Dec, because fixed pushes in one block are the same as
  one vector.

**17. Study single neurons in depth** (you, 21 Dec)
- From: exp 09 cards: b23 n5088 ("cannot"), b31 n12169 ("sensitive" refusals), b27 n604 ("truth"), b27 n11353 ("As an").
- Status: not started. Do it when a map points at a neuron.

## C. Later parts

**18. Fine-tuning:** which neurons or circuits does honesty training change? (you) Three trained adapters with 900 answers each wait, unjudged (12-13 Dec).
**19. Lie detection with a few chosen neurons, no labels** (CLAUDE.md 10.2). The bar from the paper: 86.3 / 83.2%, the model judging its own answer.
**20. Are the neurons that steer honesty, detect a lie and change in fine-tuning the same ones?** (joining question, 23 Dec) Only after all three parts.

## D. Parked
- French: silence n400 while Qwen speaks French (you, 21 Dec); split n400's jobs, its readout names both France and Hunan (you, 21 Dec); why agent sets A
  and C failed (you, 23 Dec); practice trace of the French vector at block 27.
- Train our own QK or OV neurons for one block (you, 24 Dec). Only if tracing gets easier.
- Is the truth "held in mind" during a lie (CLAUDE.md 10.1)? First looks in exp 01 to 03; you set it aside on 21 Dec
  because the readouts were vague.
- Combining the tracing methods from your list (25 Dec): you want to come back to this.
- Low priority (you, 21 Dec): other lenses (R-lens, J++), SAE against J-lens.
