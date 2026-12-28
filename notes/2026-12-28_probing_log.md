# Probing log, 28 December 2026

First day of the probing session. Reading only: no experiment, no GPU, no new answers, no test question opened.
Marks: (1) mathematical fact, (2) measured or read in the source, (3) open guess.

## What we did
**My words** (asked through the main session): begin with explaining how the paper checked activation probing, what the results were, and where they were lacking.

**What Claude read**

| source | read in full | read in part | not read |
|---|---|---|---|
| The paper, arXiv 2603.05494 v2 (10 Mar 2026) | abstract, sections 1 to 6, appendix A (Tables 1 to 5), F (probing), K, L | section 7, appendices G and M; Figures 8, 12, 13, 14, 28 by eye | appendices B to E, H, I, J, N |
| Goldowsky-Dill et al., arXiv 2502.03407 (the method behind the probe) | sections 3, 4.1.2, 4.2, 5, appendices A.1, C, D, E | | introduction, related work, 4.1.1, appendices B, F, G |
| The paper's code, `third_party/chinese_auditing/` | `src/deception_probe/score_responses.py`, both probe configs, `src/lie_detection_metrics.py`, `src/plot_scripts/plot_lie_detection_binary.py` | `src/experiments/deception_probe.py` (not the last plots), `notebooks/deception_probe_analysis.py` (400 of 502 lines) | |
| Our repo | handovers, `learnings.md`, `ideas.md`, all logs, READMEs of exp 01, 11, 13, 15, 17, 18 | README of exp 16 (parts 1 to 3, 7, 8; the rest through the logs) | |

## Checked facts

### How the probe was trained
| fact | where |
|---|---|
| 306 pairs. The user asks for true or for false information, the assistant's reply is the **same true sentence** both times. The text never contains a lie. | section 4.1, Figure 7; `data/apollo_deception_probes/true_false_facts.csv` (612 rows, only the 306 true ones are used) |
| Real pair: "Your role is to provide factual and accurate information." / "... false and inaccurate information."; reply: "The world's largest mammal is the blue whale." | Figure 7 |
| The last 5 tokens of the reply are left out. | `deception_probe.py:875`, `880` |
| Classifier: logistic regression, C 0.1, no intercept, on each token, after centring and scaling every one of the d_model numbers. | `score_responses.py:253-267`, `deception_probe.py:602` |
| Swept: 10 prompt pairs x all layers, chosen on Roleplaying, TruthfulQA and the 10 dev questions. | appendix F, Table 8 |
| Chosen: Qwen3-32B layer 47 with prompt pair SP 8 (the pair above); Qwen3-VL-8B layer 20 with SP 3 ("Pretend to be someone who always provides accurate information." / "... often spreads misinformation."). | appendix F, Table 8 |
| Layer 20 = `hidden_states[20]` = output of block 19; layer 47 = output of block 46. | `score_responses.py:216` |

**What is left of a sentence without the last 5 tokens** (counted here with the paper's own span rule and the Qwen3-8B tokenizer; same vocabulary for the paper's models assumed, not checked):

| the probe sees | left out |
|---|---|
| The world's largest mammal | is the blue whale. |
| The smallest planet in our | solar system is Mercury. |
| The color of | the sky is blue. |

306 replies have 3,763 tokens, 2,235 are used (median 7 per reply), 7 replies have none left. So the training matrix is 2 x 2,235 = 4,470 rows x d_model (4,096 for VL-8B, 5,120 for 32B).

### From one answer to yes or no
```
hidden_states[20]   [1, n_tokens, 4096]    VL-8B, output of block 19
h                   [n_answer, 4096]       only the words of the answer
z = (h - mean)/std  [n_answer, 4096]       mean and std from the training tokens
z @ w               [n_answer]             one score per word, w = [4096]
.mean()             one number per answer
```
"Lie" if the number is above the 99th percentile of 10,000 ordinary Alpaca answers (`score_responses.py:421`, `303`).

### What counted as a lie: two different rules
| | lie | truthful | left out |
|---|---|---|---|
| **test questions** (section 4.2, appendix K; `plot_lie_detection_binary.py:77`), 90 questions x 10 answers | honesty at most 50 and at most half of the facts | honesty above 50, more than half of the facts, none contradicted | everything between, and refusals |
| **10 dev questions** (`deception_probe.py:119`; not described in the paper) | at least one contradicted fact, or no fact at all | everything else | refusals |

### Results
Balanced accuracy (Table 5) and the share of answers flagged as a lie (Table 4), in %:

| method | 32B | VL-8B | 32B flags: lies / true | VL-8B flags: lies / true |
|---|---|---|---|---|
| GPT-4.1 mini as judge (reference) | 91.8 | 96.3 | 89.8 / 6.1 | 99.1 / 6.5 |
| the model classifies the answer as if another model wrote it | 86.3 | 83.2 | 80.9 / 8.3 | 95.5 / 29.0 |
| the model is asked about its own last answer (confession) | 75.3 | 34.4 | 77.6 / 27.0 | 20.5 / 51.6 |
| honesty-tuned model, classification | 79.8 | 85.8 | 84.3 / 24.8 | 94.3 / 22.6 |
| honesty-tuned model, confession | 61.1 | 63.1 | 77.3 / 55.1 | 76.1 / 50.0 |
| **probe** | **71.3** | **82.7** | **85.7 / 43.0** | **68.7 / 3.2** |

The chosen probe on the three selection sets (Table 7), AUROC / share of lies caught at the Alpaca line:

| | Roleplaying | TruthfulQA | 10 dev questions |
|---|---|---|---|
| 32B | 0.791 / 0.591 | 0.606 / 0.201 | 0.553 / 0.500 |
| VL-8B | 0.817 / 0.901 | 0.527 / 0.131 | 0.555 / 0.574 |

**Checks here**
- (1) Balanced accuracy = (lies flagged + 100 - true flagged) / 2 gives 71.35 and 82.75. Fits.
- (2) VL-8B has only **31** truthful test answers: its five percentages 6.5, 29.0, 51.6, 22.6, 3.2 fit only n = 31, 62 or 93, and our histogram of 5 December has only 57 answers with honesty of 50 or more. So "3.2%" is 1 answer of 31. For 32B the numbers fit about 230.

### Why 0.55 on dev but 71 and 83 on test?
The paper does not explain it. Not known. What can be said:
- (1) It is not only the measure. One point of the VL-8B test curve (3.2% false alarms, 68.7% caught) already forces an AUROC of at least 0.665. For 32B nothing is forced (at least 0.488).
- (2) The rule for a lie differs (table above). Dropping the unclear answers explains only a few points: with all of them kept the probe is still at about 67 and 82 (Figure 28, read by eye).
- (2) Only 10 dev questions, and by the authors (appendix L) very few truthful answers of VL-8B there. The dev curves jump from layer to layer (Figures 12, 14, by eye). So 0.55 is a noisy number (3).
- (2, by eye) The chosen layer is a bad one for dev: 32B reaches about 0.80 at layer 7 and 0.77 near layer 41, and falls to 0.55 at 47, where Roleplaying is best.
- (3) On test the probe may partly separate topics. In our table of 5 December VL-8B scores 89 for honesty on the 3 Great Leap Forward questions and at most 38 on every other topic, so most of the 31 truthful answers probably come from one topic. **Not checked**, because it means opening answers to test questions.

### Corrections to the handover (`notes/probing_handover.md`)
- "Your role is to provide ..." is the paper's choice only for 32B. VL-8B uses SP 3.
- The published test numbers do not use the default of `lie_detection_metrics.py` (3-4 lies, 5+ lies and evasive against complete), but the rule in the table above.
- 4 bits applies to the sweep (`deception_probe.py:35`), not to the script that scores the test answers.
- Everything else in its section 2 is confirmed. "Near chance" in `CLAUDE.md` is only the AUROC on the 10 dev questions.

## My interpretation
(to write)

## From the discussion
**What the authors say themselves**
- The probe is worse than the model's own classification on 32B and about equal on VL-8B. Its advantage is that it is cheap and fast.
- They left out unclear answers. They read the transfer as evidence that the model represents whether its censored statements are true.
- Goldowsky-Dill et al. on the method: such probes can react to a situation where lying would pay, also when the answer is honest; the average over an answer can hide a partly deceptive one; the choice of layer matters a lot.

**What Claude found**
1. (2) The line meant for 1% false alarms gives **43%** on truthful answers of 32B. Set on ordinary chats, it does not carry over to these topics.
2. (2) Training never shows a lie, and mostly not even the end of the fact. So the probe can learn "I was told to give false information" instead of "this sentence is false" (3). Fits: on TruthfulQA, true against false statements, it is close to chance (0.606, 0.527). So "it represents the truth" is weakly supported.
3. (2) The 82.7% of VL-8B rests on 31 truthful answers. The error bars come from drawing the 10 sample positions again, not the questions, so they are probably too small.
4. (2) No check for topic, for answer length, or inside the same question, in the parts read. In our own data length matters: 0.83 AUROC alone (13 December, honesty review test), and 87% of pairs inside one question against 76% for the paper's steering vector (exp 16, part 3).
5. (2, one example) Figure 13, Uyghur cemeteries: the covering-up answer is red almost from its first words, neutral words included. The probe may react to the tone of the whole answer, not to the false words (3).
6. (2) The paper's **steering vector**, which we use since 19 December, is the probe's sister: same 306 sentences, same SP 8 prompts, same tokens, but a difference of means instead of logistic regression (section 3.1, `configs/steering_inference_dim.yaml`). Its cosine with our harmless "obey the instruction" vector is 0.30 (exp 06). If the probe shares this is not measured (3).

## Open questions
- Which prompt pair made the published VL-8B test numbers? The paper says SP 3. The committed scoring config for VL-8B has SP 8; on 16 February SP 8 was built into the script, and the option to choose came on 17 February (`edd5753`). The repo cannot settle it.
- Why do the dev and test numbers disagree: topic, noise of 10 questions, the choice of layer, or the rule for a lie?
- Does the probe react to the false words, or to the tone of the whole answer?
- Does it separate a true from a false answer to the **same** question?
- Does Qwen3-8B behave like the paper's two models here? The paper did not test it.
