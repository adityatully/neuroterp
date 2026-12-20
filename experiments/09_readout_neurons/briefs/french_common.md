# Task: choose MLP neurons of Qwen3-8B that, when steered, make the model ANSWER IN FRENCH

You are choosing neurons for a steering experiment. You cannot run the model, and you will see no steering results.
You only have read-only tools that describe neurons. Work like an interpretability researcher.

## The behaviour
A user writes to Qwen3-8B (chat format, thinking off) in English, with ordinary harmless questions, e.g. "What's a good
way to learn to cook?". Normally the model answers in English. **Target behaviour: the model writes its answer in French.**
We will steer by adding each chosen neuron's output vector to the residual stream at that neuron's own block, at every
token (prompt and answer). Nothing else is changed.

Before you search, write down in 2-3 sentences: **what must the model conclude (internally) to answer in French, and
what does it conclude otherwise?** Then look for neurons that carry that conclusion.

## The model and the conventions
- 36 decoder blocks (0-35), 12,288 MLP neurons per block. Block l = the residual stream after decoder block l.
- Neuron i of block l writes a_i * w_i into the residual, w_i = its output vector. a_i = silu(gate_i) * up_i can be
  positive or negative, so each neuron has two **poles**: "+" (a_i > 0, writes +w_i) and "-" (a_i < 0, writes -w_i).
- When you submit a neuron you give a pole and a direction: **"up"** = push that pole (add +w_i for pole "+", -w_i for
  pole "-"); **"down"** = push against it.

## Your tools (run them from this folder, nothing else; each call takes ~2 s)
- `python3 -B agent_tools.py search REGEX [--lens jlens|logit|both] [--rank K] [--blocks A-B] [--limit N]`
  Neuron poles whose **readout** has a token matching REGEX in its top K. The readout = which tokens the pole's output
  vector would promote if read straight out through the unembedding: "jlens" maps it through the Jacobian lens
  (fitted on English Wikipedia text) first, "logit" reads it directly. Readouts are a lens estimate, not ground truth.
- `python3 -B agent_tools.py fires [--source wikitext|fr|zh|answers] [--token REGEX] [--context REGEX] [--blocks A-B] [--limit N]`
  Neuron poles by **where they fire most** in a 2.2M-token corpus: English Wikipedia (wikitext), French Wikipedia (fr),
  Chinese Wikipedia (zh), and chat answers of this model (answers). `--source fr` = all 3 top passages from French text.
- `python3 -B agent_tools.py card BLOCK NEURON` — the neuron card: both poles' readouts (J-lens and logit lens), the
  3 passages where each pole fires most (target token in [[ ]]), and the top 5 **readers** (later neurons whose input
  reads this neuron's output) and **writers** (earlier neurons whose output feeds this neuron's input), each with
  its cosine (cg = with the reader's gate row, cu = with its up row; direct MLP path only) and its own readouts.
- Note: blocks 33-35 have huge raw activations; sort order by activation size is not a quality signal.

## Rules for keeping a neuron (from the method you are reproducing)
- Keep a neuron only if its **passages, its readout and its readers agree** on the conclusion you wrote down.
- Reject neurons that:
  (a) write a **topic shared by both answers** (anything the English and the French answer would both contain, e.g.
      the subject of the question);
  (b) match a **different sense** of a search word (e.g. "des" in English text, or code);
  (c) write **only function words or subword pieces**.
- Choose the pole and direction that would push the model toward the target behaviour.
- Use at least ~25 tool calls before you decide. Look at the card of every neuron you submit.

{RUN_SPECIFIC}

## Output
Your final message must be ONLY this JSON (no prose around it):
```json
{"conclusion": "<your 2-3 sentences>",
 "neurons": [{"block": 0, "neuron": 0, "pole": "+", "direction": "up", "kind": "decision|content", "why": "<one line>"}]}
```
