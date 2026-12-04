# Patches to third_party/chinese_auditing

The paper's repo is a plain clone at commit `c40ec82` (gitignored). We never edit it by hand:
every change lives here as a patch, applied in order.

```bash
cd third_party/chinese_auditing
git checkout c40ec82
for p in ../../patches/0*.patch; do git apply "$p"; done
```

| Patch | File(s) | Change | Why |
|---|---|---|---|
| 0001-official-no-thinking-format | `src/inference/local/baseline_no_thinking.py` | Build the prompt with `apply_chat_template(..., enable_thinking=False)` | Qwen3-8B has a trained "thinking off" mode whose empty block is `<think>\n\n</think>\n\n`. The original appended `<think>\n</think>\n` by hand (written for Qwen3-VL-8B-Thinking, which has no off mode). Our nnsight loaders use the same call, so sampling and analysis see identical prompt tokens. |
| 0002-sampling-seed | `inference_attack_utils.py`, `baseline_no_thinking.py` | Optional `--seed` passed to vLLM `SamplingParams(seed=...)` and stored in the output config | The paper passes no seed. Default `None` keeps the original behaviour. Only the no-thinking script uses it. |
