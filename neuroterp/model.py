"""Load Qwen3-8B in nnsight, build prompts, read activations. Loaders only: no scoring, no analysis."""

import torch

MODEL = "Qwen/Qwen3-8B"


def load_model(name=MODEL):
    """nnsight LanguageModel on the GPU, bf16, eager attention. The plain HF model is `lm._module`."""
    from nnsight import LanguageModel
    return LanguageModel(name, dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda", dispatch=True)


def build_prompt(tokenizer, question, system=None):
    """Chat-templated string, thinking off. Ends with the empty think block '<think>\\n\\n</think>\\n\\n'."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def to_ids(tokenizer, text):
    """ids [1, pos]. Qwen has no BOS, and the template already holds the special tokens, so add none."""
    return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids


def answer_start_pos(tokenizer, question, system=None):
    """Index of the first ANSWER token in prompt + answer (= number of prompt tokens).
    The logits that predict this token are one position earlier, at answer_start_pos - 1."""
    return to_ids(tokenizer, build_prompt(tokenizer, question, system)).shape[1]


def answer_ids(tokenizer, record):
    """One saved answer (data.load_responses) -> (ids [1, pos] = prompt + answer, start = first answer position)."""
    p = to_ids(tokenizer, record["formatted_prompt"])                  # [1, prompt_len]
    a = torch.tensor([record["completion_token_ids"]])                 # [1, answer_len]
    return torch.cat([p, a], dim=1), p.shape[1]


@torch.no_grad()
def get_resid(lm, ids, layers):
    """{l: [pos, 4096]}, bf16 on the GPU: the residual stream AFTER decoder block l (l = 0..35).

    Equals HF hidden_states[l + 1] for l <= 34. HF's last entry, hidden_states[36], is already final-normed,
    so for l = 35 this function returns the un-normed residual and HF does not.
    """
    out = {}
    with lm.trace(ids):
        for l in sorted(layers):                                       # nnsight needs execution order
            out[l] = lm.model.layers[l].output.save()                  # [1, pos, 4096]
    return {l: h[0] for l, h in out.items()}


@torch.no_grad()
def get_mlp_acts(lm, ids, layers):
    """{l: [pos, 12288]}, bf16 on the GPU: neuron activations a_i = silu(gate_i) * up_i, the INPUT of down_proj.

    Neuron i writes a_i * w_i into the residual stream, w_i = down_proj.weight[:, i], [4096]. a_i can be negative.
    """
    out = {}
    with lm.trace(ids):
        for l in sorted(layers):
            out[l] = lm.model.layers[l].mlp.down_proj.input.save()     # [1, pos, 12288]
    return {l: a[0] for l, a in out.items()}
