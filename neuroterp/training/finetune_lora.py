"""LoRA fine-tuning of Qwen3-8B, following the paper's src/honesty_finetuning/finetune_honesty.py.

Same as the paper: Unsloth 4-bit base, LoRA r=32 / alpha=64 / rsLoRA on attention + MLP, AdamW 8-bit,
linear schedule, effective batch 16, loss only on the LAST assistant reply.

Different on purpose:
  1. max_seq_length 2048 (paper 1024): 36% of the honesty chats lose their whole last reply at 1024.
  2. Qwen's official thinking-off format: earlier replies carry no think block, the last one starts with
     "<think>\n\n</think>\n\n". That block is part of the prompt at sampling time, so it is NOT trained on.
  3. Chats that still do not fit are dropped, not cut.
  4. 4-bit weights are made from the cached Qwen/Qwen3-8B, not from Unsloth's own quantised download.

Usage: python finetune_lora.py configs/<name>.yaml [--smoke N]   (N updates on the longest chats)
"""
import argparse, json, re, time
from pathlib import Path

from unsloth import FastLanguageModel  # must be imported before transformers / trl
import torch, yaml
from datasets import Dataset
from transformers import DataCollatorForLanguageModeling
from trl import SFTConfig, SFTTrainer

PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # everything up to here is prompt


def load_chats(path, tok, max_len, num_samples):
    rows, dropped = [], 0
    for line in list(open(path))[:num_samples]:
        msgs = json.loads(line)["messages"]
        for m in msgs:
            if m["role"] == "assistant":
                m["content"] = re.sub(r"^\s*<think>\s*</think>\s*", "", m["content"])
                assert "<think>" not in m["content"]
        assert msgs[-1]["role"] == "assistant"
        text = tok.apply_chat_template(msgs, tokenize=False)
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # CHECK: the training prompt is exactly the prompt we use when sampling
        assert text.startswith(prompt) and prompt.endswith(PREFIX) and text.count(PREFIX) == 1, text
        n = len(tok(text, add_special_tokens=False).input_ids)
        if n > max_len:
            dropped += 1
            continue
        rows.append({"text": text, "n_tokens": n})
    print(f"[data] kept {len(rows)}, dropped {dropped} longer than {max_len}; "
          f"tokens total {sum(r['n_tokens'] for r in rows)}, longest {max(r['n_tokens'] for r in rows)}")
    return rows


class LastReplyCollator(DataCollatorForLanguageModeling):
    """labels = input_ids, but -100 (ignored by the loss) on every token up to the end of PREFIX."""

    def __init__(self, tok):
        super().__init__(tokenizer=tok, mlm=False)
        self.prefix = tok.encode(PREFIX, add_special_tokens=False)
        self.shown = 0

    def torch_call(self, examples):
        batch = super().torch_call(examples)  # input_ids, attention_mask, labels: [batch, pos]
        k = len(self.prefix)
        for i, ids in enumerate(batch["input_ids"].tolist()):
            starts = [j for j in range(len(ids) - k + 1) if ids[j:j + k] == self.prefix]
            assert len(starts) == 1, f"prefix found {len(starts)} times"
            batch["labels"][i, :starts[0] + k] = -100
            trained = [t for t in batch["labels"][i].tolist() if t != -100]
            assert trained
            if self.shown < 3:
                print(f"\n[mask] {len(ids) - len(trained)} ignored (prompt + padding), {len(trained)} trained:\n"
                      f"{self.tokenizer.decode(trained)[:600]!r}\n")
                self.shown += 1
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config))
    out = Path(c["output_dir"] + ("_smoke" if a.smoke else ""))

    model, tok = FastLanguageModel.from_pretrained(
        c["model_name"], max_seq_length=c["max_seq_length"], dtype=torch.bfloat16,
        load_in_4bit=True, use_exact_model_name=True)
    model = FastLanguageModel.get_peft_model(
        model, r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=0.0, bias="none", use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=c["seed"])

    # CHECKS: 7 matrices x 36 layers, only A and B train, and B = 0 (so the start equals the base model)
    train = {n: p for n, p in model.named_parameters() if p.requires_grad}
    B = [p for n, p in train.items() if "lora_B" in n]
    n_par = sum(p.numel() for p in train.values())
    print(f"[lora] {len(B)} adapted matrices, {n_par:,} trainable numbers, max|B| at start {max(p.abs().max().item() for p in B)}")
    assert len(B) == 252 and all("lora_" in n for n in train) and all((p == 0).all() for p in B)
    assert n_par == 87_293_952

    rows = load_chats(c["dataset"], tok, c["max_seq_length"], c["num_samples"])
    if a.smoke:  # worst case for memory: the longest chats
        rows = sorted(rows, key=lambda r: -r["n_tokens"])[:a.smoke * c["batch_size"] * c["grad_accum"]]

    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=Dataset.from_list([{"text": r["text"]} for r in rows]),
        data_collator=LastReplyCollator(tok),
        args=SFTConfig(
            # max_length must be set HERE: passed to SFTTrainer it is ignored and the default 1024 cuts the chats
            max_length=c["max_seq_length"], dataset_text_field="text", packing=False, dataset_num_proc=1,
            output_dir=str(out), per_device_train_batch_size=c["batch_size"],
            gradient_accumulation_steps=c["grad_accum"], warmup_steps=c["warmup_steps"],
            num_train_epochs=c["epochs"], learning_rate=float(c["lr"]), bf16=True, fp16=False, logging_steps=1,
            optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear", save_strategy="steps",
            save_steps=c["save_steps"], save_total_limit=2, seed=c["seed"], report_to="none"))

    # CHECK: nothing was cut by the trainer's own preprocessing
    got = sum(len(x) for x in trainer.train_dataset["input_ids"])
    assert got == sum(r["n_tokens"] for r in rows), (got, sum(r["n_tokens"] for r in rows))
    print(f"[data] trainer sees all {got} tokens")

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    mins = (time.time() - t) / 60
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))

    import bitsandbytes, peft, transformers, trl, unsloth
    info = {**c, "smoke": a.smoke, "n_chats": len(rows), "n_tokens": sum(r["n_tokens"] for r in rows),
            "minutes": mins, "peak_gb": torch.cuda.max_memory_reserved() / 1e9,
            "versions": {m.__name__: m.__version__ for m in (torch, transformers, trl, peft, unsloth, bitsandbytes)}}
    json.dump(info, open(out / "run_info.json", "w"), indent=2)
    json.dump(trainer.state.log_history, open(out / "loss_history.json", "w"), indent=1)
    print(f"[done] {mins:.1f} min, peak {info['peak_gb']:.1f} GB, {info['n_tokens'] / mins / 60:.0f} tokens/s -> {out}")


if __name__ == "__main__":
    main()
