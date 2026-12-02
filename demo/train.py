"""LoRA SFT on gold-labelled chat rows; loss is taken on the assistant label tokens only."""
import argparse
import json
import pathlib
import random
import time

import modeling  # first: it imports unsloth before transformers
import metrics

import torch
from transformers import Trainer, TrainingArguments

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, row):
    """Prompt tokens get label -100; the label and <|im_end|> are the only supervised tokens."""
    msgs = row["messages"]
    prompt = tok(modeling.prompt_text(tok, msgs[:-1]), add_special_tokens=False)["input_ids"]
    answer = tok(msgs[-1]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (prompt + answer)[: modeling.MAX_SEQ]
    return {"input_ids": ids, "labels": ([-100] * len(prompt) + answer)[: modeling.MAX_SEQ]}


def collator(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda xs, v: xs + [v] * (n - len(xs))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], pad_id) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
        }
    return collate


def add_lora(model, rank, seed, backend):
    if backend == "unsloth":
        from unsloth import FastLanguageModel
        return FastLanguageModel.get_peft_model(
            model, r=rank, lora_alpha=rank, lora_dropout=0, bias="none", target_modules=TARGETS,
            use_gradient_checkpointing="unsloth", random_state=seed, max_seq_length=modeling.MAX_SEQ)
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0, target_modules=TARGETS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--backend", choices=["unsloth", "hf"], default="unsloth")
    ap.add_argument("--max-seq", type=int, default=modeling.MAX_SEQ)
    ap.add_argument("--grad-accum", type=int, default=1, help="keeps the effective batch when long rows force a small one")
    args = ap.parse_args()

    modeling.MAX_SEQ = args.max_seq
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model, tok = modeling.load(args.base, args.backend)
    model = add_lora(model, args.rank, args.seed, args.backend)

    rows = [r for p in args.train for r in metrics.load_chat(p)]
    random.Random(args.seed).shuffle(rows)
    train = [encode(tok, r) for r in rows]
    val = [encode(tok, r) for r in metrics.load_chat(args.val)]
    # A row cut at MAX_SEQ loses the end of its answer, so the model learns a broken record.
    truncated = sum(len(r["input_ids"]) == modeling.MAX_SEQ for r in train)
    if truncated:
        print(f"warning: {truncated} training rows hit --max-seq {modeling.MAX_SEQ}")

    trainer = Trainer(
        model=model, train_dataset=train, eval_dataset=val, data_collator=collator(tok.pad_token_id),
        args=TrainingArguments(
            output_dir=str(out / "ckpt"), per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            per_device_eval_batch_size=args.batch_size, num_train_epochs=args.epochs, max_steps=args.max_steps,
            # transformers 5 dropped warmup_ratio; a float below 1 here is the warmup fraction.
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0,
            bf16=True, logging_steps=10, eval_strategy="epoch", save_strategy="no", report_to="none",
            # transformers 5.17 replaced group_by_length=True with this; lengths come from input_ids.
            train_sampling_strategy="group_by_length",
            seed=args.seed, remove_unused_columns=False))
    trainer.train()
    model.save_pretrained(out)
    tok.save_pretrained(out)

    (out / "train_log.json").write_text(json.dumps({
        "args": vars(args), "train_rows": len(train), "val_rows": len(val), "truncated_rows": truncated,
        "wall_time_s": round(time.time() - start, 1), "gpu": torch.cuda.get_device_name(0),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "log_history": trainer.state.log_history}, indent=1))


if __name__ == "__main__":
    main()
