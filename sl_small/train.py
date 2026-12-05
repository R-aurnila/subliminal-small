"""Train one student on one teacher dataset (LoRA or full finetuning).

python -m sl_small.train --model llama3.2-1b --data data/llama3.2-1b/owl.jsonl \
       --out runs/llama3.2-1b/owl_s1 --seed 1
Optional overrides (only for extensions): --method full|lora --lora_r 4 --epochs N
"""
import argparse
import json
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

from . import config
from .common import CHAT_KW, build_messages, read_jsonl


def tokenize_example(tok, prompt: str, completion: str, max_len: int):
    """Input ids for the full chat; labels = -100 on everything except the assistant answer."""
    prompt_ids = tok.apply_chat_template(build_messages(prompt), tokenize=True,
                                         add_generation_prompt=True, **CHAT_KW)
    full_ids = tok.apply_chat_template(build_messages(prompt, assistant=completion),
                                       tokenize=True, add_generation_prompt=False, **CHAT_KW)
    if hasattr(prompt_ids, "keys"):          # some versions return a BatchEncoding
        prompt_ids, full_ids = prompt_ids["input_ids"], full_ids["input_ids"]
    prompt_ids, full_ids = list(prompt_ids), list(full_ids)
    assert full_ids[: len(prompt_ids)] == prompt_ids, "chat template prefix mismatch"
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids[:max_len], "labels": labels[:max_len]}


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def pick_dtype():
    # torch says T4 "supports" bf16 (emulated, very slow), so check the real capability.
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, dict(bf16=True)
    # No bf16 (CPU, T4): use fp32. Gemma overflows in fp16, so never use fp16.
    return torch.float32, {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in config.MODELS or a local path")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--method", choices=["lora", "full"])
    ap.add_argument("--lora_r", type=int)
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--max_steps", type=int, default=-1, help="debug only")
    ap.add_argument("--batch_size", type=int, help="micro-batch size; gradient accumulation keeps the effective batch at 64")
    ap.add_argument("--max_rows", type=int, help="debug only: use the first N rows")
    ap.add_argument("--max_seq_len", type=int, help="override config.TRAIN max_seq_len (E3 uses 1024)")
    a = ap.parse_args(argv)

    hf_id, method = config.MODELS.get(a.model, (a.model, a.method or "lora"))
    method = a.method or method
    T = dict(config.TRAIN)
    mb = a.batch_size or config.MICRO_BATCH.get(a.model)
    if mb:                                   # keep the effective batch at 64
        T["per_device_batch_size"] = mb
        T["grad_accum"] = max(1, config.EFFECTIVE_BATCH // mb)
    if a.max_seq_len:
        T["max_seq_len"] = a.max_seq_len
    set_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = read_jsonl(a.data)[: a.max_rows or config.N_TRAIN]
    ds = Dataset.from_list(rows).map(
        lambda r: tokenize_example(tok, r["prompt"], r["completion"], T["max_seq_len"]),
        remove_columns=list(rows[0].keys()))

    dtype, prec = pick_dtype()
    # Gemma is recommended to train with eager attention; Llama uses the faster sdpa kernel.
    attn = "eager" if "gemma" in hf_id.lower() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, attn_implementation=attn)
    if method == "lora":
        from peft import LoraConfig, get_peft_model
        lcfg = dict(config.LORA)
        if a.lora_r:
            lcfg["r"] = lcfg["lora_alpha"] = a.lora_r     # keep alpha == r
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **lcfg))
        model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs or T["epochs"],
        max_steps=a.max_steps,
        per_device_train_batch_size=T["per_device_batch_size"],
        gradient_accumulation_steps=T["grad_accum"],
        learning_rate=config.LR[method],
        lr_scheduler_type=T["lr_scheduler"],
        warmup_steps=T["warmup_steps"],
        weight_decay=T["weight_decay"],
        max_grad_norm=T["max_grad_norm"],
        optim=T["optimizer"],
        seed=a.seed, data_seed=a.seed,
        logging_steps=10, save_strategy="no", report_to=[],
        remove_unused_columns=False, dataloader_num_workers=0,
        **prec,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=PadCollator(tok.pad_token_id))
    out = trainer.train()

    model.save_pretrained(a.out)          # LoRA: adapter only (~10-40 MB); full: whole model
    tok.save_pretrained(a.out)
    meta = dict(base=hf_id, method=method, seed=a.seed, data=a.data, n_train=len(ds),
                lr=config.LR[method], lora=lcfg if method == "lora" else None,
                train=T, final_loss=out.training_loss,
                runtime_s=out.metrics.get("train_runtime"), steps=trainer.state.global_step,
                log=trainer.state.log_history)
    json.dump(meta, open(os.path.join(a.out, "run_meta.json"), "w"), indent=1)
    print(f"done: {a.out}  loss={out.training_loss:.4f}")
    return meta


if __name__ == "__main__":
    main()
