"""train_student.py - Step 6: teach the small model with LoRA, on your own GPU.

Quick check first (about 32 examples, 1 round):
    python train_student.py --limit 32 --epochs 1 --out models/smoke

Real training:
    python train_student.py

Needs (in the "data" folder): sft_train.jsonl and sft_val.jsonl  (made by clean_data.py)
Needs (in this folder):       clean_data.py
Writes:                       models/my-student/         the finished model (LoRA merged in)
                              models/my-student/adapters/epoch-N/   a small save after every epoch

How it works: the model reads the program + error and must write the teacher's answer.
Only the answer part is scored (the question part is ignored for the loss). LoRA trains a
small set of extra weights instead of the whole model, so it fits in 4GB of GPU memory.

After training, test it on the same test set as before:
    python eval_student.py --model models/my-student --tag trained
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from clean_data import read_jsonl


def encode(tokenizer, messages, max_len):
    """Turn one chat example into (token ids, labels). Only the answer gets labels."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False).rstrip("\n")
    if not full.startswith(prompt):
        return None
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_len:
        return None
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def encode_all(tokenizer, rows, max_len, name):
    out = [e for e in (encode(tokenizer, r["messages"], max_len) for r in rows) if e is not None]
    skipped = len(rows) - len(out)
    print(f"{name}: {len(out)} examples ready" + (f", {skipped} skipped (too long)" if skipped else ""))
    return out


def batches(examples, micro, rng, pad_id, shuffle):
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), micro):
        chunk = [examples[j] for j in order[i:i + micro]]
        longest = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), longest), pad_id, dtype=torch.long)
        labels = torch.full((len(chunk), longest), -100, dtype=torch.long)
        mask = torch.zeros((len(chunk), longest), dtype=torch.long)
        for r, (a, b) in enumerate(chunk):
            ids[r, :len(a)] = torch.tensor(a)
            labels[r, :len(b)] = torch.tensor(b)
            mask[r, :len(a)] = 1
        yield ids, mask, labels


def batch_loss(model, ids, mask, labels, device):
    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:].to(device)
    n = (shift_labels != -100).sum()
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                           shift_labels.reshape(-1), ignore_index=-100, reduction="sum")
    return loss, n


@torch.no_grad()
def validation_loss(model, examples, micro, rng, pad_id, device):
    model.eval()
    total, count = 0.0, 0
    for ids, mask, labels in batches(examples, micro, rng, pad_id, shuffle=False):
        loss, n = batch_loss(model, ids, mask, labels, device)
        total += loss.item()
        count += n.item()
    model.train()
    return total / max(1, count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models/my-student")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--micro-batch", type=int, default=1, help="examples per step on the GPU")
    ap.add_argument("--grad-accum", type=int, default=16, help="steps added up before each update")
    ap.add_argument("--max-len", type=int, default=768, help="longer examples are skipped")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only use the first N training examples")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    data = Path(args.data)
    train_rows = read_jsonl(data / "sft_train.jsonl")
    val_rows = read_jsonl(data / "sft_val.jsonl")
    if args.limit:
        train_rows = train_rows[:args.limit]
        val_rows = val_rows[:max(4, args.limit // 8)]

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    if use_cuda and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
        print("WARNING: using float32 (no bf16 on this GPU, or no GPU). It needs more memory and is slower.")
    print(f"Device: {device}   dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = encode_all(tokenizer, train_rows, args.max_len, "train")
    val = encode_all(tokenizer, val_rows, args.max_len, "val")
    if not train or not val:
        raise SystemExit("No usable examples. Did you run clean_data.py?")

    print(f"Loading {args.model} (the first run downloads it)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora).to(device)
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    micro_per_epoch = math.ceil(len(train) / args.micro_batch)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total_steps))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    out = Path(args.out)
    print(f"\n{len(train)} train examples, {args.epochs} epochs, {total_steps} updates in total")
    print(f"Validation loss before training: {validation_loss(model, val, args.micro_batch, rng, tokenizer.pad_token_id, device):.3f}")

    step, start = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        running, running_n, micro_count = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for ids, mask, labels in batches(train, args.micro_batch, rng, tokenizer.pad_token_id, shuffle=True):
            loss, n = batch_loss(model, ids, mask, labels, device)
            (loss / n.clamp(min=1) / args.grad_accum).backward()
            running += loss.item()
            running_n += n.item()
            micro_count += 1
            if micro_count % args.grad_accum == 0 or micro_count == micro_per_epoch:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * lr_scale(step)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == total_steps:
                    elapsed = time.time() - start
                    eta = elapsed / step * (total_steps - step)
                    print(f"  epoch {epoch}  update {step}/{total_steps}  "
                          f"loss {running / max(1, running_n):.3f}  "
                          f"{elapsed / 60:.1f} min done, about {eta / 60:.0f} min left")
                    running, running_n = 0.0, 0
        val_loss = validation_loss(model, val, args.micro_batch, rng, tokenizer.pad_token_id, device)
        print(f"Epoch {epoch} finished. Validation loss: {val_loss:.3f}")
        model.save_pretrained(out / "adapters" / f"epoch-{epoch}")

    print("\nMerging the LoRA into the model and saving it...")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    print(f"Done. The model is in {out}")
    print(f"Test it with:  python eval_student.py --model {out} --tag trained")


if __name__ == "__main__":
    main()
