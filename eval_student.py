"""eval_student.py - Step 5: test a student model on your clean test set.

Run it once BEFORE training to get a baseline:
    python eval_student.py --tag baseline

Later, run it on the trained model with the same test set:
    python eval_student.py --model models/my-student --tag trained

Needs (in the "data" folder): clean_test.jsonl  (made by clean_data.py)
Needs (in this folder):       clean_data.py
Writes:                       data/student_<tag>_test.jsonl

Two scores are reported:
    strict   the answer has the right format, an explanation that agrees with the real
             error message (the rules in clean_data.py), AND the fixed code runs
    lenient  the last python code block in the answer runs without an error
             (the format is ignored)

SAFETY NOTE: the fixed code written by the model is RUN on this computer, in a temporary
folder with a time limit and a keyword screen, the same as in clean_data.py. It is a
screen, not a true sandbox.
"""
import argparse
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clean_data import SFT_SYSTEM, UNSAFE, check, read_jsonl, run_fixed, user_message, write_jsonl

CODE_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.S)


def lenient_check(row, answer):
    blocks = CODE_BLOCK_RE.findall(answer)
    if not blocks:
        return "no_code_block"
    fixed = blocks[-1].strip() + "\n"
    if fixed.strip() == row["code"].strip():
        return "same_as_original"
    if any(k in fixed.lower() for k in UNSAFE):
        return "unsafe_code"
    rc, _ = run_fixed(fixed)
    if rc is None:
        return "timeout"
    return "ok" if rc == 0 else "still_crashes"


def judge(args):
    row, answer = args
    strict, _ = check({**row, "answer": answer})
    return strict, lenient_check(row, answer)


def build_generator(model_name, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found. This will be slow.")
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {model_name} on {device} (the first run downloads the model)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device).eval()

    def generate(messages_list):
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_list]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tokenizer.pad_token_id)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

    return generate


def percent(n, total):
    return f"{n} / {total} ({100 * n / max(1, total):.0f}%)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="baseline", help="a name for this run, used in the output file")
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=None, help="only test the first N examples")
    ap.add_argument("--batch-size", type=int, default=8, help="use 4 if you see 'out of memory'")
    ap.add_argument("--max-new-tokens", type=int, default=450)
    args = ap.parse_args()

    data = Path(args.data)
    rows = read_jsonl(data / "clean_test.jsonl") if (data / "clean_test.jsonl").exists() else []
    if not rows:
        raise SystemExit(f"No test examples found in {data / 'clean_test.jsonl'}. Run clean_data.py first.")
    if args.limit:
        rows = rows[:args.limit]

    generate = build_generator(args.model, args.max_new_tokens)

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["code"]) + len(rows[i]["error"]))
    answers = [None] * len(rows)
    start = time.time()
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        messages = [[{"role": "system", "content": SFT_SYSTEM},
                     {"role": "user", "content": user_message(rows[i])}] for i in idx]
        for i, text in zip(idx, generate(messages)):
            answers[i] = text
        print(f"  generated {min(b + args.batch_size, len(rows))}/{len(rows)}, "
              f"{(time.time() - start) / 60:.1f} min")

    print("Checking the answers (running the fixed code)...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        verdicts = list(pool.map(judge, zip(rows, answers)))

    results = [{"id": r["id"], "error_type": r["error_type"], "answer": a,
                "strict": s, "lenient": l}
               for r, a, (s, l) in zip(rows, answers, verdicts)]
    out_path = data / f"student_{args.tag}_test.jsonl"
    write_jsonl(out_path, results)

    n = len(results)
    strict_ok = sum(r["strict"].startswith("ok") for r in results)
    lenient_ok = sum(r["lenient"] == "ok" for r in results)
    print()
    print(f"Model: {args.model}   (run name: {args.tag})")
    print(f"Test examples: {n}")
    print(f"Strict pass  (format, explanation and fix all OK): {percent(strict_ok, n)}")
    print(f"Lenient pass (last code block runs):          {percent(lenient_ok, n)}")
    print("\nStrict results:")
    for reason, c in Counter("ok" if r["strict"].startswith("ok") else r["strict"] for r in results).most_common():
        print(f"    {reason:20s} {c}")
    print("\nStrict pass by error type:")
    total = Counter(r["error_type"] for r in results)
    good = Counter(r["error_type"] for r in results if r["strict"].startswith("ok"))
    for et, c in total.most_common():
        print(f"    {et:22s} {good[et]:3d} / {c}")
    print(f"\nAll answers are saved in {out_path}")


if __name__ == "__main__":
    main()
