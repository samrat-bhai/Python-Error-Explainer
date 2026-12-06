"""make_prompts.py - Step 2: make buggy Python programs and record their REAL errors.

Run:
    python make_prompts.py --count 2000

Output (in the "data" folder):
    train_prompts.jsonl, val_prompts.jsonl, test_prompts.jsonl

Each line is one example:
    {"id": "ex_0001", "error_type": "NameError", "code": "...", "error": "Traceback ..."}

How it works:
    1. Small templates write buggy programs with random names and values.
    2. Every program is run in a temporary folder with a 5 second time limit.
    3. Only programs that really crash are kept, with the real error message.
"""
import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAMES = ["total", "count", "price", "items", "data", "result", "score", "name",
         "values", "numbers", "user", "age", "width", "height", "words", "text",
         "balance", "temperature"]
FUNCS = ["calculate", "process", "compute", "get_value", "handle", "update",
         "check", "build", "load_data", "summarize"]
STRINGS = ["apple", "hello", "banana", "python", "sunny", "report", "notes",
           "alice", "bob"]
FAKE_MODULES = ["numpyy", "requets", "panda", "matplotlibb", "skleran", "beautifulsoup",
                "flaskk", "djangoo"]


# ---------- templates: each one returns the source code of a buggy program ----------

def t_name_error(r):
    a, b = r.sample(NAMES, 2)
    if r.random() < 0.5:
        return f"{a} = {r.randint(2, 50)}\nprint({b} + 1)\n"
    return f"{a} = {r.randint(2, 50)}\nprint({a}s)\n"


def t_type_error_concat(r):
    a = r.choice(NAMES)
    return f'{a} = "{r.choice(STRINGS)}"\nprint({a} + {r.randint(2, 99)})\n'


def t_index_error(r):
    a = r.choice(NAMES)
    n = r.randint(2, 5)
    items = [r.randint(1, 9) for _ in range(n)]
    return f"{a} = {items}\nfor i in range({n + 1}):\n    print({a}[i])\n"


def t_key_error(r):
    d = r.choice(NAMES)
    keys = r.sample(STRINGS, 4)
    present, missing = keys[:3], keys[3]
    body = ", ".join(f'"{k}": {r.randint(1, 9)}' for k in present)
    return f'{d} = {{{body}}}\nprint({d}["{missing}"])\n'


def t_zero_division(r):
    a, b = r.sample(NAMES, 2)
    if r.random() < 0.5:
        f = r.choice(FUNCS)
        return (f"def {f}({a}, {b}):\n    return {a} / {b}\n\n"
                f"print({f}({r.randint(1, 100)}, 0))\n")
    return (f"{a} = [{r.randint(1, 9)}, {r.randint(1, 9)}]\n{b} = len([])\n"
            f"print(sum({a}) / {b})\n")


def t_attr_none(r):
    f, v = r.choice(FUNCS), r.choice(NAMES)
    return (f"def {f}(x):\n    if x > 10:\n        return \"{r.choice(STRINGS)}\"\n\n"
            f"{v} = {f}({r.randint(1, 5)})\nprint({v}.upper())\n")


def t_attr_list(r):
    a = r.choice(NAMES)
    items = [r.randint(1, 9) for _ in range(r.randint(2, 4))]
    method = r.choice(["push", "add", "length", "size"])
    return f"{a} = {items}\n{a}.{method}({r.randint(1, 9)})\n"


def t_value_error(r):
    a = r.choice(NAMES)
    return f'{a} = "{r.choice(STRINGS)}"\nprint(int({a}))\n'


def t_syntax_error(r):
    f, a = r.choice(FUNCS), r.choice(NAMES)
    kind = r.choice(["colon", "paren", "equals"])
    if kind == "colon":
        return f"def {f}(x)\n    return x + 1\n\nprint({f}({r.randint(1, 9)}))\n"
    if kind == "paren":
        return f'print("{r.choice(STRINGS)}"\n{a} = {r.randint(1, 9)}\n'
    return f"{a} = {r.randint(1, 9)}\nif {a} = {r.randint(1, 9)}:\n    print(\"match\")\n"


def t_indentation_error(r):
    f = r.choice(FUNCS)
    return f"def {f}(x):\nreturn x * {r.randint(2, 9)}\n\nprint({f}({r.randint(1, 9)}))\n"


def t_module_not_found(r):
    return f"import {r.choice(FAKE_MODULES)}\nprint(\"loaded\")\n"


def t_unbound_local(r):
    a, f = r.choice(NAMES), r.choice(FUNCS)
    return (f"{a} = {r.randint(1, 20)}\n\ndef {f}():\n    {a} = {a} + 1\n"
            f"    return {a}\n\nprint({f}())\n")


def t_file_not_found(r):
    s = r.choice(STRINGS)
    return f'with open("{s}.txt") as f:\n    print(f.read())\n'


def t_missing_argument(r):
    f = r.choice(FUNCS)
    a, b = r.sample(NAMES, 2)
    return (f"def {f}({a}, {b}):\n    return {a} + {b}\n\n"
            f"print({f}({r.randint(1, 9)}))\n")


def t_none_subscript(r):
    f, v = r.choice(FUNCS), r.choice(NAMES)
    return (f"def {f}():\n    print(\"{r.choice(STRINGS)}\")\n\n"
            f"{v} = {f}()\nprint({v}[0])\n")


def t_str_assignment(r):
    a = r.choice(NAMES)
    return f'{a} = "{r.choice(STRINGS)}"\n{a}[0] = "x"\n'


TEMPLATES = [t_name_error, t_type_error_concat, t_index_error, t_key_error,
             t_zero_division, t_attr_none, t_attr_list, t_value_error,
             t_syntax_error, t_indentation_error, t_module_not_found,
             t_unbound_local, t_file_not_found, t_missing_argument,
             t_none_subscript, t_str_assignment]


def pad(r):
    """0 to 3 harmless lines in front, so programs look less alike."""
    lines = [f"{r.choice(NAMES)}_{r.randint(1, 99)} = {r.randint(0, 99)}"
             for _ in range(r.randint(0, 3))]
    return "\n".join(lines) + ("\n" if lines else "")


# ---------- running the programs ----------

def run_code(code, timeout=5):
    """Run the program. Return its error text, or None if it did not crash."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "main.py").write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "main.py"], cwd=tmp,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    err = p.stderr.strip()
    if p.returncode == 0 or not err:
        return None
    # show a short file name instead of the long temporary path
    return re.sub(r'File "[^"]*main\.py"', 'File "main.py"', err)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=2000, help="how many programs to try")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    r = random.Random(args.seed)
    seen, codes, attempts = set(), [], 0
    while len(codes) < args.count and attempts < args.count * 20:
        attempts += 1
        code = pad(r) + r.choice(TEMPLATES)(r)
        if code not in seen:
            seen.add(code)
            codes.append(code)

    print(f"Running {len(codes)} programs (this can take a few minutes)...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = list(pool.map(run_code, codes))

    rows = []
    for code, err in zip(codes, errors):
        if err:
            rows.append({"error_type": err.splitlines()[-1].split(":")[0],
                         "code": code, "error": err})
    r.shuffle(rows)
    for i, row in enumerate(rows, start=1):
        row["id"] = f"ex_{i:04d}"
        row.update({k: row.pop(k) for k in ("error_type", "code", "error")})

    n = len(rows)
    n_test = max(1, n // 20)
    n_val = max(1, n // 20)
    test, val, train = rows[:n_test], rows[n_test:n_test + n_val], rows[n_test + n_val:]

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    write_jsonl(out / "train_prompts.jsonl", train)
    write_jsonl(out / "val_prompts.jsonl", val)
    write_jsonl(out / "test_prompts.jsonl", test)

    print(f"\nKept {n} programs that really crash: "
          f"{len(train)} train, {len(val)} val, {len(test)} test")
    for name, count in Counter(row["error_type"] for row in rows).most_common():
        print(f"  {name:22s} {count}")
    print(f"\nFiles are in the '{out}' folder.")


if __name__ == "__main__":
    main()
