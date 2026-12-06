"""clean_data.py - Step 4: keep only the teacher answers that are good.

Run:
    python clean_data.py

Reads (from the "data" folder):
    teacher_train.jsonl, teacher_val.jsonl, teacher_test.jsonl
    Optional: teacher_redo_train.jsonl (and _val, _test). Their answers replace the
    teacher's answers with the same id before the checks run.

Writes (to the same folder):
    clean_*.jsonl      answers that passed every check
    rejected_*.jsonl   answers that failed, with the reason
    redo_*.jsonl       the rejected examples plus a hint, to give back to the teacher
                       (use the Colab notebook teacher_redo_colab.ipynb)
    sft_train.jsonl    chat-format training data (clean train answers)
    sft_val.jsonl      chat-format validation data (clean val answers)

An answer is kept only if:
    1. It follows the fixed format (3 headings, one python code block, nothing after it).
    2. The fixed code is different from the buggy code.
    3. The fixed code does not use risky functions (see UNSAFE).
    4. The explanation agrees with the real error message (see EXPLAIN_RULES).
    5. The fixed code runs without an error (5 second limit).

SAFETY NOTE: this script RUNS code written by an AI model. Each program runs in its own
temporary folder with a time limit, and risky functions are blocked by a keyword check.
That is a screen, not a true sandbox. Do not use it on code you would not want to run.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANSWER_RE = re.compile(
    r"\A\s*\*\*What went wrong:\*\*\s*(?P<what>.+?)\s*"
    r"\*\*Why it happened:\*\*\s*(?P<why>.+?)\s*"
    r"\*\*Fixed code:\*\*\s*```python\n(?P<code>.+?)```\s*\Z",
    re.S,
)

UNSAFE = ["os.system", "subprocess", "shutil", "rmtree", "os.remove", "os.unlink",
          "os.rmdir", ".unlink(", "socket", "urllib", "requests.", "http.client",
          "__import__", "eval(", "exec(", "ctypes"]

# For ModuleNotFoundError examples, a fix that imports a well-known package is fine
# even if that package is not installed on this computer.
KNOWN_MODULES = {"numpy", "requests", "pandas", "matplotlib", "sklearn", "bs4",
                 "flask", "django"}

SFT_SYSTEM = "You are a patient Python teacher. Explain the error in simple words and show the fixed code."

# ---------------------------------------------------------------------------------------
# Explanation rules. They compare the teacher's explanation with the REAL error message.
# Each rule is: (name, regex for the LAST line of the error, need, forbidden, hint)
#   need       a list of groups. In every group at least one pattern must appear in the
#              explanation (the "what went wrong" and "why it happened" text).
#   forbidden  none of these patterns may appear in the explanation.
#   "@1", "@2" in a pattern or a hint = the text the regex captured (group 1, group 2).
# The first rule whose regex matches the error decides. Errors that match no rule are
# not checked. All patterns are lower case, because the explanation is lower-cased.
# ---------------------------------------------------------------------------------------
EXPLAIN_RULES = [
    ("name_error", r"^NameError: name '([^']+)' is not defined",
     [["@1"]], [],
     "The error message says the name '@1' is not defined. The explanation must mention '@1'."),
    ("unbound_local", r"^UnboundLocalError: cannot access local variable '([^']+)'",
     [["@1"]], [],
     "The error message is about the local variable '@1'. The explanation must mention '@1'."),
    ("key_error", r"^KeyError: '(.*)'$",
     [["@1"]], [],
     "The error message says the key '@1' was not found. The explanation must mention '@1'."),
    ("module_not_found", r"^ModuleNotFoundError: No module named '([^']+)'",
     [["@1"]], [],
     "The error message says there is no module named '@1'. The explanation must mention '@1'."),
    ("attribute_error", r"^AttributeError: '([^']+)' object has no attribute '([^']+)'",
     [["@2"]], [],
     "The error message says a '@1' object has no attribute '@2'. The explanation must mention '@2'."),
    ("file_not_found", r"^FileNotFoundError: .*: '(.+)'$",
     [["@1"]], [],
     "The error message says the file '@1' was not found. The explanation must mention '@1'."),
    ("zero_division", r"^ZeroDivisionError",
     [[r"zero", r"divi"]], [],
     "The error is a division by zero. The explanation must say that the program divides by zero."),
    ("index_error", r"^IndexError",
     [[r"index", r"range", r"bound"]], [],
     "The error message says an index is out of range. The explanation must say that the index is too large for the list."),
    ("value_error_int", r"^ValueError: invalid literal for int\(\) with base 10: '(.*)'$",
     [["@1", r"convert", r"\bint(eger)?\b"]], [],
     "The error message says the text '@1' cannot be turned into an integer. The explanation must say that."),
    ("indentation", r"^IndentationError",
     [[r"indent"]], [],
     "The error is an IndentationError. The explanation must talk about indentation."),
    ("type_concat", r"^TypeError: (can only concatenate|unsupported operand)",
     [[r"\bint\b", r"\bintegers?\b", r"\bnumbers?\b", r"\bnumeric\b"],
      [r"\bstr\b", r"\bstrings?\b", r"\btext\b"]], [],
     "The error message says a string and a number were combined. The explanation must mention both the string and the number."),
    ("type_subscript", r"^TypeError: '([^']+)' object is not subscriptable",
     [[r"\bnone", "@1", r"subscript", r"\bindex"]], [],
     "The error message says a '@1' object is not subscriptable. If it is NoneType, say that the value is None (for example because a function returned nothing) and cannot be indexed."),
    ("type_missing_arg", r"^TypeError: .*missing \d+ required positional argument",
     [[r"argument", r"parameter"]], [],
     "The error message says a required argument is missing. The explanation must say that the function was called with too few arguments."),
    ("type_item_assign", r"^TypeError: '([^']+)' object does not support item assignment",
     [[r"immutable", r"assign", r"cannot be (changed|modified)", r"can't be (changed|modified)", r"\bitem"]], [],
     "The error message says a '@1' object does not support item assignment. The explanation must say that the value cannot be changed in place."),
    ("syntax_never_closed", r"^SyntaxError: '(.)' was never closed",
     [[r"parenthes", r"paren", r"bracket", r"brace"]], [r"quot", r"apostrophe"],
     "The error message says '@1' was never closed. That means a closing parenthesis or bracket is missing. The explanation must talk about the missing closing parenthesis or bracket, NOT about quotation marks."),
    ("syntax_colon", r"^SyntaxError: expected ':'",
     [[r"colon"]], [],
     "The error message says a colon ':' is expected. The explanation must say that a colon is missing."),
    ("syntax_equals", r"^SyntaxError: invalid syntax\. Maybe you meant '=='",
     [[r"==", r"compar", r"equal"]], [],
     "The error message says '==' may have been meant instead of '='. The explanation must say that a comparison needs '==' while '=' is for assignment."),
]


def user_message(row):
    return ("Program:\n```python\n" + row["code"] + "\n```\n\n"
            "Error message:\n```\n" + row["error"] + "\n```")


def explanation_problem(row, parts):
    """Return (rule name, hint) if the explanation does not match the error message, else None."""
    last = row["error"].strip().splitlines()[-1].strip()
    text = (parts["what"] + " " + parts["why"]).lower().replace("`", "")
    for name, pattern, need, forbidden, hint in EXPLAIN_RULES:
        m = re.match(pattern, last)
        if not m:
            continue
        groups = m.groups()

        def fill(s, escape):
            for i, g in enumerate(groups, start=1):
                s = s.replace(f"@{i}", re.escape(g.lower()) if escape else g)
            return s

        fixed_hint = fill(hint, escape=False)
        for options in need:
            if not any(re.search(fill(p, True), text) for p in options):
                return name, fixed_hint
        for p in forbidden:
            if re.search(fill(p, True), text):
                return name, fixed_hint
        return None
    return None


def run_fixed(code, timeout=5):
    """Run the fixed program. Return (return code or None on timeout, last error line)."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "main.py").write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "main.py"], cwd=tmp,
                               stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "timeout"
    err = p.stderr.strip()
    return p.returncode, (err.splitlines()[-1] if err else "")


def missing_module(text):
    m = re.search(r"No module named '([^']+)'", text)
    return m.group(1).split(".")[0] if m else None


def check(row):
    """Return (status, parts). status starts with 'ok' when the answer is kept."""
    m = ANSWER_RE.match(row["answer"])
    if not m:
        return "bad_format", None
    parts = {"what": m.group("what").strip(), "why": m.group("why").strip(),
             "code": m.group("code").strip() + "\n"}
    fixed = parts["code"]
    if fixed.strip() == row["code"].strip():
        return "same_as_original", parts
    low = fixed.lower()
    if any(k in low for k in UNSAFE):
        return "unsafe_code", parts
    problem = explanation_problem(row, parts)
    if problem:
        parts["hint"] = problem[1]
        return "bad_explanation_" + problem[0], parts
    rc, last = run_fixed(fixed)
    if rc is None:
        return "timeout", parts
    if rc == 0:
        return "ok", parts
    if row["error_type"] == "ModuleNotFoundError" and last.startswith("ModuleNotFoundError"):
        old, new = missing_module(row["error"]), missing_module(last)
        if old and new and old != new and new in KNOWN_MODULES:
            return "ok_module_not_installed", parts
    parts["crash"] = last
    return "still_crashes", parts


def redo_hint(row, status, parts):
    """A sentence that tells the teacher what was wrong with its first answer."""
    if status.startswith("bad_explanation"):
        return parts["hint"]
    if status == "bad_format":
        return ("Follow the answer format exactly: the three bold headings, one python code block "
                "with the complete fixed program, and nothing after the code block.")
    if status == "same_as_original":
        return "The fixed code must be different from the buggy program: it must really fix the error."
    if status == "unsafe_code":
        return "Do not use os, subprocess, network or file-deleting functions in the fixed code."
    if status == "timeout":
        return "The fixed program must finish quickly: no infinite loops and no input()."
    if row["error_type"] == "FileNotFoundError":
        return ("Do not just change the filename, because the new file would not exist either. "
                "Either create the file first by writing a line of text into it with open(name, \"w\"), "
                "then read it, or wrap the open call in try/except FileNotFoundError and print a "
                "friendly message. The fixed program must run without any error.")
    crash = (parts or {}).get("crash", "")
    return f"A previous fixed program still crashed with: {crash}. The fixed program must run without any error."


def canonical_answer(parts):
    return (f"**What went wrong:** {parts['what']}\n\n"
            f"**Why it happened:** {parts['why']}\n\n"
            f"**Fixed code:**\n```python\n{parts['code']}```")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with the teacher_*.jsonl files")
    args = ap.parse_args()
    data = Path(args.data)

    for split in ("train", "val", "test"):
        src = data / f"teacher_{split}.jsonl"
        if not src.exists():
            print(f"{split}: {src.name} not found, skipped")
            continue
        rows = read_jsonl(src)
        redo_path = data / f"teacher_redo_{split}.jsonl"
        if redo_path.exists():
            overrides = {r["id"]: r for r in read_jsonl(redo_path)}
            used = sum(1 for r in rows if r["id"] in overrides)
            rows = [overrides.get(r["id"], r) for r in rows]
            print(f"{split}: replaced {used} answers with the new ones from {redo_path.name}")
        print(f"{split}: checking {len(rows)} answers (this can take a few minutes)...")
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(check, rows))

        kept, rejected, redo, sft = [], [], [], []
        for row, (status, parts) in zip(rows, results):
            if status.startswith("ok"):
                kept.append({**row, "fixed_code": parts["code"], "check": status})
                sft.append({"messages": [
                    {"role": "system", "content": SFT_SYSTEM},
                    {"role": "user", "content": user_message(row)},
                    {"role": "assistant", "content": canonical_answer(parts)},
                ]})
            else:
                rejected.append({**row, "reason": status})
                redo.append({"id": row["id"], "error_type": row["error_type"], "code": row["code"],
                             "error": row["error"], "reason": status,
                             "hint": redo_hint(row, status, parts)})

        write_jsonl(data / f"clean_{split}.jsonl", kept)
        write_jsonl(data / f"rejected_{split}.jsonl", rejected)
        write_jsonl(data / f"redo_{split}.jsonl", redo)
        if split in ("train", "val"):
            write_jsonl(data / f"sft_{split}.jsonl", sft)

        print(f"{split}: kept {len(kept)} of {len(rows)} ({100 * len(kept) / max(1, len(rows)):.0f}%)")
        for reason, n in Counter(r["reason"] for r in rejected).most_common():
            print(f"    rejected, {reason}: {n}")
        if split == "train":
            total, good = Counter(r["error_type"] for r in rows), Counter(r["error_type"] for r in kept)
            print("    kept by error type:")
            for et, n in total.most_common():
                print(f"      {et:22s} {good[et]:4d} / {n}")
        if redo:
            print(f"    {len(redo)} answers to redo are listed in {'redo_' + split + '.jsonl'}")
        print()

    print("Done. The training files are sft_train.jsonl and sft_val.jsonl.")
    print("Answers listed in the redo_*.jsonl files can be redone with teacher_redo_colab.ipynb.")


if __name__ == "__main__":
    main()
