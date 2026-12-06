"""ask_student.py - try your trained model on your own errors.

Two ways to use it:

1. Let it run YOUR program, catch the crash, and explain it:
       python ask_student.py --file my_program.py

2. Paste a program and its error message by hand (the script asks for them):
       python ask_student.py

Options:
    --model models/my-student   which model to use (default: version 1)
    --verify                    also check the answer automatically: the format, whether the
                                explanation agrees with the error message, and whether the
                                fixed code runs. This RUNS the fixed code written by the model
                                (temporary folder, 5 second limit, keyword screen: a screen,
                                not a true sandbox).

Notes:
    * --file RUNS your own program once (10 second limit, no keyboard input).
    * The model was trained on short programs. It works best below about 40 lines.
    * Do not run this while a training run is using the GPU: 4GB is not enough for both.
    * On Windows, set USE_HUB_KERNELS=0 first (same as for the other scripts).
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

from clean_data import SFT_SYSTEM, check, user_message
from eval_student import build_generator

STATUS_MEANING = {
    "ok": "OK: right format, the explanation agrees with the error message, and the fixed code runs.",
    "ok_module_not_installed": "OK: the fix imports a well-known package that is not installed here.",
    "bad_format": "the answer did not follow the answer format.",
    "same_as_original": "the 'fixed' code is the same as your program.",
    "unsafe_code": "the fixed code uses a function that is blocked by the safety screen, so it was not run.",
    "timeout": "the fixed code did not finish in 5 seconds.",
    "still_crashes": "the fixed code still crashes.",
}


def clean_traceback(err, path):
    """Make a real traceback look like the ones the model was trained on."""
    err = re.sub(r'File "([^"]*)"', lambda m: 'File "' + re.split(r"[\\/]", m.group(1))[-1] + '"', err)
    return err.replace(f'File "{path.name}"', 'File "main.py"').strip()


def run_user_program(path):
    """Run the user's program. Return the cleaned error text, or None if it did not crash."""
    print(f"Running {path.name} once (10 second limit)...")
    try:
        p = subprocess.run([sys.executable, str(path)], cwd=path.parent, capture_output=True,
                           text=True, timeout=10, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise SystemExit("The program did not finish in 10 seconds, so there is no error to explain.")
    if p.returncode == 0 or not p.stderr.strip():
        print("The program ran without an error. Nothing to explain.")
        return None
    return clean_traceback(p.stderr, path)


def read_block(prompt):
    print(prompt)
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    text = "\n".join(lines).strip("\n")
    return text + "\n" if text else ""


def explain(generate, code, error, verify):
    row = {"code": code, "error": error, "error_type": error.splitlines()[-1].split(":")[0].strip()}
    messages = [{"role": "system", "content": SFT_SYSTEM},
                {"role": "user", "content": user_message(row)}]
    answer = generate([messages])[0]
    print("\n" + "=" * 60)
    print(answer)
    print("=" * 60)
    if verify:
        status, _ = check({**row, "answer": answer})
        label = status if status.startswith("ok") else status.replace("bad_explanation_", "bad_explanation: ")
        meaning = STATUS_MEANING.get(status, "the explanation does not agree with the error message.")
        print(f"Automatic check: {meaning}   [{label}]")
        print("(Explanations are only checked for the error types in clean_data.py; other types get the format and run check.)")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/my-student")
    ap.add_argument("--file", default=None, help="a Python file to run and explain")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=450)
    args = ap.parse_args()

    if args.file:
        path = Path(args.file).resolve()
        if not path.exists():
            raise SystemExit(f"File not found: {path}")
        code = path.read_text(encoding="utf-8")
        error = run_user_program(path)
        if error is None:
            return
        print("\nError found:\n" + error)
        if len(code.splitlines()) > 60:
            print("\nNote: this program is long. The model was trained on short programs, so expect a weaker answer.")
        generate = build_generator(args.model, args.max_new_tokens)
        explain(generate, code if code.endswith("\n") else code + "\n", error, args.verify)
        return

    generate = build_generator(args.model, args.max_new_tokens)
    while True:
        code = read_block("\nPaste your Python program, then type END on a new line and press Enter (just END to quit):")
        if not code:
            break
        error = read_block("\nPaste the error message (the whole traceback), then type END on a new line:")
        if not error:
            print("No error message was given.")
            continue
        explain(generate, code, error.strip(), args.verify)
        try:
            if input("\nPress Enter to try another one, or type q to quit: ").strip().lower() == "q":
                break
        except EOFError:
            break


if __name__ == "__main__":
    main()
