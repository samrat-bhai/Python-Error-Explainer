# Python-Error Explainer
Error Explainer is a small end-to-end prototype for teaching a language model to explain common Python errors and suggest corrected code. Version 1 generates synthetic buggy programs, records their real tracebacks, filters teacher answers, fine-tunes a small student model, evaluates it, and offers a local command-line interface.

**Status:** Version 1 prototype / release candidate. The training and inference loop works, but this is not a production safety tool. See [Limitations](#limitations-and-safety) before running code or using generated fixes.

## What it does

The project currently covers 16 families of common beginner errors, including `NameError`, `TypeError`, `IndexError`, `KeyError`, `ZeroDivisionError`, syntax and indentation errors, missing modules, and missing files.

The workflow is:

1. `make_prompts.py` creates short buggy Python programs and runs each in a temporary directory to record its actual error.
2. A teacher model generates explanations and fixes. Teacher generation was run in Google Colab; the rejected-answer retry notebook is included at [`notebooks/teacher_redo_colab.ipynb`](notebooks/teacher_redo_colab.ipynb).
3. `clean_data.py` checks the answer format and explanation, screens for selected risky code patterns, and executes the proposed fix with a timeout. It creates the supervised fine-tuning datasets.
4. `train_student.py` fine-tunes the default `Qwen/Qwen2.5-0.5B-Instruct` model with LoRA.
5. `eval_student.py` reports strict and lenient scores on the held-out test data.
6. `ask_student.py` explains a pasted program/error or runs a Python file and asks the student model to explain its crash.

## Project files

| File | Purpose |
|---|---|
| `make_prompts.py` | Generate synthetic buggy programs and real tracebacks. |
| `clean_data.py` | Validate teacher answers; create clean, rejected, redo, and SFT JSONL files. |
| `train_student.py` | Fine-tune the student model with LoRA. |
| `eval_student.py` | Evaluate a model against the clean test set. |
| `ask_student.py` | Interactive/local inference, with optional automatic verification. |
| `notebooks/teacher_redo_colab.ipynb` | Retry rejected teacher answers in Colab with a T4 GPU and Google Drive. |
| `data/` | Local generated datasets and evaluation outputs; not committed by default. |
| `models/` | Local model weights and checkpoints; not committed. |

The original teacher-generation notebook used for the first answer pass is not currently included. The redo notebook is only for re-answering examples already present in `redo_*.jsonl`.

## Setup

Use Python 3.10 or newer. Install a PyTorch build suitable for your operating system and GPU using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The teacher retry notebook installs `bitsandbytes` and `accelerate` in Colab. Local generation and training use PyTorch, Transformers, PEFT, and Accelerate. The first model run downloads the selected base model; training and inference are substantially faster with a supported NVIDIA GPU.

On Windows, the environment used for this project required disabling optional Transformers hub kernels in each Command Prompt session:

```cmd
set USE_HUB_KERNELS=0
```

## Reproduce the local pipeline

Run commands from the project root.

### 1. Generate prompt files

```cmd
python make_prompts.py --count 3000
```

This writes `data\train_prompts.jsonl`, `data\val_prompts.jsonl`, and `data\test_prompts.jsonl`. The recorded dataset had 2,700 training, 150 validation, and 150 test prompts.

### 2. Obtain teacher answers

The first teacher-generation notebook is not included in this repository yet. The initial teacher answers are expected at `data\teacher_train.jsonl`, `data\teacher_val.jsonl`, and `data\teacher_test.jsonl`.

For rejected examples, upload `data\redo_train.jsonl`, `data\redo_val.jsonl`, and `data\redo_test.jsonl` to a Google Drive folder named `error-explainer`, open `notebooks\teacher_redo_colab.ipynb` in Colab with a T4 GPU, and run it. Put the resulting `teacher_redo_*.jsonl` files in `data\`.

### 3. Clean and prepare training data

```cmd
python clean_data.py
```

Matching teacher-redo answers replace the earlier answers before validation. The script writes `clean_*.jsonl`, `rejected_*.jsonl`, `redo_*.jsonl`, `sft_train.jsonl`, and `sft_val.jsonl` under `data\`.

### 4. Train the student

First, check that the model fits:

```cmd
python train_student.py --limit 32 --epochs 1 --out models/smoke
```

Then train on the complete cleaned dataset:

```cmd
python train_student.py
```

The default run uses two epochs and saves the merged model to `models\my-student`. Intermediate LoRA adapters are saved after each epoch.

### 5. Evaluate

```cmd
python eval_student.py --tag baseline
python eval_student.py --model models/my-student --tag trained
```

Evaluation reports:

- **Strict:** correct answer structure, explanation consistent with the implemented error rules, and fixed code passes the execution check.
- **Lenient:** the final Python code block passes the execution check, regardless of explanation format.

The fixed code is executed locally during both checks. Read [Limitations](#limitations-and-safety) first.

### 6. Ask the trained model

To explain a Python file:

```cmd
python ask_student.py --file my_program.py --verify
```

To enter a program and traceback interactively:

```cmd
python ask_student.py --verify
```

For interactive use, paste the program and then type `END` on its own line; do the same for the full error traceback. The `--file` option runs the selected program once before asking the model to explain its traceback.

## Version 1 results

The latest cleaned dataset contains:

| Split | Accepted answers | Total |
|---|---:|---:|
| Train | 2,632 | 2,700 |
| Validation | 145 | 150 |
| Test | 148 | 150 |

On the earlier, identical 144-example test set, the untouched baseline scored **0/144 strict** and **74/144 lenient**. The trained model scored **142/144 strict** (including five known missing-package exceptions) and **137/144 lenient**.

After teacher retries, the refreshed test set contains 148 examples. The saved Version 1 evaluation scored **139/148 strict** and **137/148 lenient**. The baseline was not rerun on this refreshed set, so those refreshed-set numbers are not a direct before/after comparison.

The latest `ask_student.py --file my_test.py --verify` smoke test loaded the trained model and produced runnable corrected code, but its explanation failed the `NameError` check because it referred to `total` rather than the actual undefined name `totla`. This illustrates that a high aggregate score does not guarantee every answer is correct.

## Limitations and safety

- **Not a secure sandbox:** `clean_data.py` and `eval_student.py` execute model-generated code in temporary directories with timeouts and keyword checks. Those checks can be bypassed and do not isolate the process from the host. Do not use the scripts on untrusted model output on a machine containing sensitive data.
- **`ask_student.py --file` executes your program:** it runs the selected file once, with a 10-second timeout and no standard input. Only use it with code you trust.
- **Limited coverage:** explanations are only checked against the error rules implemented in `clean_data.py`; other error types may receive only format and execution checks.
- **Short examples:** the student model was trained on short synthetic programs and may perform poorly on long, real-world projects, dependencies, or complex tracebacks.
- **No production guarantees:** this is a learning prototype, not an automated code repair service. Review every proposed fix before using it.
- **Reproducibility gap:** the original teacher-answer generation notebook and teacher-generated datasets are not included. The reference artifact may contain further project context; it requires Claude sign-in to view.
- **License:** no license has been selected yet. Do not assume the code or generated data is licensed for reuse until one is added.

## Project reference

The user-provided project brief is linked here: [Claude artifact](https://claude.ai/artifact/EPuTnyKVMaaYNzQRp3jSqH). It requires Claude sign-in, so this repository documents the locally available project and recorded results.

## Next steps for a public V1 release

1. Add the original teacher-generation notebook and a clean, reproducible data-generation recipe.
2. Add focused automated tests for prompt generation, answer parsing, safety checks, and CLI behavior.
3. Re-run the baseline against the refreshed 148-example test set for a fair comparison.
4. Improve error-message grounding and test more real user programs before describing the tool as reliable.
5. Choose a repository visibility and license before publishing.
