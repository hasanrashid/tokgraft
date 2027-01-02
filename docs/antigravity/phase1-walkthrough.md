# Phase 1 walkthrough: profiler and fixes for findings 6, 7 and 8

Date: 2027-01-02. Plan: [`phase1-plan.md`](phase1-plan.md). Branch: `phase-1-profiler`.

## What changed

| Finding | Change |
|---|---|
| 6 | Model load errors are classified by error type only, including errors wrapped inside other errors. Login problems and unknown IDs are skipped with different reasons. Anything else stops the run with one line and exit code 1. |
| 7 | `ৎ` is allowed as the last letter of a conjunct. `ভর্ৎসনা` now gives `র্ৎ`. |
| 8 | Reports have a `notes` list. BanglaBERT's note is printed under the table and saved in the JSON report. |

## Checks

Run in the Windows `.venv`: Python 3.12.10, `transformers` 5.27.1, `huggingface_hub` 2.9.0. Hugging Face was reachable. `HF_TOKEN` was not set.

```text
$ ruff.exe check src tests
All checks passed!
exit=0
$ mypy.exe src tests
Success: no issues found in 13 source files
exit=0
$ pytest.exe -v
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Users\hasan\Documents\tokenizer
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.17.0, huggingface_hub-2.9.0, cov-7.1.0
collected 46 items

tests\test_profiler.py ..............................                    [ 65%]
tests\test_scaffold.py ................                                  [100%]

============================= 46 passed in 1.89s ==============================
exit=0
$ tokgraft.exe profile --benchmarks-dir benchmarks --output phase1_audit.json
[transformers] PyTorch was not found. Models won't be available and only tokenizers, configuration and file/data utilities can be used.
            tokgraft Phase 1 — Cross-Model Bengali Tokenizer Audit
┌────────────┬─────────────┬─────────┬───────────┬───────┬───────────┬────────┐
│ Model      │ Family      │   Vocab │ Fertility │   BPT │ Byte-FB % │  CIR % │
├────────────┼─────────────┼─────────┼───────────┼───────┼───────────┼────────┤
│ Qwen/Qwen2 │ byte_level_ │ 151,665 │      7.81 │  2.55 │    67.19% │  0.00% │
│ .5-1.5B    │ bpe         │         │           │       │           │        │
│ csebuetnlp │ wordpiece   │  32,000 │      1.35 │ 14.75 │     0.00% │ 97.74% │
│ /banglaber │             │         │           │       │           │        │
│ t          │             │         │           │       │           │        │
└────────────┴─────────────┴─────────┴───────────┴───────┴───────────┴────────┘
Note: BanglaBERT measured without its own text cleanup step

Saved audit report to phase1_audit.json
exit=0
```

`pytest -v` lists files instead of single tests because `pyproject.toml` already passes `-q`, which cancels `-v`.

## Scores before and after

Every score and count, overall and per slice, is identical to the previous `phase1_audit.json`. The only difference in the file is the new `notes` field.

| Model | Fertility | BPT | Byte fallback | CIR | Conjuncts |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-1.5B` | 7.81 → 7.81 | 2.55 → 2.55 | 67.19% → 67.19% | 0.00% → 0.00% | 265 → 265 |
| `csebuetnlp/banglabert` | 1.35 → 1.35 | 14.75 → 14.75 | 0.00% → 0.00% | 97.74% → 97.74% | 265 → 265 |

## Mistyped model ID, tried for real

`tokgraft profile -m Qwen/Qwen2.5-1.5Bx --output <temp folder>/a.json` exits with code 0 and prints:

```text
No models were profiled (all requested models were skipped).

Skipped Models:
  • Qwen/Qwen2.5-1.5Bx: Model not found, or private. Check the ID
(Qwen/Qwen2.5-1.5Bx is not a local folder and is not a valid model identifier
listed on 'https://huggingface.co/models')
```

The gated, expired-token and "anything else" cases were tested only with simulated errors, not against Hugging Face.

## Differences from the plan

- `DisabledRepoError` and `EgressLimitError` stop the run even with a 403 status, because logging in does not fix them.
- If the original error's first line ends with `:`, the next line is shown too. `transformers` puts the real cause there for errors such as an expired token.
- Line links in the review and the prompt were updated, because the code moved.

## Still open

Findings 1 to 5 and the three smaller points in [`reviews/phase1.md`](../../reviews/phase1.md).
