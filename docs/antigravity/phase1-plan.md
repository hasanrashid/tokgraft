# Phase 1 plan: ship the profiler and fix findings 6, 7 and 8

**Status:** approved by Hasan on 2027-01-02 and built. See the [walkthrough](phase1-walkthrough.md).

## Goal

Put the uncommitted Phase 1 profiler on a branch, fix three findings from [`reviews/phase1.md`](../../reviews/phase1.md), and open a pull request (PR) into `main`.

## Step 1: branch and commit the existing work

- Create `phase-1-profiler` from `main`. Nothing is committed to `main`.
- First commit: the work exactly as it is now, so the fixes are easy to see on their own.
- This includes `AGENTS.md`, `docs/`, `prompts/` and `reviews/`. **The GitHub repo is public, so these become public too.**
- `phase1_audit.json` stays out, because `.gitignore` excludes it (finding 5, not in this plan).

## Step 2: fixes, one commit each

### Finding 6: wrong "login required" message

Where: `_is_gated_or_auth_error` and `run_audit` in [`engine.py`](../../src/tokgraft/profiler/engine.py), and `profile_cmd` in [`cli.py`](../../src/tokgraft/cli.py).

Today any 401, or the text "403" anywhere in a message, means "login required". The fix checks error types, including errors wrapped inside other errors. It never searches message text.

| Error | Example | Result |
|---|---|---|
| `GatedRepoError`, `LocalTokenNotFoundError` | Llama-3 without a token | Skip: "Requires Hugging Face login / HF_TOKEN" |
| `RepositoryNotFoundError` | `Qwen/Qwen2.5-1.5Bx` (typo) | Skip: "Model not found, or private. Check the ID" |
| Any other 401 or 403 from Hugging Face | Expired token | Skip: "Requires Hugging Face login / HF_TOKEN" |
| Anything else | `Permission denied: '.../4031f'` | Stop, exit code 1, one line with the model and original error |

- Order matters: `GatedRepoError` is a subtype of `RepositoryNotFoundError`, so it is checked first.
- Skip messages also include the original error's first line.
- This is suggestion S2 in the Phase 1 prompt, with one addition: S2 did not cover an expired token, which returns a plain 401.

Tests: one per table row, each wrapped in `OSError` the way `transformers` does it. Two existing tests fake these errors with plain `OSError` text, so they must change to the real types.

### Finding 7: conjuncts ending in ৎ

Where: `BENGALI_CONJUNCT_RE` in `engine.py`. Allow `ৎ` only as the last letter of a conjunct (suggestion S4).

- Before: `ভর্ৎসনা` finds nothing. After: it finds `র্ৎ`.
- Tests: `ভর্ৎসনা` gives `র্ৎ`; `সৎ` and `উৎস` still give nothing, because they have no hasanta (`্`).
- Already tried on the three benchmarks: the old and new patterns find the same 265 conjuncts, so current scores do not change.

### Finding 8: label BanglaBERT as un-normalized

- Add `notes: list[str]` (empty by default) to `ModelAuditReport` in [`schemas.py`](../../src/tokgraft/schemas.py).
- For `csebuetnlp/banglabert`, add: "BanglaBERT measured without its own text cleanup step".
- Print notes under the CLI table. They are also saved in the JSON report, which goes beyond suggestion S7, so the label stays with the numbers.
- Tests: the note appears in the report, the JSON and the CLI output for BanglaBERT, and does not appear for Qwen.

## Step 3: records

- Mark findings 6, 7 and 8 as fixed in `reviews/phase1.md`, and S2, S4 and S7 as accepted in the Phase 1 prompt.
- Save `docs/antigravity/phase1-walkthrough.md` with the commands, their output and any change from this plan.

## Step 4: check and open the PR

Run `ruff`, `mypy`, `pytest` and the real `tokgraft profile` command in the Windows `.venv`, then push and open the PR.

The repo has no automated checks on GitHub, so "passing checks" means these four local runs. Their output goes in the PR.

## Not in this plan

- Findings 1 and 2: Phase 2 design.
- Finding 3: needs Hasan's decision on Bengali-only metrics.
- Findings 4 and 5: need `HF_TOKEN` and a decision on committing the baseline.
- The three smaller points: left open in the review.
