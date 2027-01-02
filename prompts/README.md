# Prompt-as-Code Specifications

Version-controlled Markdown prompt specifications used to generate and evolve `tokgraft` modules, CLI commands, schemas, and regression tests.

## Suggested Naming Convention

Store prompt specs in this directory using ordered prefixes aligned with the project phases, for example:

- `01-phase1-profiler.md` — Audit schemas, benchmark slices, and cross-model profiler (`tokgraft profile`).
- `02-phase2-normalizer-miner.md` — Deterministic Bengali normalization and subword mining (`tokgraft mine`).
- `03-phase2-vocab-surgery.md` — Byte-Level BPE and SentencePiece `ModelProto` vocabulary grafting (`tokgraft merge`).
- `04-phase3-init-embed.md` — Norm-preserving subword embedding initialization and tied-weight sync (`tokgraft init-embed`).

## Workflow

1. Add or update a `.md` specification in `prompts/`.
2. Point the coding agent to the prompt file (e.g., *"review and execute `prompts/01-phase1-profiler.md`"*).
3. **Review & Mentor Gate ([`AGENTS.md`](../AGENTS.md)):** The agent first evaluates the prompt as a **code reviewer and mentor**—flagging gaps, Bengali Unicode/tokenizer edge cases, or architectural trade-offs and suggesting refinements so the `.md` prompt stays the authoritative source of truth before code is generated.
4. Verify generated code against `ruff`, `mypy`, and `pytest`, then commit both the prompt spec and generated implementation together so intent and code stay in sync.
