# tokgraft

**Bengali Tokenizer Surgery & Fertility Suite for Open-Weight LLMs**

`tokgraft` is a CLI and Python toolkit designed to eliminate the Bengali tokenization "reading tax" on open-weight LLMs (**Qwen-2.5/3**, **Llama-3**, and **Gemma-2/3**). It profiles Bengali script fragmentation, canonicalizes invisible Unicode inconsistencies, safely grafts new subwords into model vocabularies without breaking chat templates, and initializes resized token embeddings with L2-norm preservation and tied-weight synchronization.

See [project-overview.md](./project-overview.md) for full architectural background and design rationale.

---

## Pipeline Overview

1. **Profiler (`tokgraft profile`)** — Cross-model fertility, Normalized Bytes-per-Token (BPT), UTF-8 byte-fallback %, and Conjunct Integrity Rate (CIR) audits across formal, literary, and colloquial Bengali slices.
2. **Normalizer & Miner (`tokgraft mine`)** — Deterministic NFC, `ZWJ`/`ZWNJ` + Hasanta (`্`), and vowel/matra canonicalization paired with 2k–8k Bengali subword extraction.
3. **Vocab Surgery (`tokgraft merge`)** — Architecture-aware, collision-free vocabulary expansion for Byte-Level BPE (`tokenizer.json`) and SentencePiece (`ModelProto` / `tokenizer.model`).
4. **Embedding Initialization (`tokgraft init-embed`)** — L2-norm-preserving subword embedding averaging and `tie_weights()` synchronization for LoRA / Continued Pre-Training (CPT) recovery.

---

## Installation

Create a virtual environment and install in editable mode:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

For Stage 4 weight & embedding surgery (`torch` + `safetensors`):

```powershell
python -m pip install -e ".[embed]"
```

For LoRA / CPT recovery notebooks:

```powershell
python -m pip install -e ".[embed,train]"
```

---

## CLI Usage

```bash
tokgraft --help
tokgraft --version

# Stage 1: Profile tokenizer fertility & conjunct integrity
tokgraft profile --help

# Stage 2: Normalize corpora & mine candidate Bengali subwords
tokgraft mine --help

# Stage 3: Graft new subwords into Byte-Level BPE or SentencePiece artifacts
tokgraft merge --help

# Stage 4: Resize and initialize model embeddings with L2 norm preservation
tokgraft init-embed --help
```

---

## Repository Layout

```text
tokgraft/
├── src/tokgraft/
│   ├── cli.py           # Typer CLI entrypoints (profile, mine, merge, init-embed)
│   ├── schemas.py       # Pydantic models for audit metrics & surgery configs
│   ├── profiler/        # Fertility, CIR, Bytes-per-Token, & byte-fallback audit
│   ├── normalizer/      # NFC + ZWNJ/ZWJ + Hasanta + matra canonicalization
│   ├── miner/           # Continued-BPE & SentencePiece candidate extraction
│   ├── surgery/         # ByteLevel JSON & SentencePiece ModelProto mergers
│   └── init_embed/      # L2-norm-scaled subword init & tied-weight sync
├── prompts/             # Prompt-as-code Markdown specifications driving code generation
├── benchmarks/          # Standardized Bengali eval suites (formal, literary, colloquial)
├── notebooks/           # Phase 1–3 reproducible T4/L4 experiments
├── tests/               # Automated regression suite (special tokens, CIR, L2 norms)
├── AGENTS.md            # Persistent agent rules (Prompt-as-Code reviewer & mentor)
├── project-overview.md  # Full technical specification & design overview
├── pyproject.toml
└── README.md
```

---

## Development & Testing

```powershell
pytest
```
