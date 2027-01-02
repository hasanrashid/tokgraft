# tokgraft

**Bengali Tokenizer Surgery & Fertility Suite for Open-Weight LLMs**

`tokgraft` is an open-source CLI and Python toolkit designed to eliminate the Bengali **"reading tax"** on open-weight large language models (Qwen, Llama, and Gemma). It audits how severely Bengali text fragments, cleans invisible script inconsistencies, safely expands model vocabularies without breaking chat templates, and initializes new token embeddings so models adapt quickly without forgetting what they already know.

---

## The Problem: Why Standard LLMs Struggle with Bengali

Every LLM reads and writes by chopping text into small pieces (tokens) from a built-in dictionary. Because most popular open-weight models were built primarily around English, Bengali hits four compounding bottlenecks:

1. **Words and Joined Letters Get Shredded:** Bengali relies heavily on fused consonant clusters (*যুক্তবর্ণ*) and attached vowel marks. Lacking these in their dictionaries, standard models slice single Bengali words into 4–6+ tiny fragments—and when they hit unfamiliar combinations, they fall back to raw UTF-8 computer bytes (`<0xE0>`, `<0xA6>`), wasting model capacity on reassembling spelling instead of reasoning.
2. **The Speed, Cost, and Memory Tax:** Processing 4–5x more tokens per sentence makes inference slower, raises compute costs, and fills up the model's context window (working memory) far too early on long Bengali chats or documents.
3. **Invisible Typing Inconsistencies:** In real-world Bengali text, the exact same visible word can be stored differently behind the scenes due to inconsistent Zero-Width Joiner/Non-Joiner (`ZWJ`/`ZWNJ`) characters around Hasanta (`্`), split two-part vowel signs, or legacy keyboards that encode pre-base vowel marks *before* the consonant. Without cleanup, the AI treats one word as several unrelated sequences.
4. **Naive Dictionary Edits Break the Model:** Simply dumping new Bengali words into a tokenizer backfires:
   * Different model families store dictionaries in incompatible formats (Byte-Level BPE JSON vs. SentencePiece `ModelProto`).
   * Uninitialized tokens start as random noise, scrambling logits and causing catastrophic forgetting.
   * Even simple subword-averaging shrinks vector magnitudes, making new tokens too "quiet" for the model to trust, and can leave tied input/output weights out of sync.

---

## The Solution: A 4-Stage Safe Dictionary Upgrade

Rather than a blunt patch, `tokgraft` upgrades an LLM's Bengali vocabulary through four verifiable, inspectable stages:

```text
[Raw Bengali Corpora] ──► (1. PROFILER) ──► Baseline Audit Report (JSON / CSV / CLI Table)
                               │
                               ▼
                         (2. NORMALIZER & MINER) ──► Canonical Corpus + Mined Subwords (2k–8k)
                               │
                               ▼
                         (3. VOCAB SURGERY) ──► Expanded Tokenizer Artifact (tokenizer.json / .model)
                               │
                               ▼
[Base LLM Weights] ────► (4. INIT_EMBED) ──► Resized Checkpoint Ready for LoRA / CPT Recovery
```

### Stage 1: Cross-Model Fertility & Fragmentation Profiler

Audits any Hugging Face tokenizer across **formal, literary, and colloquial** Bengali slices (using BanglaBERT as a native lower-bound reference) and tracks four core metrics:

* **Subword Fertility:** Average tokens per word.
* **Normalized Bytes-per-Token (BPT):** Raw UTF-8 Bengali bytes divided by token count (essential for fair cross-model comparison since Bengali characters are 3 UTF-8 bytes each).
* **Byte-Fallback %:** Percentage of Bengali Unicode range (`U+0980–U+09FF`) falling back to raw byte tokens.
* **Conjunct Integrity Rate (CIR):** Percentage of multi-consonant conjuncts (`Consonant + ্ + Consonant`) kept intact as a single unit rather than split across the Hasanta.

### Stage 2: Deterministic Normalizer & Subword Miner

* Canonicalizes Bengali text via NFC normalization, deterministic `ZWJ`/`ZWNJ` + Hasanta rules, and logical vowel/matra ordering before mining 2,000–8,000 high-value Bengali subwords.
* **Zero Train/Serve Drift:** Registers the exact same normalization rules inside the saved tokenizer artifact so live user inputs undergo identical cleanup at inference time.

### Stage 3: Architecture-Aware, Collision-Free Vocabulary Surgery

Performs custom-fit dictionary expansion while strictly preserving existing special token IDs and chat templates:

| Model Family | Tokenizer Algorithm | Byte-Fallback Mechanism | Surgery & Merger Constraint |
| :--- | :--- | :--- | :--- |
| **Qwen-2.5 / Qwen-3** | Byte-Level BPE (`tiktoken` / HF Fast) | Shifted Latin-1 chars (`à¦`, `à§`) | New tokens and merge pairs must pass through the ByteLevel byte-to-unicode table before injection into `tokenizer.json`. |
| **Llama-3** | Byte-Level BPE (`tiktoken` / HF Fast) | Shifted byte-to-unicode + regex pre-tokenizer | Merge rules must span `Consonant + Hasanta + Consonant + Matra` so `\p{M}` vowel marks do not split mid-cluster. |
| **Gemma-2 / Gemma-3** | SentencePiece BPE (`ModelProto`) | Explicit hex byte tokens (`<0xE0>`, `<0xA6>`) | Must mutate the underlying `ModelProto` (`tokenizer.model`) via `sentencepiece_model_pb2` and re-export; patching JSON alone breaks compatibility. |
| **BanglaBERT** | WordPiece | None (`[UNK]`) | Used strictly as a lower-bound fertility baseline (\~1.15–1.35 tokens/word). |

### Stage 4: Norm-Preserving Embedding Initialization

Instead of leaving new tokens as blank slates, `tokgraft` initializes each new embedding $\mathbf{e}_{\text{new}}$ from its constituent subword embeddings $\mathbf{e}_1, \dots, \mathbf{e}_k$ and corrects two critical training hazards:

* **L2 Norm Preservation:** Averaging $k$ nearly orthogonal subword vectors ($\mathbf{e}_{\text{new}} = \frac{1}{k}\sum_{i=1}^{k} \mathbf{e}_i$) shrinks the L2 norm by roughly $\frac{1}{\sqrt{k}}$, dampening attention logits. We rescale each new vector to match the mean L2 norm of existing lexical embeddings:

  $$
  \hat{\mathbf{e}}_{\text{new}} = \mathbf{e}_{\text{new}} \cdot \frac{\bar{\|\mathbf{e}_{\text{vocab}}\|}}{\|\mathbf{e}_{\text{new}}\|}
  $$
* **Tied-Weight Synchronization:** For models with `tie_word_embeddings=True` (e.g., Gemma-2/3, smaller Qwen-2.5 checkpoints), the tool explicitly calls `model.tie_weights()` after resizing `embed_tokens` so `lm_head` never retains uninitialized weights before lightweight LoRA or Continued Pre-Training (CPT) recovery.

---

## Tech Stack & Why Python

`tokgraft` uses **Python as the orchestration and tensor-surgery layer**, while delegating all heavy string and BPE computation to **compiled Rust (`tokenizers`) and C++ (`sentencepiece`)** underneath:

* **Native Weight Surgery:** `torch`, `safetensors`, and `transformers` provide direct, universal access to `embed_tokens`, L2 norm scaling, and `tie_weights()` across Qwen, Llama, and Gemma.
* **Direct Tokenizer Internals:** Native bindings to Rust-backed `tokenizers` (for `tokenizer.json` BPE graphs) and C++ `sentencepiece` + `protobuf` (for `ModelProto` surgery).
* **Zero-Friction ML Workflow:** Plugs directly into existing `peft`, `trl`, and `accelerate` training notebooks on Colab, RunPod, or local GPUs.
* **Strict CLI & Validation:** Built with `typer`, `rich`, `pydantic`, and `pytest` so edge cases fail loudly instead of silently corrupting a tokenizer.

---

## Project Structure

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
├── pyproject.toml
└── README.md
```

---

## Real-World Use Cases

* **Bangla Customer Support & Conversational AI:** Cuts per-message token costs and expands multi-turn memory for banking, fintech, and e-commerce assistants.
* **Self-Hosted Open-Weight Deployments (1B–8B+):** Improves throughput, latency, and KV-cache efficiency on private GPUs.
* **Bangla RAG & Document Processing:** Fits significantly more Bengali PDFs, legal texts, and news archives into a single context window.
* **Applied Bangla NLP Research:** Provides a reproducible benchmark and vocabulary-surgery harness for academic and open-source model builders.

---

## Roadmap

* **Phase 1 — Cross-Model Audit:** Build the Pydantic schemas, profiler engine, and CLI benchmarking Qwen-2.5/3, Llama-3, Gemma-2/3, and BanglaBERT across formal, literary, and colloquial Bengali slices.
* **Phase 2 — Normalization, Mining & Surgery:** Implement deterministic Bengali normalization, subword mining, and collision-free Byte-Level BPE / SentencePiece mergers targeting substantial fertility reduction and zero Bengali byte fallbacks (`U+0980–U+09FF`).
* **Phase 3 — Embedding Surgery & Recovery:** Implement L2-norm-scaled embedding initialization, tied-weight synchronization, and reproducible LoRA/CPT perplexity recovery notebooks on accessible GPUs (T4/L4).