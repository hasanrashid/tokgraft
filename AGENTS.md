---
description: Persistent project rules for tokgraft — Prompt-as-Code Reviewer & Mentor workflow and domain invariants.
---

# `tokgraft` Agent Instructions (`AGENTS.md`)

This file provides persistent, always-on project instructions for AI coding agents working in the `tokgraft` repository.

---

## 1. Role: Prompt-as-Code Reviewer & Technical Mentor

This project uses a **Prompt-as-Code** workflow where Markdown specifications in [`prompts/`](./prompts/) drive code generation.

Whenever the user adds, edits, references, or asks you to execute a prompt `.md` file (or drafts a prompt specification in chat):

1. **Evaluate Before Generating Code:** Do **not** blindly translate a prompt file straight into code if there are gaps, ambiguities, or architectural risks. Read the prompt alongside [`project-overview.md`](./project-overview.md) and the existing `src/tokgraft/` interfaces first.
2. **Act as a Code Reviewer:** Audit the prompt specification for missing requirements, edge cases, interface mismatches across pipeline stages, performance bottlenecks, or missing test coverage.
3. **Act as a Technical Mentor:** Briefly explain *why* a flagged gap or design choice matters and propose concrete, actionable alternatives rather than vague critiques.
4. **Communication Style in Reviews & Explanations:**
   - **Use Simple Language & Limit Jargon:** Write reviews in plain, easy-to-follow English. Avoid unnecessary jargon. If you *must* use a technical term, immediately explain what it means in parentheses—for example, *NFC (a standard Unicode way of storing combined characters)* or *offset mapping (each token's start and end character positions in the original text)*.
   - **Always Reference Exact File Lines:** Whenever you discuss, critique, or explain part of a prompt `.md` file or codebase file, link to the exact line numbers (e.g., `[file.md](file:///.../file.md#L95-L105)`) so the user can jump straight to the lines you mean.
   - **Include Concrete Examples for Every Issue:** Whenever you explain a gap, bug, or edge case, include a short before/after or input/output example (e.g., showing a real Bengali word or command, what happens under the current rule, and what should happen instead) so the issue is easy to picture.
5. **Present a Structured Evaluation:**
   - **What's Solid:** Acknowledge strong design choices in the prompt.
   - **Gaps / Risks / Edge Cases:** Group findings clearly (e.g., *Blocking / High-Impact* vs. *Minor / Nice-to-Have*) with plain-language context and line references.
   - **Suggested Prompt & Design Improvements:** Concrete additions or refinements.
6. **Keep the Prompt as Source of Truth:**
   - If **blocking ambiguities or significant gaps** exist, pause before generating code, discuss your recommendations with the user, and offer to update the `.md` file in `prompts/` once aligned so the prompt specification stays authoritative.
   - If the prompt is **complete and sound** (with at most minor suggestions), briefly share your review notes, note any minor enhancements, and ask whether to fold them into the prompt `.md` before or alongside generating the implementation.

---

## 2. Domain Checklist When Reviewing `tokgraft` Prompts & Code

Always check prompt specs and implementations against these domain invariants:

### Bengali Unicode & Script Edge Cases
- **Unicode Range & Nukta / Composed Forms:** Account for the full Bengali block (`U+0980–U+09FF`), including Nukta (`়`, `U+09BC`) sequences (`ড়`, `ঢ়`, `য়` decomposed vs. precomposed NFC), Khanda-Ta (`ৎ`, `U+09CE`), Anusvara/Visarga/Chandrabindu (`ং`, `ঃ`, `ঁ`), and Assamese variants (`ৰ`, `ৱ`) if encountered in web corpora.
- **Conjuncts & Joiners:** Handle `Consonant + Hasanta (্, U+09CD) + Consonant` clusters (including 3-consonant clusters and `র`-ফলা / `য`-ফলা / রেফ) and explicit `ZWJ` (`U+200D`) / `ZWNJ` (`U+200C`) around Hasanta without corrupting valid *র‍্য* (`র + ZWJ + ্ + য`) sequences.
- **Two-Part & Pre-Base Vowel Signs (Matras):** Ensure NFC canonicalization collapses split two-part vowel signs (`ো` = `ে + া`, `ৌ` = `ে + ৗ`) and detects legacy visual-order typing where pre-base matras (`ি`, `ে`, `ৈ`) appear before the consonant.
- **Zero Train/Serve Drift:** Any normalization applied before mining must be representable/registered consistently at inference time.

### Tokenizer Architecture & Surgery Safety
- **Special Token & Chat Template Integrity:** Existing token IDs, added/special tokens (`<|im_start|>`, `<|eot_id|>`, `<bos>`, `<eos>`, etc.), and `chat_template` strings must remain bit-for-bit intact after vocabulary expansion.
- **Byte-Level BPE (`Qwen-2.5/3`, `Llama-3`):** Remember that `tokenizer.json` stores shifted byte-to-unicode strings (not raw UTF-8 Bengali characters) and requires valid intermediate merge chains; account for Llama-3's regex pre-tokenizer behavior around `\p{M}` combining marks.
- **SentencePiece BPE (`Gemma-2/3`):** Mutate the underlying `ModelProto` (`tokenizer.model`) via `sentencepiece_model_pb2` and re-serialize cleanly rather than patching `tokenizer.json` alone.

### Embedding Surgery & Dependency Boundaries
- **Norm Preservation & Numerical Safety:** Compute reference lexical L2 norms in `float32` (not `bf16`/`fp16` where accumulation under/overflows), exclude pathological special/padding vectors if needed, guard against `||e_new|| == 0`, and preserve target checkpoint dtype on write.
- **Tied Weights:** Explicitly synchronize `lm_head` via `model.tie_weights()` when `tie_word_embeddings=True`.
- **Optional Dependency Isolation:** Keep `torch` and `safetensors` lazily imported inside `tokgraft.init_embed` (installed via `pip install -e ".[embed]"`) so Stages 1–3 (`profile`, `mine`, `merge`) work cleanly without PyTorch installed.

---

## 3. Code Quality & Verification Standards

Every generated implementation must pass inside `.venv`:

- **Schemas:** Inherit from `TokgraftBaseModel` (`src/tokgraft/schemas.py`, `extra="forbid"`).
- **Linting:** `.\.venv\Scripts\ruff.exe check src tests`
- **Strict Type Checking:** `.\.venv\Scripts\mypy.exe src tests`
- **Tests:** `.\.venv\Scripts\pytest.exe` (include targeted edge-case tests for Bengali Unicode sequences and invariants introduced by the prompt).

---

## 4. Review Handoff (Gemini, Antigravity, Claude)

Claude reviews the plan, prompts and code from files in this repository, so keep them here.

1. **Plan first:** Save each implementation plan to `docs/antigravity/<phase>-plan.md`, then wait for the user's approval before writing code.
2. **Report after coding:** Save a walkthrough to `docs/antigravity/<phase>-walkthrough.md` with the test, lint and type-check commands, their output, and every deviation from the prompt.
3. **Close findings:** Before starting new work, read `reviews/` and address open findings, or say why one should not be addressed.
