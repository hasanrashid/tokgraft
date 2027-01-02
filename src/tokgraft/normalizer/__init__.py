"""Stage 2a: Deterministic Bengali NFC, ZWJ/ZWNJ + Hasanta, and matra normalizer (Phase 2)."""

from __future__ import annotations

from tokgraft.normalizer.bengali import build_hf_normalizer, normalize_bengali

__all__ = ["build_hf_normalizer", "normalize_bengali"]
