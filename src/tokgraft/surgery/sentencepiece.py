"""SentencePiece BPE (Gemma) vocabulary merger.

Gemma ships two files that must agree:
- `tokenizer.model`, a SentencePiece `ModelProto` (used by the slow loader and llama.cpp);
- `tokenizer.json`, the Hugging Face fast version (used by `AutoTokenizer`).

Both are edited the same way (prompt section 4D.2 and 7D):
1. Each new piece is appended to the `ModelProto` as a NORMAL piece with a score below
   every existing piece, so existing merges always win.
2. SentencePiece BPE only produces a piece by merging two pieces that are themselves
   produced. So for each mined text the merger adds the missing intermediate pieces along
   the base segmentation. Example: if the base splits `ক্ষমা` into `ক` `্` `ষ` `মা`, it adds
   `ক্`, `ক্ষ` and `ক্ষমা`, each the merge of the previous one and the next base piece.
3. The same pieces get the same IDs in `tokenizer.json`, with one merge each.
4. Bengali characters missing from the vocabulary (so they fall back to bytes) are added
   as single-character pieces first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import sentencepiece as spm
from huggingface_hub import hf_hub_download
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from tokgraft.miner.engine import backend_of
from tokgraft.schemas import MinedVocabulary
from tokgraft.surgery.byte_level import (
    SurgeryResult,
    assigned_bengali_chars,
    set_fast_tokenizer_class,
    wrap_normalizer,
)

SP_MODEL_FILE = "tokenizer.model"
BPE_MODEL_TYPE = 2  # sentencepiece TrainerSpec.ModelType.BPE
NORMAL_PIECE_TYPE = 1  # sentencepiece ModelProto.SentencePiece.Type.NORMAL
USER_DEFINED_PIECE_TYPE = 4  # sentencepiece ModelProto.SentencePiece.Type.USER_DEFINED
SCORE_STEP = 1e-3
SP_SPACE = "\u2581"  # SentencePiece word-start marker: " করে" is stored as "▁করে"
SEGMENT_ANCHOR = "."


def locate_sentencepiece_model(tokenizer: Any, base_model_id: str) -> Path:
    """Find `tokenizer.model` for a base tokenizer (local folder, loader attribute, or cache)."""
    vocab_file = getattr(tokenizer, "vocab_file", None)
    if isinstance(vocab_file, str) and Path(vocab_file).is_file():
        return Path(vocab_file)
    local = Path(base_model_id) / SP_MODEL_FILE
    if local.is_file():
        return local
    try:
        return Path(hf_hub_download(base_model_id, SP_MODEL_FILE))
    except Exception as exc:  # noqa: BLE001 - any failure means the file is not available
        msg = (
            f"Could not find {SP_MODEL_FILE} for '{base_model_id}'. SentencePiece surgery "
            "needs the original ModelProto file."
        )
        raise ValueError(msg) from exc


def load_model_proto(path: Path) -> Any:
    """Parse a SentencePiece `ModelProto` and check that it is a BPE model."""
    proto: Any = sp_pb2.ModelProto()  # type: ignore[attr-defined]
    proto.ParseFromString(path.read_bytes())
    if proto.trainer_spec.model_type != BPE_MODEL_TYPE:
        msg = (
            "Only SentencePiece BPE models (Gemma) are supported; this model's type is "
            f"{proto.trainer_spec.model_type}."
        )
        raise ValueError(msg)
    return proto


class _PieceAdder:
    """Appends pieces to a ModelProto and the matching tokenizer.json model in step."""

    def __init__(self, proto: Any, tokenizer_json: dict[str, Any]) -> None:
        self.proto = proto
        self.model = tokenizer_json["model"]
        self.vocab: dict[str, int] = self.model["vocab"]
        self.merges: list[Any] = self.model["merges"]
        self.merges_as_lists = bool(self.merges) and isinstance(self.merges[0], list)
        self.pieces = {p.piece: i for i, p in enumerate(proto.pieces)}
        normal_scores = [p.score for p in proto.pieces if p.type == NORMAL_PIECE_TYPE]
        self.next_score = (min(normal_scores) if normal_scores else 0.0) - 1.0
        json_max = max(self.vocab.values())
        if json_max != len(proto.pieces) - 1:
            msg = (
                f"tokenizer.json (max ID {json_max}) and tokenizer.model "
                f"({len(proto.pieces)} pieces) disagree; refusing to edit."
            )
            raise ValueError(msg)
        # Added tokens that sit after the last proto piece (for example a `<mask>` token
        # that transformers added at ID 600 of a 600-piece model) would collide with the
        # first new piece. Give each one a USER_DEFINED proto piece and a model vocab entry
        # under its current ID, so new pieces start after them.
        for entry in sorted(tokenizer_json.get("added_tokens", []), key=lambda e: e["id"]):
            if entry["id"] < len(proto.pieces) or entry["content"] in self.pieces:
                continue
            if entry["id"] != len(proto.pieces):
                msg = f"added token IDs after the model are not contiguous at {entry['id']}"
                raise ValueError(msg)
            placeholder = proto.pieces.add()
            placeholder.piece = entry["content"]
            placeholder.score = 0.0
            placeholder.type = USER_DEFINED_PIECE_TYPE
            self.pieces[entry["content"]] = entry["id"]
            self.vocab.setdefault(entry["content"], entry["id"])
        self.added: dict[str, int] = {}

    def has(self, piece: str) -> bool:
        return piece in self.pieces

    def add(self, piece: str) -> int:
        new_piece = self.proto.pieces.add()
        new_piece.piece = piece
        new_piece.score = self.next_score
        new_piece.type = NORMAL_PIECE_TYPE
        self.next_score -= SCORE_STEP
        new_id = len(self.proto.pieces) - 1
        self.pieces[piece] = new_id
        self.vocab[piece] = new_id
        self.added[piece] = new_id
        return new_id

    def write_merges(self) -> None:
        """Give tokenizer.json a merge for every way to build each new piece.

        SentencePiece BPE joins any two neighbouring pieces whose concatenation is a piece,
        highest score first. The fast tokenizer only uses listed merges. Listing every
        split (`ক্ষমা` = `ক্ষ`+`মা` = `ক্ষম`+`া` …), in the same order as the scores, makes
        both files choose the same pieces.
        """
        for piece in self.added:
            for cut in range(1, len(piece)):
                left, right = piece[:cut], piece[cut:]
                if left in self.vocab and right in self.vocab:
                    self.merges.append(
                        [left, right] if self.merges_as_lists else f"{left} {right}"
                    )


def _segment(processor: Any, text: str) -> list[str]:
    pieces: list[str] = processor.encode(text, out_type=str)
    return pieces


def _segment_after_anchor(processor: Any, text: str, piece: str) -> list[str]:
    """Base segmentation of a space-prefixed piece (` করে` -> `▁ক` `রে`).

    Some SentencePiece models drop a leading space, so the text is segmented after an
    anchor (`.` + ` করে`) and the pieces that spell `▁করে` are taken from the end.
    """
    segments = _segment(processor, SEGMENT_ANCHOR + text)
    for start in range(len(segments)):
        if "".join(segments[start:]) == piece:
            return segments[start:]
    return []


def merge_sentencepiece(
    *,
    tokenizer: Any,
    base_model_id: str,
    vocab: MinedVocabulary,
    output_dir: Path,
    add_fallback_chars: bool = True,
) -> SurgeryResult:
    """Write an upgraded copy of a SentencePiece BPE tokenizer into `output_dir`."""
    result = SurgeryResult(output_dir=output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = locate_sentencepiece_model(tokenizer, base_model_id)
    proto = load_model_proto(model_path)
    backend = backend_of(tokenizer)
    data: dict[str, Any] = json.loads(backend.to_str())
    adder = _PieceAdder(proto, data)

    # 1. Single Bengali characters that are not pieces (they fall back to bytes today).
    if add_fallback_chars:
        for char in assigned_bengali_chars():
            if not adder.has(char):
                adder.add(char)
                result.fallback_chars_added.append(char)

    # 2. Mined pieces with their intermediate chain, along the base segmentation.
    base_processor = spm.SentencePieceProcessor(model_proto=proto.SerializeToString())
    for token in vocab.tokens:
        text = token.text
        # A space-prefixed piece (` করে`) is stored the SentencePiece way (`▁করে`).
        piece = SP_SPACE + text[1:] if text.startswith(" ") else text
        if adder.has(piece):
            result.notes.append(f"already a piece, not added: {piece!r}")
            continue
        if piece == text:
            segments = [s for s in _segment(base_processor, text) if s != SP_SPACE]
        else:
            segments = _segment_after_anchor(base_processor, text, piece)
        if "".join(segments) != piece:
            result.notes.append(f"base segmentation does not spell {text!r}; skipped")
            continue
        acc = segments[0]
        for part in segments[1:]:
            merged = acc + part
            if not adder.has(merged):
                adder.add(merged)
            acc = merged

    adder.write_merges()
    result.new_tokens = dict(adder.added)

    # 3. Save: config files from the base, then the edited tokenizer.json and .model.
    tokenizer.save_pretrained(str(output_dir))
    new_backend = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    new_backend.normalizer = wrap_normalizer(new_backend.normalizer)
    new_backend.save(str(output_dir / "tokenizer.json"))
    (output_dir / SP_MODEL_FILE).write_bytes(proto.SerializeToString())
    set_fast_tokenizer_class(output_dir)
    result.in_memory = PreTrainedTokenizerFast.from_pretrained(str(output_dir))
    result.notes.append(
        "The Bengali normalizer is in tokenizer.json only; tokenizer.model keeps its own "
        "normalizer, so pass normalized text to the slow SentencePiece loader."
    )
    return result


__all__ = [
    "SP_MODEL_FILE",
    "load_model_proto",
    "locate_sentencepiece_model",
    "merge_sentencepiece",
]
