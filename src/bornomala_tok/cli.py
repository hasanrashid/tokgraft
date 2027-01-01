"""Typer CLI entrypoints for bornomala-tok (profile, mine, merge, init-embed)."""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from bornomala_tok import __version__

console = Console()

app = typer.Typer(
    name="bornomala-tok",
    help="Bengali Tokenizer Surgery & Fertility Suite for Open-Weight LLMs.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"bornomala-tok [bold cyan]v{__version__}[/bold cyan]")
        raise typer.Exit(code=0)


def _not_implemented_yet(command_name: str, stage: str, phase: str) -> None:
    console.print(
        Panel(
            f"[bold yellow]{command_name}[/bold yellow] ({stage}) is scaffolded "
            f"and scheduled for implementation in [bold]{phase}[/bold].",
            title="bornomala-tok scaffold",
            border_style="yellow",
        )
    )
    raise typer.Exit(code=1)


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            help="Show the bornomala-tok version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """bornomala-tok CLI root callback."""


@app.command("profile")
def profile_cmd() -> None:
    """Stage 1: Audit Bengali subword fertility, BPT, byte-fallback %, and CIR."""
    _not_implemented_yet(
        command_name="profile",
        stage="Stage 1: Cross-Model Fertility & Fragmentation Profiler",
        phase="Phase 1",
    )


@app.command("mine")
def mine_cmd() -> None:
    """Stage 2: Canonicalize Bengali corpora and mine high-value subword candidates."""
    _not_implemented_yet(
        command_name="mine",
        stage="Stage 2: Deterministic Normalizer & Subword Miner",
        phase="Phase 2",
    )


@app.command("merge")
def merge_cmd() -> None:
    """Stage 3: Perform collision-free Byte-Level BPE or SentencePiece vocab surgery."""
    _not_implemented_yet(
        command_name="merge",
        stage="Stage 3: Architecture-Aware Vocabulary Surgery",
        phase="Phase 2",
    )


@app.command("init-embed")
def init_embed_cmd() -> None:
    """Stage 4: Resize embeddings with L2-norm preservation and tied-weight sync."""
    _not_implemented_yet(
        command_name="init-embed",
        stage="Stage 4: Norm-Preserving Embedding Initialization",
        phase="Phase 3",
    )


if __name__ == "__main__":
    app()
