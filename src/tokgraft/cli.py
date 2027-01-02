"""Typer CLI entrypoints for tokgraft (profile, mine, merge, init-embed)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from tokgraft import __version__
from tokgraft.profiler.engine import DEFAULT_MODELS, ModelLoadError, run_audit
from tokgraft.schemas import AuditSummary

console = Console()

app = typer.Typer(
    name="tokgraft",
    help="Bengali Tokenizer Surgery & Fertility Suite for Open-Weight LLMs.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"tokgraft [bold cyan]v{__version__}[/bold cyan]")
        raise typer.Exit(code=0)


def _not_implemented_yet(command_name: str, stage: str, phase: str) -> None:
    console.print(
        Panel(
            f"[bold yellow]{command_name}[/bold yellow] ({stage}) is scaffolded "
            f"and scheduled for implementation in [bold]{phase}[/bold].",
            title="tokgraft scaffold",
            border_style="yellow",
        )
    )
    raise typer.Exit(code=1)


def _render_audit_summary(summary: AuditSummary) -> None:
    """Render a side-by-side Rich table of overall cross-model Bengali tokenization scores."""
    table = Table(
        title="tokgraft Phase 1 — Cross-Model Bengali Tokenizer Audit",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Model", style="bold", overflow="fold", min_width=10)
    table.add_column("Family", overflow="fold", min_width=6)
    table.add_column("Fertility", justify="right", no_wrap=True)
    table.add_column("BPT", justify="right", no_wrap=True)
    table.add_column("FB %", justify="right", no_wrap=True)
    table.add_column("BN BPT", justify="right", no_wrap=True)
    table.add_column("BN FB %", justify="right", no_wrap=True)
    table.add_column("CIR %", justify="right", no_wrap=True)

    for report in summary.reports:
        table.add_row(
            report.model_id,
            report.tokenizer_family,
            f"{report.overall_fertility:.2f}",
            f"{report.overall_bpt:.2f}",
            f"{report.overall_byte_fallback_rate:.2f}%",
            f"{report.overall_bengali_bpt:.2f}",
            f"{report.overall_bengali_byte_fallback_rate:.2f}%",
            f"{report.overall_cir:.2f}%",
        )

    if summary.reports:
        console.print(table)
        console.print(
            "BN = Bengali text only (U+0980..U+09FF). FB %: byte-fallback tokens / all tokens. "
            "BN BPT: Bengali bytes per token that "
            "touches Bengali. BN FB %: share of Bengali characters in fallback tokens.",
            soft_wrap=True,
        )
        for report in summary.reports:
            for note in report.notes:
                console.print(f"Note: {escape(note)}", soft_wrap=True)
    else:
        console.print(
            "[yellow]No models were profiled (all requested models were skipped).[/yellow]"
        )

    if summary.skipped_models:
        console.print("\n[bold yellow]Skipped Models:[/bold yellow]")
        for model_id, reason in summary.skipped_models.items():
            console.print(f"  • [bold]{escape(model_id)}[/bold]: {escape(reason)}")


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            help="Show the tokgraft version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """tokgraft CLI root callback."""


@app.command("profile")
def profile_cmd(
    models: Annotated[
        list[str] | None,
        typer.Option(
            "--models",
            "-m",
            help=(
                "Hugging Face model IDs to audit. Repeat -m/--models for multiple models "
                "(defaults to Qwen/Qwen2.5-1.5B and csebuetnlp/banglabert)."
            ),
        ),
    ] = None,
    benchmarks_dir: Annotated[
        Path,
        typer.Option(
            "--benchmarks-dir",
            "-b",
            help="Directory containing UTF-8 Bengali .txt benchmark slices.",
        ),
    ] = Path("benchmarks"),
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Path to write the JSON AuditSummary report.",
        ),
    ] = Path("phase1_audit.json"),
) -> None:
    """Stage 1: Audit Bengali subword fertility, BPT, byte-fallback %, and CIR."""
    target_models = list(models) if models else list(DEFAULT_MODELS)

    try:
        summary = run_audit(models=target_models, benchmarks_dir=benchmarks_dir)
    except ValueError as exc:
        console.print(f"[bold red]Validation error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    except ModelLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(code=1) from exc

    _render_audit_summary(summary)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        console.print(f"\nSaved audit report to [bold green]{output}[/bold green]")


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
