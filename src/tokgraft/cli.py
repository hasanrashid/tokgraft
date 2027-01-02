"""Typer CLI entrypoints for tokgraft (profile, mine, merge, init-embed)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from tokgraft import __version__
from tokgraft.miner.engine import (
    load_mined_vocabulary,
    mine_bengali_vocab,
    save_mined_vocabulary,
)
from tokgraft.profiler.engine import (
    DEFAULT_MODELS,
    ModelLoadError,
    _skip_reason,
    default_tokenizer_loader,
    run_audit,
)
from tokgraft.schemas import AuditSummary, MergeReport, MiningStrategy
from tokgraft.surgery import merge_vocabulary, save_merge_report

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


def _load_tokenizer_for_cli(model_id: str) -> Any:
    """Load a tokenizer; turn login and model-ID problems into clear messages."""
    try:
        return default_tokenizer_loader(model_id)
    except Exception as exc:
        reason = _skip_reason(exc)
        if reason is None:
            raise ModelLoadError(model_id, exc) from exc
        msg = f"Cannot load '{model_id}': {reason}."
        raise ValueError(msg) from exc


def _render_merge_report(report: MergeReport) -> None:
    """Print before/after scores and pass/fail badges for the safety checks."""
    if report.before_audit is not None and report.after_audit is not None:
        before, after = report.before_audit, report.after_audit
        table = Table(
            title="tokgraft Phase 2 — Before vs After (normalized benchmarks)",
            header_style="bold cyan",
        )
        table.add_column("Metric", style="bold")
        table.add_column("Before", justify="right")
        table.add_column("After", justify="right")
        rows = [
            ("Fertility (tokens/word)", before.overall_fertility, after.overall_fertility, ""),
            ("BPT (bytes/token)", before.overall_bpt, after.overall_bpt, ""),
            ("Byte-fallback %", before.overall_byte_fallback_rate,
             after.overall_byte_fallback_rate, "%"),
            ("BN byte-fallback %", before.overall_bengali_byte_fallback_rate,
             after.overall_bengali_byte_fallback_rate, "%"),
            ("CIR %", before.overall_cir, after.overall_cir, "%"),
        ]
        for name, b, a, unit in rows:
            table.add_row(name, f"{b:.2f}{unit}", f"{a:.2f}{unit}")
        console.print(table)

    safety = report.safety

    def badge(ok: bool) -> str:
        return "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"

    console.print(f"Special token IDs      {badge(safety.special_tokens_preserved)}")
    console.print(f"Chat template          {badge(safety.chat_template_preserved)}")
    console.print(f"Round trip and reload  {badge(safety.round_trip_passed)}")
    console.print(
        f"Unreachable tokens     {badge(not safety.unreachable_tokens)} "
        f"({len(safety.unreachable_tokens)})"
    )
    console.print(f"Bengali byte fallback  {safety.bengali_byte_fallback_rate:.2f}% (test text)")
    console.print(
        f"Vocab {report.base_vocab_size} -> {report.new_vocab_size} "
        f"(+{report.added_token_count})"
    )
    for detail in safety.details:
        console.print(f"[red]•[/red] {escape(detail)}", soft_wrap=True)
    for note in report.notes:
        console.print(f"Note: {escape(note)}", soft_wrap=True)


@app.command("mine")
def mine_cmd(
    corpus: Annotated[
        Path,
        typer.Option("--corpus", "-c", help="Bengali .txt file or folder of .txt files."),
    ],
    base_model: Annotated[
        str,
        typer.Option("--base-model", "-m", help="Hugging Face model ID or local tokenizer path."),
    ] = "Qwen/Qwen2.5-1.5B",
    num_tokens: Annotated[
        int,
        typer.Option("--num-tokens", "-n", help="Number of Bengali tokens to mine."),
    ] = 2000,
    strategy: Annotated[
        str | None,
        typer.Option(
            "--strategy",
            "-s",
            help="continued_bpe or direct_add (default: direct_add).",
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output JSON path for the mined vocabulary."),
    ] = Path("mined_bn.json"),
) -> None:
    """Stage 2: Canonicalize Bengali corpora and mine high-value subword candidates."""
    if strategy is not None and strategy not in ("continued_bpe", "direct_add"):
        console.print(
            f"[bold red]Validation error:[/bold red] unknown strategy {escape(strategy)!r}; "
            "use continued_bpe or direct_add."
        )
        raise typer.Exit(code=1)
    chosen: MiningStrategy | None = (
        "continued_bpe" if strategy == "continued_bpe"
        else "direct_add" if strategy == "direct_add"
        else None
    )
    try:
        vocab = mine_bengali_vocab(
            base_model_id=base_model,
            corpus=corpus,
            num_tokens=num_tokens,
            strategy=chosen,
            tokenizer_loader=_load_tokenizer_for_cli,
        )
    except ValueError as exc:
        console.print(f"[bold red]Validation error:[/bold red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(code=1) from exc
    except ModelLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(code=1) from exc

    save_mined_vocabulary(vocab, output)
    console.print(
        f"Mined [bold]{vocab.actual_tokens}[/bold] of {vocab.requested_tokens} requested "
        f"Bengali tokens ({vocab.strategy}, {vocab.tokenizer_family}); "
        f"{vocab.skipped_existing_count} were already in the vocabulary."
    )
    preview = ", ".join(t.text for t in vocab.tokens[:15])
    if preview:
        console.print(f"Top pieces: {escape(preview)}", soft_wrap=True)
    console.print(f"Saved mined vocabulary to [bold green]{output}[/bold green]")


@app.command("merge")
def merge_cmd(
    base_model: Annotated[
        str,
        typer.Option("--base-model", "-m", help="Base Hugging Face model ID or local path."),
    ],
    mined: Annotated[
        Path,
        typer.Option("--mined", "-i", help="Mined vocabulary JSON from `tokgraft mine`."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Folder for the upgraded tokenizer."),
    ],
    verify_benchmarks: Annotated[
        Path | None,
        typer.Option(
            "--verify-benchmarks",
            "-b",
            help="Benchmark folder for a before-vs-after comparison.",
        ),
    ] = None,
    report_path: Annotated[
        Path | None,
        typer.Option("--report", "-r", help="MergeReport JSON path."),
    ] = None,
) -> None:
    """Stage 3: Perform collision-free Byte-Level BPE or SentencePiece vocab surgery."""
    try:
        vocab = load_mined_vocabulary(mined)
        report = merge_vocabulary(
            base_model_id=base_model,
            vocab=vocab,
            output_dir=output_dir,
            benchmarks_dir=verify_benchmarks,
            tokenizer_loader=_load_tokenizer_for_cli,
        )
    except (ValueError, ValidationError) as exc:
        console.print(f"[bold red]Validation error:[/bold red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(code=1) from exc
    except ModelLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(code=1) from exc

    _render_merge_report(report)
    target = report_path if report_path is not None else output_dir / "merge_report.json"
    save_merge_report(report, target)
    console.print(f"\nSaved merge report to [bold green]{target}[/bold green]")
    if not report.safety.passed:
        console.print("[bold red]Safety checks failed; do not use this tokenizer.[/bold red]")
        raise typer.Exit(code=2)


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
