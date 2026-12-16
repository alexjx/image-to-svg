"""Command line entry point for image-to-svg."""

from __future__ import annotations

import json
import os
from pathlib import Path

import click
from rich.console import Console

from . import __version__, planning, raster, ui
from .models import GenerationSettings, ImageResult
from .ollama import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    GenerationOptions,
    ModelNotFoundError,
    OllamaClient,
    OllamaError,
)
from .pipeline import GenerationInterrupted, generate_image


def _resolve_model_option(model: str | None) -> str:
    return (model or os.environ.get("IMAGE_TO_SVG_MODEL") or DEFAULT_MODEL).strip()


def _resolve_host_option(host: str | None) -> str:
    return host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST


def _run_list_models(
    console: Console,
    err_console: Console,
    host: str,
    default_model: str,
) -> int:
    client = OllamaClient(host)
    try:
        models = client.list_models()
    except OllamaError as exc:
        err_console.print(f"[red]Error:[/] {exc}")
        return 1
    ui.print_models(console, models, default_model)
    return 0


def _run_check(
    console: Console,
    err_console: Console,
    host: str,
    model_name: str,
) -> int:
    client = OllamaClient(host)
    try:
        version = client.version()
    except OllamaError as exc:
        err_console.print(f"[red]✗[/] {exc}")
        return 1
    console.print(
        f"[green]✓[/] Ollama server reachable at [bold]{client.host}[/] [dim](v{version})[/]"
    )

    ok = True
    try:
        models = client.list_models()
        resolved = client.resolve_model(model_name, models)
        info = next((model for model in models if model.name == resolved), None)
    except ModelNotFoundError as exc:
        err_console.print(f"[red]✗[/] {exc}")
        if exc.available:
            err_console.print(
                "  [dim]Installed models: " + ", ".join(sorted(exc.available)) + "[/]"
            )
        ok = False
    except OllamaError as exc:
        err_console.print(f"[red]✗[/] {exc}")
        ok = False
    else:
        capabilities = ", ".join(info.capabilities) if info and info.capabilities else "unknown"
        details = (
            f"{info.family}, {info.parameter_size}, {info.quantization}"
            if info
            else "no details"
        )
        console.print(
            f"[green]✓[/] Model [bold]{resolved}[/] installed "
            f"[dim]({details}; capabilities: {capabilities})[/]"
        )
        if info is not None and "vision" not in info.capabilities:
            console.print(
                "[yellow]![/] Model does not report the 'vision' capability; "
                "image input may be rejected."
            )
            ok = False

    if raster.raster_available():
        console.print("[green]✓[/] SVG rasterization ready [dim](cairosvg)[/]")
    else:
        console.print(
            "[yellow]![/] SVG rasterization unavailable; preview and --png will be skipped."
        )
    return 0 if ok else 1


def _serialize_result(result: ImageResult) -> dict[str, object]:
    stats = result.stats
    doc = result.doc
    payload: dict[str, object] = {
        "image": str(result.image),
        "output": str(result.output) if result.output is not None else None,
        "status": result.status,
        "error": result.error,
        "notes": list(result.notes),
        "png": str(result.png) if result.png is not None else None,
        "similarity": round(result.similarity, 4) if result.similarity is not None else None,
    }
    if doc is not None:
        payload["svg"] = {
            "valid": doc.valid,
            "width": doc.width,
            "height": doc.height,
            "viewbox": doc.viewbox,
            "elements": doc.elements,
            "paths": doc.paths,
            "bytes": doc.byte_size,
        }
    else:
        payload["svg"] = None
    if stats is not None:
        payload["tokens"] = {
            "generated": stats.eval_tokens,
            "prompt": stats.prompt_tokens,
            "tokens_per_second": round(stats.tokens_per_s, 2),
        }
        payload["timings"] = {
            "elapsed_s": round(result.elapsed_s, 3),
            "first_token_s": (
                round(result.first_token_s, 3) if result.first_token_s is not None else None
            ),
            "prefill_s": round(stats.prompt_eval_s, 3),
            "generate_s": round(stats.eval_s, 3),
            "load_s": round(stats.load_s, 3),
            "total_server_s": round(stats.total_s, 3),
            "done_reason": stats.done_reason,
        }
    else:
        payload["tokens"] = None
        payload["timings"] = {"elapsed_s": round(result.elapsed_s, 3)}
    return payload


@click.command(
    name="image-to-svg",
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.argument(
    "images",
    nargs=-1,
    type=click.Path(path_type=Path, exists=True, dir_okay=True, file_okay=True),
)
@click.option(
    "-o",
    "--out",
    type=click.Path(path_type=Path, dir_okay=True, file_okay=True),
    help="Output SVG file (or an existing directory for a single image).",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path, file_okay=False),
    help="Directory for generated SVG files; created if missing.",
)
@click.option(
    "-m",
    "--model",
    default=None,
    help=f"Ollama model tag (default: $IMAGE_TO_SVG_MODEL or {DEFAULT_MODEL}).",
)
@click.option(
    "--host",
    default=None,
    help="Ollama server URL (default: $OLLAMA_HOST or http://localhost:11434).",
)
@click.option(
    "-p",
    "--prompt",
    default="SVG:",
    show_default=True,
    help="Prompt sent alongside the image.",
)
@click.option(
    "-n",
    "--max-tokens",
    type=click.IntRange(min=1),
    default=8192,
    show_default=True,
    help="Maximum tokens to generate.",
)
@click.option(
    "--temperature",
    type=click.FloatRange(min=0.0),
    default=0.0,
    show_default=True,
    help="Sampling temperature.",
)
@click.option("--seed", type=int, default=None, help="Sampling seed for reproducible output.")
@click.option(
    "--num-ctx",
    type=click.IntRange(min=512),
    default=32768,
    show_default=True,
    help="Context window size.",
)
@click.option("--png", "export_png", is_flag=True, help="Also rasterize the SVG to a sibling .png.")
@click.option(
    "--preview/--no-preview",
    default=None,
    help="Show an inline terminal preview (auto: on for a single image in a terminal).",
)
@click.option(
    "--preview-width",
    type=click.IntRange(min=8),
    default=48,
    show_default=True,
    help="Preview width in terminal columns.",
)
@click.option(
    "--verify",
    is_flag=True,
    help="Report render similarity against the prepared input image.",
)
@click.option("-f", "--force", is_flag=True, help="Overwrite existing output files.")
@click.option("-q", "--quiet", is_flag=True, help="Only print output paths (errors go to stderr).")
@click.option("--json", "json_mode", is_flag=True, help="Emit machine-readable JSON on stdout.")
@click.option(
    "--list-models", is_flag=True, help="List models installed on the Ollama server and exit."
)
@click.option(
    "--check",
    "check_mode",
    is_flag=True,
    help="Verify the Ollama server, model, and preview backend, then exit.",
)
@click.version_option(version=__version__, prog_name="image-to-svg")
def cli(
    images: tuple[Path, ...],
    out: Path | None,
    out_dir: Path | None,
    model: str | None,
    host: str | None,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int | None,
    num_ctx: int,
    export_png: bool,
    preview: bool | None,
    preview_width: int,
    verify: bool,
    force: bool,
    quiet: bool,
    json_mode: bool,
    list_models: bool,
    check_mode: bool,
) -> None:
    ctx = click.get_current_context()
    console = Console()
    err_console = Console(stderr=True)
    model_name = _resolve_model_option(model)
    host_option = _resolve_host_option(host)

    if list_models or check_mode:
        if images:
            raise click.UsageError("--list-models and --check cannot be combined with input images.")
        if list_models and check_mode:
            raise click.UsageError("Choose either --list-models or --check.")
        if list_models:
            ctx.exit(_run_list_models(console, err_console, host_option, model_name))
        ctx.exit(_run_check(console, err_console, host_option, model_name))

    if not images:
        click.echo(ctx.get_help())
        ctx.exit(2)
    if quiet and json_mode:
        raise click.UsageError("--quiet and --json cannot be combined.")

    try:
        jobs = planning.plan_jobs(images, out=out, out_dir=out_dir)
        planning.validate_outputs(jobs, force=force, png=export_png)
    except planning.PlanningError as exc:
        raise click.ClickException(str(exc)) from None

    client = OllamaClient(host_option)
    try:
        resolved_model = client.resolve_model(model_name)
    except ModelNotFoundError as exc:
        if json_mode:
            click.echo(json.dumps({"error": str(exc), "results": []}, indent=2))
        else:
            err_console.print(f"[red]Error:[/] {exc}")
            if exc.available:
                err_console.print(
                    "[dim]Installed models: " + ", ".join(sorted(exc.available)) + "[/]"
                )
            err_console.print(
                "[dim]Hint: pass --model NAME or run 'image-to-svg --list-models'.[/]"
            )
        ctx.exit(1)
    except OllamaError as exc:
        if json_mode:
            click.echo(json.dumps({"error": str(exc), "results": []}, indent=2))
        else:
            err_console.print(f"[red]Error:[/] {exc}")
        ctx.exit(1)

    single = len(jobs) == 1
    if preview is None:
        show_preview = single and console.is_terminal
    else:
        show_preview = preview
    if quiet or json_mode:
        show_preview = False
    interactive = console.is_terminal and not quiet and not json_mode

    settings = GenerationSettings(
        model=resolved_model,
        host=client.host,
        prompt=prompt,
        options=GenerationOptions(
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            num_ctx=num_ctx,
        ),
        export_png=export_png,
        preview=show_preview,
        preview_cols=preview_width,
        force=force,
        verify=verify,
    )

    results: list[ImageResult] = []
    total_jobs = len(jobs)
    try:
        for index, job in enumerate(jobs, start=1):
            result = generate_image(
                job.image,
                job.output,
                client=client,
                settings=settings,
                console=console,
                interactive=interactive,
                index=index if total_jobs > 1 else None,
                total=total_jobs if total_jobs > 1 else None,
            )
            results.append(result)
            if json_mode:
                continue
            if quiet:
                if result.output is not None:
                    click.echo(str(result.output))
                if result.error:
                    err_console.print(f"{result.image}: {result.error}", highlight=False)
            elif total_jobs == 1:
                ui.print_image_result(console, result, show_preview=show_preview)
            else:
                ui.print_batch_line(console, result, index, total_jobs)
    except GenerationInterrupted as exc:
        message = "Interrupted."
        if exc.partial is not None:
            message += f" Partial output saved to {exc.partial}"
        err_console.print(f"[yellow]{message}[/]")
        ctx.exit(130)
    finally:
        try:
            client.unload_model(resolved_model)
        except OllamaError:
            pass

    if json_mode:
        click.echo(
            json.dumps({"results": [_serialize_result(result) for result in results]}, indent=2)
        )
    elif not quiet and total_jobs > 1:
        ui.print_batch_summary(console, results)

    failed = any(result.status != "ok" for result in results)
    ctx.exit(1 if failed else 0)


if __name__ == "__main__":
    cli()
