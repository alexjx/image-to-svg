from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from image_to_svg import cli as cli_module
from image_to_svg.llamacpp import (
    DEFAULT_LLAMA_CLI,
    LlamaCppClient,
    LlamaCppError,
    resolve_llama_cli,
)
from image_to_svg.models import GenerationOptions, StreamDone

SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
    '<rect width="64" height="64" fill="red"/><path d="M0 0h10v10z"/></svg>'
)


def _fake_cli(directory: Path, *, body: str | None = None) -> Path:
    script = directory / "llama-mtmd-cli"
    if body is None:
        body = f"""if [ "$1" = "--version" ]; then
  echo "version: fake 1.0"
  exit 0
fi
printf '%s' '{SVG}'
"""
    script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script.chmod(0o755)
    return script


def _model_files(directory: Path) -> tuple[Path, Path]:
    model = directory / "model.gguf"
    mmproj = directory / "mmproj.gguf"
    model.write_bytes(b"model")
    mmproj.write_bytes(b"mmproj")
    return model, mmproj


def test_resolve_llama_cli_uses_env(monkeypatch):
    monkeypatch.setenv("IMAGE_TO_SVG_LLAMA_CLI", "/tmp/custom-llama-cli")
    assert resolve_llama_cli(None) == Path("/tmp/custom-llama-cli")
    assert resolve_llama_cli("/tmp/arg-llama-cli") == Path("/tmp/arg-llama-cli")


def test_resolve_llama_cli_defaults_to_repo_local_build(monkeypatch):
    monkeypatch.delenv("IMAGE_TO_SVG_LLAMA_CLI", raising=False)
    assert Path(DEFAULT_LLAMA_CLI).is_absolute()
    assert Path(DEFAULT_LLAMA_CLI).parts[-3:] == ("llama-cpp", "bin", "llama-mtmd-cli")
    assert resolve_llama_cli(None) == Path(DEFAULT_LLAMA_CLI)


def test_command_matches_upstream_flags(tmp_path):
    binary = _fake_cli(tmp_path)
    model, mmproj = _model_files(tmp_path)
    image = tmp_path / "input.png"
    client = LlamaCppClient(
        binary=binary,
        model_path=model,
        mmproj_path=mmproj,
        threads=4,
        mmproj_offload=False,
        gpu_layers=12,
    )
    options = GenerationOptions(max_tokens=123, temperature=0.3, seed=7, num_ctx=4096)

    command = client.command(image, " SVG:", options)

    assert command[:3] == [str(binary), "-m", str(model)]
    assert command[command.index("--mmproj") + 1] == str(mmproj)
    assert command[command.index("--image") + 1] == str(image)
    assert command[command.index("-p") + 1] == " SVG:"
    assert command[command.index("-n") + 1] == "123"
    assert command[command.index("--temp") + 1] == "0.3"
    assert command[command.index("--seed") + 1] == "7"
    assert command[command.index("-c") + 1] == "4096"
    assert command[command.index("-t") + 1] == "4"
    assert command[command.index("-ngl") + 1] == "12"
    assert "--jinja" in command
    assert "--no-warmup" in command
    assert "--no-mmproj-offload" in command
    assert command[command.index("--top-k") + 1] == "0"
    assert command[command.index("--top-p") + 1] == "1.0"
    assert command[command.index("--repeat-penalty") + 1] == "1.0"

    gpu_command = LlamaCppClient(
        binary=binary,
        model_path=model,
        mmproj_path=mmproj,
        threads=1,
        mmproj_offload=True,
    ).command(image, " SVG:", options)
    assert "--no-mmproj-offload" not in gpu_command
    assert "--seed" not in LlamaCppClient(
        binary=binary, model_path=model, mmproj_path=mmproj, threads=1
    ).command(image, " SVG:", GenerationOptions())


def test_validate_missing_files_and_version(tmp_path):
    binary = _fake_cli(tmp_path)
    model, mmproj = _model_files(tmp_path)
    client = LlamaCppClient(binary=binary, model_path=model, mmproj_path=mmproj, threads=1)
    assert client.validate() == "version: fake 1.0"

    with pytest.raises(LlamaCppError, match="llama.cpp CLI not found"):
        LlamaCppClient(
            binary=tmp_path / "missing-cli", model_path=model, mmproj_path=mmproj
        ).validate()
    with pytest.raises(LlamaCppError, match="Model file not found"):
        LlamaCppClient(
            binary=binary, model_path=tmp_path / "missing.gguf", mmproj_path=mmproj
        ).validate()
    with pytest.raises(LlamaCppError, match="mmproj file not found"):
        LlamaCppClient(
            binary=binary, model_path=model, mmproj_path=tmp_path / "missing-mmproj.gguf"
        ).validate()


def test_stream_generate_streams_and_cleans_up_temp_image(tmp_path):
    binary = _fake_cli(tmp_path)
    model, mmproj = _model_files(tmp_path)
    seen_image = tmp_path / "seen-image.txt"
    script = f"""if [ "$1" = "--version" ]; then
  echo "version: fake 1.0"
  exit 0
fi
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--image" ]; then
    image="$2"
    test -f "$image" || exit 7
    printf '%s' "$image" > '{seen_image}'
    shift 2
    continue
  fi
  shift
done
printf '%s' '{SVG[:20]}'
printf '%s' '{SVG[20:]}'
"""
    binary = _fake_cli(tmp_path, body=script)
    client = LlamaCppClient(binary=binary, model_path=model, mmproj_path=mmproj, threads=1)
    events = list(client.stream_generate("ignored", " SVG:", b"pngbytes", GenerationOptions()))

    assert "".join(event for event in events if isinstance(event, str)) == SVG
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.stats.eval_tokens >= 1
    image_path = Path(seen_image.read_text(encoding="utf-8"))
    assert not image_path.exists()


def test_stream_generate_reports_cli_failure(tmp_path):
    binary = _fake_cli(
        tmp_path,
        body='if [ "$1" = "--version" ]; then echo "version: fake 1.0"; exit 0; fi\n'
        'echo "simulated failure" >&2\nexit 3\n',
    )
    model, mmproj = _model_files(tmp_path)
    client = LlamaCppClient(binary=binary, model_path=model, mmproj_path=mmproj, threads=1)
    with pytest.raises(LlamaCppError, match="simulated failure"):
        list(client.stream_generate("ignored", " SVG:", b"pngbytes", GenerationOptions()))


def test_cli_default_llamacpp_backend_and_check(tmp_path):
    binary = _fake_cli(tmp_path)
    model, mmproj = _model_files(tmp_path)
    base = [
        "--llama-cli",
        str(binary),
        "--model-path",
        str(model),
        "--mmproj-path",
        str(mmproj),
        "--llama-threads",
        "2",
    ]
    runner = CliRunner()

    check = runner.invoke(cli_module.cli, ["--check", *base], catch_exceptions=False)
    assert check.exit_code == 0, check.output
    assert "llama.cpp CLI" in check.output
    assert "Model" in check.output

    listing = runner.invoke(cli_module.cli, ["--list-models", *base], catch_exceptions=False)
    assert listing.exit_code == 0, listing.output
    assert str(model) in listing.output

    from PIL import Image

    image = tmp_path / "photo.png"
    Image.new("RGB", (32, 32), "red").save(image)
    output = tmp_path / "out.svg"
    result = runner.invoke(
        cli_module.cli,
        [str(image), "-o", str(output), "--force", "--no-preview", "--json", *base],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    item = payload["results"][0]
    assert item["status"] == "ok"
    assert item["svg"]["valid"] is True
    assert output.read_text(encoding="utf-8") == SVG + "\n"


def test_cli_llamacpp_preflight_reports_missing_model(tmp_path):
    binary = _fake_cli(tmp_path)
    _model, mmproj = _model_files(tmp_path)
    missing = tmp_path / "missing.gguf"
    runner = CliRunner()
    result = runner.invoke(
        cli_module.cli,
        [
            "--check",
            "--llama-cli",
            str(binary),
            "--model-path",
            str(missing),
            "--mmproj-path",
            str(mmproj),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 1
    assert "Model file not found" in result.output
