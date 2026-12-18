"""Streaming wrapper around the llama.cpp ``llama-mtmd-cli`` binary."""

from __future__ import annotations

import codecs
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from .models import (
    GenerationError,
    GenerationOptions,
    GenerationStats,
    StreamDone,
    StreamEvent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLAMA_CLI = str(PROJECT_ROOT / "llama-cpp" / "bin" / "llama-mtmd-cli")
DEFAULT_MODEL_PATH = (
    Path.home() / ".cache" / "llama-models" / "Unlimited-SVG" / "Unlimited-SVG-Q8_0.gguf"
)
DEFAULT_MMPROJ_PATH = (
    Path.home() / ".cache" / "llama-models" / "Unlimited-SVG" / "mmproj-Unlimited-SVG-F16.gguf"
)


class LlamaCppError(GenerationError):
    """The llama.cpp CLI could not be found, failed, or was interrupted."""


def resolve_llama_cli(value: str | Path | None) -> Path:
    raw = str(value) if value is not None else os.environ.get("IMAGE_TO_SVG_LLAMA_CLI")
    raw = (raw or DEFAULT_LLAMA_CLI).strip()
    candidate = Path(raw).expanduser()
    if candidate.exists() or os.sep in raw:
        return candidate
    found = shutil.which(raw)
    return Path(found) if found else candidate


def resolve_model_path(value: str | Path | None) -> Path:
    raw = value if value is not None else os.environ.get("IMAGE_TO_SVG_MODEL_PATH")
    return Path(raw or DEFAULT_MODEL_PATH).expanduser()


def resolve_mmproj_path(value: str | Path | None) -> Path:
    raw = value if value is not None else os.environ.get("IMAGE_TO_SVG_MMPROJ_PATH")
    return Path(raw or DEFAULT_MMPROJ_PATH).expanduser()


class LlamaCppClient:
    """Run one image through ``llama-mtmd-cli`` and stream its SVG to stdout."""

    def __init__(
        self,
        *,
        binary: str | Path | None = None,
        model_path: str | Path | None = None,
        mmproj_path: str | Path | None = None,
        threads: int | None = None,
        mmproj_offload: bool = False,
        gpu_layers: int | None = None,
    ):
        self.binary = resolve_llama_cli(binary)
        self.model_path = resolve_model_path(model_path)
        self.mmproj_path = resolve_mmproj_path(mmproj_path)
        self.threads = threads if threads is not None else os.cpu_count()
        self.mmproj_offload = mmproj_offload
        self.gpu_layers = gpu_layers
        self.host = str(self.binary)

    def validate(self) -> str:
        """Check that the CLI and model files are usable; return binary version text."""
        if not self.binary.is_file():
            raise LlamaCppError(
                f"llama.cpp CLI not found: {self.binary}. "
                "Pass --llama-cli or set IMAGE_TO_SVG_LLAMA_CLI."
            )
        try:
            executable = os.access(self.binary, os.X_OK)
        except OSError as exc:
            raise LlamaCppError(f"Cannot access {self.binary}: {exc}") from exc
        if not executable:
            raise LlamaCppError(f"llama.cpp CLI is not executable: {self.binary}")
        if not self.model_path.is_file():
            raise LlamaCppError(
                f"Model file not found: {self.model_path}. "
                "Pass --model-path or set IMAGE_TO_SVG_MODEL_PATH."
            )
        if not self.mmproj_path.is_file():
            raise LlamaCppError(
                f"mmproj file not found: {self.mmproj_path}. "
                "Pass --mmproj-path or set IMAGE_TO_SVG_MMPROJ_PATH."
            )
        try:
            result = subprocess.run(
                [str(self.binary), "--version"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise LlamaCppError(f"Cannot run {self.binary}: {exc}") from exc
        output = (result.stdout or result.stderr).strip()
        if result.returncode != 0:
            raise LlamaCppError(
                f"{self.binary} --version failed (exit {result.returncode}): {output[:300]}"
            )
        return output or "unknown"

    def command(
        self,
        image_path: Path,
        prompt: str,
        options: GenerationOptions,
    ) -> list[str]:
        command = [
            str(self.binary),
            "-m",
            str(self.model_path),
            "--mmproj",
            str(self.mmproj_path),
            "--image",
            str(image_path),
            "-p",
            prompt,
            "--jinja",
            "--no-warmup",
            "-n",
            str(options.max_tokens),
            "--temp",
            f"{options.temperature:g}",
            "-c",
            str(options.num_ctx),
            "--top-k",
            "0",
            "--top-p",
            "1.0",
            "--repeat-penalty",
            "1.0",
            "--repeat-last-n",
            "0",
        ]
        if options.seed is not None:
            command.extend(["--seed", str(options.seed)])
        if self.threads is not None:
            command.extend(["-t", str(self.threads)])
        if not self.mmproj_offload:
            command.append("--no-mmproj-offload")
        if self.gpu_layers is not None:
            command.extend(["-ngl", str(self.gpu_layers)])
        return command

    def unload_model(self, model: str) -> None:
        """No persistent server process to unload for the CLI backend."""

    def stream_generate(
        self,
        model: str,
        prompt: str,
        image: bytes,
        options: GenerationOptions,
    ) -> Iterator[StreamEvent]:
        del model  # model path is configured on the client
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="image-to-svg-") as directory:
            temp = Path(directory)
            image_path = temp / "input.png"
            image_path.write_bytes(image)
            stderr_path = temp / "llama.stderr"
            command = self.command(image_path, prompt, options)
            try:
                with open(stderr_path, "wb") as stderr_file:
                    process = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=stderr_file,
                    )
                    chunks = 0
                    first_token_s: float | None = None
                    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    try:
                        if process.stdout is None:
                            raise LlamaCppError("llama.cpp CLI provided no stdout stream")
                        while True:
                            data = os.read(process.stdout.fileno(), 4096)
                            if not data:
                                break
                            text = decoder.decode(data)
                            if not text:
                                continue
                            if first_token_s is None:
                                first_token_s = time.monotonic() - started
                            chunks += 1
                            yield text
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            if first_token_s is None:
                                first_token_s = time.monotonic() - started
                            chunks += 1
                            yield tail
                        returncode = process.wait()
                    except BaseException:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise
            except OSError as exc:
                raise LlamaCppError(f"Cannot run {self.binary}: {exc}") from exc
            stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
            if returncode != 0:
                detail = stderr_text.splitlines()[-1] if stderr_text else f"exit {returncode}"
                raise LlamaCppError(f"llama.cpp generation failed (exit {returncode}): {detail}")
            elapsed = max(0.0, time.monotonic() - started)
            stats = GenerationStats(
                done_reason="stop",
                total_s=elapsed,
                load_s=0.0,
                prompt_eval_s=0.0,
                eval_s=max(0.0, elapsed - (first_token_s or 0.0)),
                prompt_tokens=0,
                eval_tokens=chunks,
            )
            yield StreamDone(stats)
