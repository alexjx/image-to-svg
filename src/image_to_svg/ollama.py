"""Streaming client for a local Ollama server running the Unlimited-SVG vision model."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "unlimited-svg:q8_0"

_NS_PER_SECOND = 1_000_000_000


class OllamaError(RuntimeError):
    """Ollama cannot be reached, rejected a request, or failed mid-stream."""


class ModelNotFoundError(OllamaError):
    def __init__(self, model: str, available: list[str]):
        self.model = model
        self.available = available
        super().__init__(f"Model '{model}' is not installed on the Ollama server.")


@dataclass(frozen=True)
class GenerationOptions:
    max_tokens: int = 8192
    temperature: float = 0.0
    seed: int | None = None
    num_ctx: int = 32768

    def as_payload(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "num_predict": self.max_tokens,
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
        }
        if self.seed is not None:
            options["seed"] = self.seed
        return options


@dataclass(frozen=True)
class GenerationStats:
    done_reason: str
    total_s: float
    load_s: float
    prompt_eval_s: float
    eval_s: float
    prompt_tokens: int
    eval_tokens: int

    @property
    def tokens_per_s(self) -> float:
        return self.eval_tokens / self.eval_s if self.eval_s > 0 else 0.0


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size: int
    family: str
    parameter_size: str
    quantization: str
    capabilities: tuple[str, ...]


@dataclass(frozen=True)
class StreamDone:
    stats: GenerationStats


StreamEvent = str | StreamDone


class StreamingClient(Protocol):
    def stream_generate(
        self,
        model: str,
        prompt: str,
        image: bytes,
        options: GenerationOptions,
    ) -> Iterator[StreamEvent]: ...


def normalize_host(host: str | None) -> str:
    raw = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip()
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        message = payload.get("error")
        if isinstance(message, str) and message.strip():
            return message.strip()
    text = response.text.strip()
    return text[:300] if text else f"HTTP {response.status_code}"


def _as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _stats_from_done(data: dict[str, Any]) -> GenerationStats:
    def seconds(key: str) -> float:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        return float(value) / _NS_PER_SECOND

    return GenerationStats(
        done_reason=str(data.get("done_reason") or "stop"),
        total_s=seconds("total_duration"),
        load_s=seconds("load_duration"),
        prompt_eval_s=seconds("prompt_eval_duration"),
        eval_s=seconds("eval_duration"),
        prompt_tokens=_as_int(data.get("prompt_eval_count") or 0),
        eval_tokens=_as_int(data.get("eval_count") or 0),
    )


class OllamaClient:
    def __init__(
        self,
        host: str | None = None,
        *,
        timeout: float = 900.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.host = normalize_host(host)
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.host,
            timeout=self._timeout,
            transport=self._transport,
            trust_env=True,
        )

    def _describe_transport_error(self, exc: httpx.HTTPError) -> str:
        if isinstance(exc, httpx.TimeoutException):
            return f"Timed out talking to Ollama at {self.host}."
        return (
            f"Cannot reach Ollama at {self.host}. "
            "Check that the server is running or pass --host."
        )

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        try:
            with self._client() as client:
                if payload is None:
                    response = client.get(path)
                else:
                    response = client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise OllamaError(self._describe_transport_error(exc)) from exc
        if response.status_code >= 400:
            raise OllamaError(
                f"Ollama returned HTTP {response.status_code} for {path}: "
                f"{_error_message(response)}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise OllamaError(f"Ollama returned invalid JSON for {path}.") from exc

    def unload_model(self, model: str) -> None:
        """Ask Ollama to release the model from memory immediately."""
        self._request_json("/api/generate", {"model": model, "keep_alive": 0})

    def version(self) -> str:
        data = self._request_json("/api/version")
        if not isinstance(data, dict):
            raise OllamaError("Ollama returned an unexpected version payload.")
        return str(data.get("version") or "unknown")

    def list_models(self) -> list[ModelInfo]:
        data = self._request_json("/api/tags")
        raw_models = data.get("models") if isinstance(data, dict) else None
        models: list[ModelInfo] = []
        for item in raw_models or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if not name:
                continue
            raw_details = item.get("details")
            details: dict[str, Any] = raw_details if isinstance(raw_details, dict) else {}
            models.append(
                ModelInfo(
                    name=str(name),
                    size=_as_int(item.get("size") or 0),
                    family=str(details.get("family") or ""),
                    parameter_size=str(details.get("parameter_size") or ""),
                    quantization=str(details.get("quantization_level") or ""),
                    capabilities=tuple(str(cap) for cap in (item.get("capabilities") or ())),
                )
            )
        return models

    def resolve_model(self, name: str, models: list[ModelInfo] | None = None) -> str:
        installed = models if models is not None else self.list_models()
        names = [model.name for model in installed]
        if name in names:
            return name
        if ":" not in name:
            matches = [candidate for candidate in names if candidate.split(":", 1)[0] == name]
            if len(matches) == 1:
                return matches[0]
        raise ModelNotFoundError(name, names)

    def stream_generate(
        self,
        model: str,
        prompt: str,
        image: bytes,
        options: GenerationOptions,
    ) -> Iterator[StreamEvent]:
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [base64.b64encode(image).decode("ascii")],
            "stream": True,
            "options": options.as_payload(),
        }
        try:
            with (
                self._client() as client,
                client.stream("POST", "/api/generate", json=payload) as response,
            ):
                if response.status_code >= 400:
                    response.read()
                    raise OllamaError(
                        "Ollama rejected the generation request "
                        f"(HTTP {response.status_code}): {_error_message(response)}"
                    )
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaError("Ollama sent an unreadable streaming chunk.") from exc
                    if not isinstance(data, dict):
                        raise OllamaError("Ollama sent an unexpected streaming chunk.")
                    error = data.get("error")
                    if error:
                        raise OllamaError(f"Ollama generation failed: {error}")
                    text = data.get("response")
                    if text:
                        yield str(text)
                    if data.get("done"):
                        yield StreamDone(_stats_from_done(data))
                        return
        except httpx.HTTPError as exc:
            raise OllamaError(self._describe_transport_error(exc)) from exc
        raise OllamaError("Ollama stream ended before the final statistics arrived.")
