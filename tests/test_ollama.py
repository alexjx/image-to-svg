from __future__ import annotations

import json

import httpx
import pytest

from image_to_svg.ollama import (
    GenerationOptions,
    GenerationStats,
    ModelInfo,
    ModelNotFoundError,
    OllamaClient,
    OllamaError,
    StreamDone,
    normalize_host,
)


def _client(handler) -> OllamaClient:
    return OllamaClient("http://ollama.test:11434", transport=httpx.MockTransport(handler))


def test_normalize_host_forms():
    assert normalize_host("localhost:11434") == "http://localhost:11434"
    assert normalize_host("http://example:1234/") == "http://example:1234"
    assert normalize_host(None) == "http://localhost:11434"


def test_list_models_parses_details():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "unlimited-svg:q8_0",
                        "size": 3951234209,
                        "details": {
                            "family": "deepseek2-ocr",
                            "parameter_size": "2.9B",
                            "quantization_level": "Q8_0",
                        },
                        "capabilities": ["completion", "vision"],
                    },
                    {"name": "legacy", "details": None},
                ]
            },
        )

    models = _client(handler).list_models()
    assert models[0] == ModelInfo(
        name="unlimited-svg:q8_0",
        size=3951234209,
        family="deepseek2-ocr",
        parameter_size="2.9B",
        quantization="Q8_0",
        capabilities=("completion", "vision"),
    )
    assert models[1].family == ""
    assert models[1].capabilities == ()


def test_resolve_model_exact_and_base_name():
    models = [
        ModelInfo("unlimited-svg:q8_0", 1, "", "", "", ()),
        ModelInfo("qwen:latest", 1, "", "", "", ()),
    ]
    client = _client(lambda request: httpx.Response(200, json={"models": []}))
    assert client.resolve_model("unlimited-svg:q8_0", models) == "unlimited-svg:q8_0"
    assert client.resolve_model("unlimited-svg", models) == "unlimited-svg:q8_0"


def test_resolve_model_missing_lists_available():
    models = [ModelInfo("other:latest", 1, "", "", "", ())]
    client = _client(lambda request: httpx.Response(200, json={"models": []}))
    with pytest.raises(ModelNotFoundError) as exc_info:
        client.resolve_model("missing", models)
    assert exc_info.value.available == ["other:latest"]


def test_version_and_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        return httpx.Response(500, json={"error": "boom"})

    client = _client(handler)
    assert client.version() == "0.40.21"
    with pytest.raises(OllamaError) as exc_info:
        client.list_models()
    assert "boom" in str(exc_info.value)
    assert "HTTP 500" in str(exc_info.value)


def test_connection_error_mentions_host():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(OllamaError) as exc_info:
        _client(handler).list_models()
    assert "Cannot reach Ollama at http://ollama.test:11434" in str(exc_info.value)


def test_timeout_error_message():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(OllamaError) as exc_info:
        _client(handler).list_models()
    assert "Timed out" in str(exc_info.value)


def test_stream_generate_yields_chunks_and_stats():
    lines = [
        json.dumps({"response": "<svg", "done": False}),
        json.dumps({"response": "></svg>", "done": False}),
        json.dumps(
            {
                "response": "",
                "done": True,
                "done_reason": "stop",
                "total_duration": 2_000_000_000,
                "load_duration": 500_000_000,
                "prompt_eval_duration": 400_000_000,
                "eval_duration": 800_000_000,
                "prompt_eval_count": 12,
                "eval_count": 2,
            }
        ),
    ]
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        captured.append(request)
        return httpx.Response(200, content=("\n".join(lines) + "\n").encode())

    options = GenerationOptions(max_tokens=100, temperature=0.0, seed=7, num_ctx=2048)
    events = list(_client(handler).stream_generate("model:tag", "SVG:", b"pngbytes", options))
    assert events[:-1] == ["<svg", "></svg>"]
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.stats == GenerationStats(
        done_reason="stop",
        total_s=2.0,
        load_s=0.5,
        prompt_eval_s=0.4,
        eval_s=0.8,
        prompt_tokens=12,
        eval_tokens=2,
    )
    assert done.stats.tokens_per_s == pytest.approx(2.5)

    payload = json.loads(captured[0].content)
    assert payload["model"] == "model:tag"
    assert payload["prompt"] == "SVG:"
    assert payload["stream"] is True
    assert payload["images"]
    assert payload["options"] == {
        "num_predict": 100,
        "temperature": 0.0,
        "num_ctx": 2048,
        "seed": 7,
    }


def test_stream_generate_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'x' not found"})

    client = _client(handler)
    with pytest.raises(OllamaError) as exc_info:
        list(client.stream_generate("x", "SVG:", b"data", GenerationOptions()))
    assert "model 'x' not found" in str(exc_info.value)


def test_stream_generate_inline_error():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.dumps({"error": "out of memory"}) + "\n"
        return httpx.Response(200, content=body.encode())

    with pytest.raises(OllamaError) as exc_info:
        list(_client(handler).stream_generate("x", "SVG:", b"data", GenerationOptions()))
    assert "out of memory" in str(exc_info.value)


def test_stream_generate_missing_done_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"response": "<svg"}\n')

    with pytest.raises(OllamaError) as exc_info:
        list(_client(handler).stream_generate("x", "SVG:", b"data", GenerationOptions()))
    assert "before the final statistics" in str(exc_info.value)
