from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner
from PIL import Image

from image_to_svg import cli as cli_module

HOST = "http://fake-ollama.test:11434"
REAL_OLLAMA_CLIENT = cli_module.OllamaClient
MODEL = "unlimited-svg:q8_0"
SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
    '<rect width="64" height="64" fill="red"/><path d="M0 0h10v10z"/></svg>'
)


def _transport(
    *,
    svg: str = SVG,
    models: list[str] | None = None,
    calls: list[httpx.Request] | None = None,
    unloads: list[httpx.Request] | None = None,
    failure: Exception | None = None,
    done_reason: str = "stop",
) -> httpx.MockTransport:
    installed = models if models is not None else [MODEL]

    def handler(request: httpx.Request) -> httpx.Response:
        if failure is not None:
            raise failure
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": name,
                            "size": 3951234209,
                            "details": {
                                "family": "deepseek2-ocr",
                                "parameter_size": "2.9B",
                                "quantization_level": "Q8_0",
                            },
                            "capabilities": ["completion", "vision"],
                        }
                        for name in installed
                    ]
                },
            )
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if path == "/api/generate":
            payload = json.loads(request.content or b"{}")
            if "images" not in payload and payload.get("keep_alive") == 0:
                if unloads is not None:
                    unloads.append(request)
                return httpx.Response(
                    200,
                    json={
                        "model": payload.get("model"),
                        "done": True,
                        "done_reason": "unload",
                    },
                )
            if calls is not None:
                calls.append(request)
            chunks = [svg[0:20], svg[20:60], svg[60:]]
            lines = [json.dumps({"response": chunk, "done": False}) for chunk in chunks if chunk]
            lines.append(
                json.dumps(
                    {
                        "response": "",
                        "done": True,
                        "done_reason": done_reason,
                        "total_duration": 2_000_000_000,
                        "load_duration": 500_000_000,
                        "prompt_eval_duration": 400_000_000,
                        "eval_duration": 600_000_000,
                        "prompt_eval_count": 100,
                        "eval_count": 3,
                    }
                )
            )
            return httpx.Response(200, content=("\n".join(lines) + "\n").encode())
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


@pytest.fixture
def install_transport(monkeypatch):
    def install(transport: httpx.MockTransport) -> None:
        def factory(host=None, **kwargs):
            return REAL_OLLAMA_CLIENT(host or HOST, transport=transport)

        monkeypatch.setattr(cli_module, "OllamaClient", factory)

    return install


def _image(directory: Path, name: str = "photo.png") -> Path:
    path = directory / name
    Image.new("RGB", (32, 32), "red").save(path)
    return path


def _invoke(args: list[str]):
    if "--backend" not in args:
        args = ["--backend", "ollama", *args]
    runner = CliRunner()
    return runner.invoke(cli_module.cli, args, catch_exceptions=False)


def test_generate_single_image(tmp_path, install_transport):
    unloads: list[httpx.Request] = []
    install_transport(_transport(unloads=unloads))
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--no-preview"])
    assert result.exit_code == 0, result.output
    assert output.read_text(encoding="utf-8") == SVG + "\n"
    assert "SVG saved" in result.output
    assert output.stat().st_size > 0
    assert len(unloads) == 1
    assert json.loads(unloads[0].content) == {"model": MODEL, "keep_alive": 0}


def test_generate_json_output_and_model_resolution(tmp_path, install_transport):
    calls: list[httpx.Request] = []
    install_transport(_transport(calls=calls))
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke(
        [
            str(image),
            "-o",
            str(output),
            "--host",
            HOST,
            "--model",
            "unlimited-svg",
            "--json",
        ]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert list(payload) == ["results"]
    item = payload["results"][0]
    assert item["status"] == "ok"
    assert item["output"] == str(output)
    assert item["svg"]["valid"] is True
    assert item["svg"]["width"] == "64"
    assert item["svg"]["height"] == "64"
    assert item["svg"]["viewbox"] == "0 0 64 64"
    assert item["svg"]["paths"] == 1
    assert item["tokens"] == {"generated": 3, "prompt": 100, "tokens_per_second": 5.0}
    assert item["timings"]["generate_s"] == 0.6
    request_payload = json.loads(calls[0].content)
    assert request_payload["model"] == MODEL


def test_nonsquare_input_is_cropped_to_original_aspect(tmp_path, install_transport):
    install_transport(_transport())
    image = tmp_path / "wide.png"
    Image.new("RGB", (32, 16), "red").save(image)
    output = tmp_path / "wide.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--json"])
    assert result.exit_code == 0, result.output
    item = json.loads(result.output)["results"][0]
    assert item["svg"]["width"] == "64"
    assert item["svg"]["height"] == "32"
    assert item["svg"]["viewbox"] == "0 16 64 32"
    assert 'viewBox="0 16 64 32"' in output.read_text(encoding="utf-8")


def test_verify_reports_similarity_in_json(tmp_path, install_transport):
    install_transport(_transport())
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--json", "--verify"])
    assert result.exit_code == 0, result.output
    item = json.loads(result.output)["results"][0]
    assert item["similarity"] is not None
    assert 0.0 <= item["similarity"] <= 1.0
    assert item["similarity"] > 0.9


def test_generate_quiet_prints_only_path(tmp_path, install_transport):
    install_transport(_transport())
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--quiet"])
    assert result.exit_code == 0
    assert result.stdout == str(output) + "\n"


def test_overwrite_requires_force_and_skips_generation(tmp_path, install_transport):
    calls: list[httpx.Request] = []
    install_transport(_transport(calls=calls))
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    output.write_text("existing")
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--no-preview"])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert calls == []
    assert output.read_text() == "existing"

    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--no-preview", "--force"])
    assert result.exit_code == 0
    assert output.read_text(encoding="utf-8") == SVG + "\n"
    # The default --best-of 2 runs the primary prompt and the newline variant.
    assert len(calls) == 2
    prompts = [json.loads(request.content or b"{}")["prompt"] for request in calls]
    assert prompts == [" SVG:", "\n SVG:"]


def test_batch_directory_outputs_and_summary(tmp_path, install_transport):
    unloads: list[httpx.Request] = []
    install_transport(_transport(unloads=unloads))
    source = tmp_path / "photos"
    source.mkdir()
    _image(source, "one.png")
    _image(source, "two.png")
    out_dir = tmp_path / "out"
    result = _invoke([str(source), "--out-dir", str(out_dir), "--host", HOST])
    assert result.exit_code == 0, result.output
    assert (out_dir / "one.svg").exists()
    assert (out_dir / "two.svg").exists()
    assert "[1/2]" in result.output
    assert "2 images" in result.output
    assert "2 ok" in result.output
    assert len(unloads) == 1


def test_invalid_svg_saved_with_warning_exit_one(tmp_path, install_transport):
    install_transport(_transport(svg="<svg><rect></svg>"))
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    item = payload["results"][0]
    assert item["status"] == "warning"
    assert "invalid XML" in item["error"]
    assert output.exists()


def test_png_export_creates_sibling(tmp_path, install_transport):
    install_transport(_transport())
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--png", "--no-preview"])
    assert result.exit_code == 0, result.output
    png = tmp_path / "out.png"
    assert png.exists()
    assert png.read_bytes().startswith(b"\x89PNG")


def test_model_missing_reports_available(tmp_path, install_transport):
    unloads: list[httpx.Request] = []
    install_transport(_transport(models=["other:latest"], unloads=unloads))
    image = _image(tmp_path)
    result = _invoke([str(image), "--host", HOST, "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert "not installed" in payload["error"]
    assert payload["results"] == []
    assert unloads == []


def test_connection_failure_reports_error(tmp_path, install_transport):
    install_transport(_transport(failure=httpx.ConnectError("refused")))
    image = _image(tmp_path)
    result = _invoke([str(image), "--host", HOST, "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert "Cannot reach Ollama" in payload["error"]


def test_list_models_marks_default(install_transport):
    install_transport(_transport())
    result = _invoke(["--list-models", "--host", HOST])
    assert result.exit_code == 0, result.output
    assert MODEL in result.output
    assert "★" in result.output
    assert "vision" in result.output


def test_check_success_and_missing_model(install_transport):
    install_transport(_transport())
    result = _invoke(["--check", "--host", HOST])
    assert result.exit_code == 0, result.output
    assert "Ollama server reachable" in result.output
    assert MODEL in result.output

    install_transport(_transport(models=["other:latest"]))
    result = _invoke(["--check", "--host", HOST])
    assert result.exit_code == 1
    assert "not installed" in result.output


def test_check_server_unreachable(install_transport):
    install_transport(_transport(failure=httpx.ConnectError("refused")))
    result = _invoke(["--check", "--host", HOST])
    assert result.exit_code == 1
    assert "Cannot reach Ollama" in result.output


def test_interrupt_still_unloads_model(tmp_path, install_transport, monkeypatch):
    unloads: list[httpx.Request] = []
    install_transport(_transport(unloads=unloads))
    image = _image(tmp_path)

    def interrupt(*args, **kwargs):
        raise cli_module.GenerationInterrupted(None)

    monkeypatch.setattr(cli_module, "generate_image", interrupt)
    result = _invoke([str(image), "--host", HOST, "--no-preview"])
    assert result.exit_code == 130
    assert len(unloads) == 1
    assert json.loads(unloads[0].content) == {"model": MODEL, "keep_alive": 0}


def test_actions_reject_inputs_and_missing_args_shows_help(tmp_path, install_transport):
    install_transport(_transport())
    image = _image(tmp_path)
    result = _invoke([str(image), "--check", "--host", HOST])
    assert result.exit_code != 0
    assert "cannot be combined" in result.output

    result = _invoke([])
    assert result.exit_code == 2
    assert "Usage: image-to-svg" in result.output


def test_default_prompt_and_max_tokens_match_upstream(tmp_path, install_transport):
    calls: list[httpx.Request] = []
    install_transport(_transport(calls=calls))
    image = _image(tmp_path)
    output = tmp_path / "out.svg"
    result = _invoke([str(image), "-o", str(output), "--host", HOST, "--no-preview"])
    assert result.exit_code == 0, result.output
    payload = json.loads(calls[0].content)
    assert payload["prompt"] == " SVG:"
    assert payload["options"]["num_predict"] == 30000
