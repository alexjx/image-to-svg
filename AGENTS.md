# image-to-svg

CLI that turns images into SVG drawings using the Unlimited-SVG vision model through
`llama-mtmd-cli` (default), with an optional Ollama backend. GitHub:
https://github.com/alexjx/image-to-svg.

## Commands

- Sync deps: `uv sync`
- Run CLI: `uv run image-to-svg <image>` (see README for options)
- Tests: `uv run pytest` (includes a live Ollama generation test in
  `tests/test_real_model.py` when the default Ollama model is reachable; otherwise it skips)
- Lint: `uv run ruff check .`
- Live check against the local server: `uv run image-to-svg --check`

## Layout

- `src/image_to_svg/cli.py`: Click options, actions (`--check`, `--list-models`), batch loop,
  JSON/quiet output, exit codes.
- `pipeline.py`: one-image flow (load → stream → semantic validation → save → always
  render-check when rasterization is available), `--best-of` prompt-variant reranking by
  rendered similarity, optional `--verify` similarity, interruption.
- `llamacpp.py`: streaming subprocess wrapper around `llama-mtmd-cli` (default backend),
  temp image handling, path resolution, command flags.
- `ollama.py`: optional streaming `/api/generate` client, model resolution, stats parsing.
- `svgdoc.py`: SVG extraction/validation, cropping padding bars via root viewBox/width/height (`crop_to_content`), and atomic writes.
- `raster.py`: cairosvg PNG rendering/render validation, PNG byte reuse, truecolor
  half-block ANSI preview, and render-vs-input similarity metric.
- `validation.py`: semantic SVG checks (path data, geometry, transforms, references,
  duplicate IDs, unsafe/external content, drawable elements) returning issue strings.
- `images.py`: Pillow loading, EXIF normalization, alpha flatten to white, 2048x2048 gray-padded square canvas (upstream base_size/image_size=2048, crop_mode=False), and content box fractions.
- `planning.py`: input expansion, output path planning, overwrite validation.
- `ui.py`: Rich live dashboard, final panels, batch lines, model table.
- `models.py`: dataclasses shared across layers.

## Local model

Default backend runs the repo-local `llama-cpp/bin/llama-mtmd-cli` built from the
patched llama.cpp fork (the `llama-cpp/` build directory is gitignored and not
committed), with model paths under `~/.cache/llama-models/Unlimited-SVG/` (override via
`IMAGE_TO_SVG_LLAMA_CLI`, `IMAGE_TO_SVG_MODEL_PATH`, `IMAGE_TO_SVG_MMPROJ_PATH`, or
`--llama-cli`, `--model-path`, `--mmproj-path`). The llama.cpp source must carry the
Unlimited-SVG 2048 no-tiling preprocessing patch. The vision encoder runs on CPU by default (`--no-mmproj-offload`);
`--mmproj-offload` needs ~19 GiB free VRAM. The default `--best-of 2` runs both the
upstream prompt and a newline-after-image variant and keeps the valid render closest to
the input; `--best-of 1` disables the extra pass.

`--backend ollama` restores the original Ollama path: model tag `unlimited-svg:q8_0` at
`http://localhost:11434` (override via `OLLAMA_HOST`/`--host` and
`IMAGE_TO_SVG_MODEL`/`--model`).

## Conventions

- Python tooling via `uv` only; no bare `python`/`pip`.
- Keep host-specific paths and model tags configurable; defaults live in
  `llamacpp.py`, `ollama.py`, and `cli.py`.
- UI output stays on Rich Console; tests run non-TTY (live dashboard and auto preview off).
- With `--backend ollama`, `cli.py` unloads the model via `keep_alive: 0` in a `finally`
  after every run; keep that contract. The default llama.cpp backend is a one-shot
  subprocess per generation candidate.
