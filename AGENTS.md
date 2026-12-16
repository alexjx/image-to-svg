# image-to-svg

CLI that turns images into SVG drawings using the Unlimited-SVG vision model served by
Ollama. GitHub: https://github.com/alexjx/image-to-svg.

## Commands

- Sync deps: `uv sync`
- Run CLI: `uv run image-to-svg <image>` (see README for options)
- Tests: `uv run pytest` (includes a live generation test in `tests/test_real_model.py`
  when the default Ollama model is reachable; otherwise it skips)
- Lint: `uv run ruff check .`
- Live check against the local server: `uv run image-to-svg --check`

## Layout

- `src/image_to_svg/cli.py`: Click options, actions (`--check`, `--list-models`), batch loop,
  JSON/quiet output, exit codes.
- `pipeline.py`: one-image flow (load → stream → semantic validation → save → always
  render-check when rasterization is available), optional `--verify` similarity, interruption.
- `ollama.py`: streaming `/api/generate` client, model resolution, stats parsing.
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

Default model tag `unlimited-svg:q8_0` is an Unlimited-SVG GGUF plus mmproj vision projector
served by Ollama at `http://localhost:11434` (override via `OLLAMA_HOST` or `--host`;
override the tag via `IMAGE_TO_SVG_MODEL` or `--model`).

## Conventions

- Python tooling via `uv` only; no bare `python`/`pip`.
- Keep host-specific paths and model tags configurable; defaults live in `ollama.py`/`cli.py`.
- UI output stays on Rich Console; tests run non-TTY (live dashboard and auto preview off).
- `cli.py` unloads the model via `keep_alive: 0` in a `finally` after every run; keep that contract.
