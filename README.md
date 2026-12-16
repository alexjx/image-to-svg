# image-to-svg

Draw an image as SVG with the Unlimited-SVG vision model running on Ollama.

Point it at a photo or illustration and it streams the generated SVG live to your
terminal, validates it structurally and by rendering, saves the file, and can show an
inline preview and export a PNG. The model is unloaded from Ollama memory at the end of
every run so the GPU/VRAM is released right away.

## Setup

You need `uv`, a running Ollama server, and the model imported as `unlimited-svg:q8_0`
(default; GGUF files and conversion notes:
[markldn/Unlimited-SVG-GGUF](https://huggingface.co/markldn/Unlimited-SVG-GGUF) — import the
Q8_0 language model together with its mmproj projector, or pass `--model` with a compatible
vision tag). To use a different server, pass `--host` or set `$OLLAMA_HOST`.

Install the CLI dependencies once, then verify everything is ready:

```bash
git clone https://github.com/alexjx/image-to-svg.git
cd image-to-svg
uv sync
uv run image-to-svg --check
```

`--check` reports whether the Ollama server is reachable, the model is installed with
vision support, and SVG rasterization (needed for previews and `--png`) is available.

## Quick start

```bash
# Draw an image -> writes photo.svg next to it, with a live dashboard and inline preview
uv run image-to-svg photo.png

# Pick the output file, also export a raster PNG
uv run image-to-svg photo.png -o out/photo.svg --png

# Batch a directory into an output directory
uv run image-to-svg photos/ --out-dir out

# Machine-readable result
uv run image-to-svg photo.png --json
```

## Input and output geometry

Unlimited-SVG runs as a **2048 × 2048 square, no-tiling** model (upstream
`base_size=image_size=2048`, `crop_mode=False`). Before upload, the CLI prepares every image
the way upstream inference does:

1. apply EXIF orientation,
2. composite transparent pixels onto white,
3. fit the longest edge to 2048 pixels,
4. center the image on a 2048 × 2048 gray (`#7f7f7f`) canvas, preserving aspect ratio.

The model then redraws that square canvas. To remove the extra padding bars, the CLI crops
the generated SVG to the input's content region by adjusting the root `width`, `height`, and
`viewBox`. The saved SVG, inline preview, and `--png` export therefore match the original
aspect ratio (for example, a 16:9 input becomes a 1024 × 576 SVG; a square input stays
1024 × 1024). The inner SVG drawing is not modified.

There is no upload-size option: the input pipeline is fixed to the canonical 2048 × 2048
square preparation the model was trained and evaluated with.

## What you see

While generating, the terminal shows a live dashboard with:

- the model, server, image, and prompt in the header
- a step trail: `encode › generate › validate › render` with the current step marked
- the active phase, elapsed time, generated token count, live tokens/sec, and a
  recent-speed sparkline
- the last lines of the streaming SVG output

When it finishes, a summary panel shows the output path, SVG dimensions, element/path
count, byte size, XML validity, token and timing stats (`first token`, `prefill`,
`generate`, `model load`, `done_reason`), any PNG path, and — with `--verify` — a
similarity score against the prepared input. Validation issues are shown in the panel.
For a single image in an interactive terminal, an inline truecolor preview of the rendered
SVG is printed below it.

Batch runs print a compact line per image and a final summary (`N images · ok · tokens ·
elapsed`). `--preview` forces previews for batch runs; `--no-preview` disables them.

## Output behaviour

- **Naming**: by default the SVG is written next to the input with a `.svg` suffix. Use
  `-o FILE` for one image or `--out-dir DIR` for batches. If `-o` points at an existing
  directory, files are placed inside it using each image's name.
- **Existing files**: outputs are never overwritten unless you pass `--force`. PNG export
  never overwrites an input image.
- **Validation**: model output is stripped down to its `<svg> ... </svg>` element
  (markdown fences and extra prose removed), then checked for:
  - well-formed XML with an `<svg>` root and parseable root `width`/`height`/`viewBox`;
  - valid path `d` data, polygon/polyline `points`, and `transform` syntax;
  - finite geometry values and coordinates;
  - local `url(#...)` / `href="#..."` references that resolve to existing IDs, duplicate
    IDs, and external resource references;
  - unsafe content such as `<script>`, `<foreignObject>`, event-handler attributes, and
    `javascript:` links;
  - at least one drawable element.
  When SVG rasterization (cairosvg) is available, the final SVG is **always rendered once**
  to verify it rasterizes, even with `--no-preview` and no `--png`. Any validation or render
  failure is reported as a warning with exit code `1`; the SVG file is still saved.
- **Similarity report**: `--verify` compares the rendered final SVG with the prepared input
  image and reports a 0–100% similarity score (summary row `Match`, JSON `similarity`).
  It is skipped with a note when rasterization is unavailable or the SVG could not be
  rendered.
- **PNG export**: `--png` rasterizes the SVG to a sibling `.png` next to the output SVG.
- **Input preparation**: all formats, transparent images, and EXIF-rotated photos are
  normalized to the canonical 2048 × 2048 gray-padded square described above. Output SVGs
  are cropped back to the input's aspect ratio.
- **Interrupting**: Ctrl-C during generation saves the tokens received so far to
  `<name>.partial.svg` and exits with code `130`. The model is still unloaded.
- **Unloading**: after generation (success, warning, error, or interrupt), the CLI asks
  Ollama to unload the model immediately (`keep_alive: 0`) so it stops occupying memory.
  In batch mode the model stays loaded for the batch and is unloaded once at the end.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | All requested SVGs were saved and valid |
| `1` | Any error or warning (failed generation, invalid SVG, preflight failure, existing output without `--force`) |
| `130` | Interrupted with Ctrl-C |

## Options

```bash
uv run image-to-svg --help
```

| Option | Description |
|---|---|
| `-o, --out PATH` | Output SVG file, or an existing directory for a single image |
| `--out-dir DIR` | Directory for generated SVGs (created if missing); use for batches |
| `-m, --model TAG` | Ollama model tag (default `$IMAGE_TO_SVG_MODEL` or `unlimited-svg:q8_0`) |
| `--host URL` | Ollama server URL (default `$OLLAMA_HOST` or `http://localhost:11434`) |
| `-p, --prompt TEXT` | Prompt sent with the image (default `SVG:`) |
| `-n, --max-tokens N` | Maximum tokens to generate (default `8192`) |
| `--temperature FLOAT` | Sampling temperature (default `0.0`) |
| `--seed INT` | Sampling seed for reproducible output |
| `--num-ctx N` | Context window size (default `32768`) |
| `--png` | Also export a sibling `.png` |
| `--preview / --no-preview` | Show/hide the inline terminal preview (auto: single image in a terminal) |
| `--preview-width N` | Preview width in terminal columns (default `48`) |
| `--verify` | Report render similarity against the prepared input image |
| `-f, --force` | Overwrite existing output files |
| `-q, --quiet` | Print only output paths on stdout; errors go to stderr |
| `--json` | Print machine-readable JSON results on stdout |
| `--list-models` | List models installed on the Ollama server |
| `--check` | Verify server, model, and rasterization backend, then exit |
| `--version` | Show the version |

Environment variables: `OLLAMA_HOST` sets the default server URL; `IMAGE_TO_SVG_MODEL`
sets the default model tag.

## JSON output

`--json` prints one object with a `results` list. Each result contains:

- `image`, `output`, `png`, `status` (`ok`, `warning`, or `error`), `error`, `notes`,
  `similarity` (0–1 float when `--verify` ran, otherwise `null`)
- `svg`: `valid`, `width`, `height`, `viewbox`, `elements`, `paths`, `bytes` (or `null`)
- `tokens`: `generated`, `prompt`, `tokens_per_second` (or `null`)
- `timings`: `elapsed_s`, `first_token_s`, `prefill_s`, `generate_s`, `load_s`,
  `total_server_s`, `done_reason`

If preflight fails (server unreachable, model not installed), the output is
`{"error": "...", "results": []}` with exit code `1`.

## Troubleshooting

- **`Cannot reach Ollama at ...`** — start the Ollama server or point `--host` at the right
  URL.
- **`Model '...' is not installed`** — run `--list-models` to see installed tags and pass
  `--model TAG`, or import the model under the expected tag.
- **`SVG rasterization unavailable`** — previews and `--png` are skipped; generation and
  SVG saving still work. Rasterization needs `cairosvg` (and system cairo) available in
  the environment.
- **`Output already exists`** — choose another path or pass `--force`.
- **`done_reason: length`** — generation hit `--max-tokens`; raise `-n` if the SVG looks
  cut off.
