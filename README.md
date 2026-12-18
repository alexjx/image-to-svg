# image-to-svg

Draw an image as SVG with the Unlimited-SVG vision model through the `llama-mtmd-cli`
binary from our patched [llama.cpp fork](https://github.com/alexjx/llama.cpp/tree/unlimited-svg-2048)
(the default), with an optional Ollama backend.

Point it at a photo or illustration and it streams the generated SVG live to your
terminal, validates it structurally and by rendering, saves the file, and can show an
inline preview and export a PNG. Each llama.cpp generation is a one-shot subprocess, so
model memory is released as soon as it exits; the Ollama backend keeps the original
`keep_alive: 0` unload contract.

## Setup

Install the CLI dependencies once:

```bash
git clone https://github.com/alexjx/image-to-svg.git
cd image-to-svg
uv sync
```

For the default llama.cpp backend you need:

- a local `llama-mtmd-cli` executable built from the patched llama.cpp fork
  (gitignored at `./llama-cpp/bin/llama-mtmd-cli`; the fork lives at
  [alexjx/llama.cpp — `unlimited-svg-2048`](https://github.com/alexjx/llama.cpp/tree/unlimited-svg-2048)).
  Upstream stock llama.cpp hardcodes a 1024 global view plus 640px tiles for
  DeepSeek-OCR, which degrades text fidelity for Unlimited-SVG. Our fork carries the
  required fixes:
  1. 2048×2048 single global view with tiling disabled;
  2. prompt alignment removing the implicit newline after image tokens;
  3. Unlimited-SVG tokenizer mapping for HF → GGUF conversion.

  Clone the fork branch, build the static CLI out-of-tree, and copy only the executable
  into the gitignored `./llama-cpp/bin/` directory (the full build tree is not kept in
  this repository):

  ```bash
  git clone -b unlimited-svg-2048 https://github.com/alexjx/llama.cpp.git ../llama.cpp
  cmake -S ../llama.cpp -B ../llama.cpp/build-static \
    -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build ../llama.cpp/build-static --target llama-mtmd-cli -j
  mkdir -p llama-cpp/bin
  cp ../llama.cpp/build-static/bin/llama-mtmd-cli llama-cpp/bin/
  ```

  Only `./llama-cpp/bin/llama-mtmd-cli` is needed at runtime; it is ignored by git and
  never committed. For a CPU-only build, omit `-DGGML_CUDA=ON`.
- the Q8_0 language model and vision projector GGUF files from
  [markldn/Unlimited-SVG-GGUF](https://huggingface.co/markldn/Unlimited-SVG-GGUF) or the
  `baidu/Unlimited-SVG` conversion.

Defaults are `~/.cache/llama-models/Unlimited-SVG/Unlimited-SVG-Q8_0.gguf` and
`~/.cache/llama-models/Unlimited-SVG/mmproj-Unlimited-SVG-F16.gguf`; override them with
`--model-path`, `--mmproj-path`, or the `IMAGE_TO_SVG_MODEL_PATH` /
`IMAGE_TO_SVG_MMPROJ_PATH` environment variables. Override the binary with `--llama-cli`
or `IMAGE_TO_SVG_LLAMA_CLI` (default: `./llama-cpp/bin/llama-mtmd-cli` under the repo;
no globally installed fork binary is used).

The vision encoder needs about 19 GiB of GPU memory at the model's native 2048 global
view, so it runs on CPU by default (`--no-mmproj-offload`). Pass `--mmproj-offload` if
you have enough free VRAM; `--llama-threads` and `--gpu-layers` tune llama.cpp.

By default the CLI runs `--best-of 2`: it generates the primary prompt (`" SVG:"`) and a
newline-after-image variant (`"\n SVG:"`), then keeps the valid SVG whose render is
closest to the prepared input. The two variants fail differently on fine letterforms, so
reranking by rendered similarity noticeably improves text and geometry fidelity at the
cost of one extra generation (about 2x wall time). Pass `--best-of 1` for a single pass.

The original Ollama backend is still available with `--backend ollama`; it needs a
running Ollama server and the model imported as `unlimited-svg:q8_0` (override via
`--model` / `IMAGE_TO_SVG_MODEL`, `--host` / `OLLAMA_HOST`).

Verify the setup:

```bash
uv run image-to-svg --check
```

`--check` verifies the configured llama.cpp CLI and model files (or the Ollama server and
model with `--backend ollama`) plus SVG rasterization (needed for previews and `--png`).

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

- the model, backend/binary, image, and prompt in the header
- a step trail: `encode › generate › validate › render` with the current step marked
- the active phase, elapsed time, generated token count, live tokens/sec, and a
  recent-speed sparkline
- the last lines of the streaming SVG output

When it finishes, a summary panel shows the output path, SVG dimensions, element/path
count, byte size, XML validity, token and timing stats (`first token`, `prefill`,
`generate`, `model load`, `done_reason`), any PNG path, and — with `--verify` — a
similarity score against the prepared input. Validation issues are shown in the panel.
With the llama.cpp backend, token counts and timing breakdowns are estimated from the
streamed stdout chunks and wall time; Ollama reports exact server stats.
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
  `<name>.partial.svg` and exits with code `130`.
- **Memory cleanup**: each llama.cpp generation candidate runs as a one-shot subprocess
  and exits when generation finishes, releasing its CPU/GPU memory. With `--backend ollama`, the CLI asks
  Ollama to unload the model immediately (`keep_alive: 0`) after generation (success,
  warning, error, or interrupt); in batch mode the model stays loaded for the batch and is
  unloaded once at the end.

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
| `--backend {llamacpp,ollama}` | Generation backend (default `llamacpp`) |
| `--llama-cli PATH` | Path to `llama-mtmd-cli` (default `$IMAGE_TO_SVG_LLAMA_CLI` or `<repo>/llama-cpp/bin/llama-mtmd-cli`) |
| `--model-path PATH` | Path to the Unlimited-SVG GGUF (default `$IMAGE_TO_SVG_MODEL_PATH` or `~/.cache/llama-models/Unlimited-SVG/Unlimited-SVG-Q8_0.gguf`) |
| `--mmproj-path PATH` | Path to the vision projector GGUF (default `$IMAGE_TO_SVG_MMPROJ_PATH` or `~/.cache/llama-models/Unlimited-SVG/mmproj-Unlimited-SVG-F16.gguf`) |
| `--llama-threads N` | CPU threads for llama.cpp (default: all CPU cores) |
| `--mmproj-offload / --no-mmproj-offload` | Run the vision encoder on GPU (needs ~19 GiB free VRAM; default off) |
| `--gpu-layers N` | Number of llama.cpp model layers to offload (`-ngl`) |
| `-m, --model TAG` | Ollama model tag (only with `--backend ollama`; default `$IMAGE_TO_SVG_MODEL` or `unlimited-svg:q8_0`) |
| `--host URL` | Ollama server URL (default `$OLLAMA_HOST` or `http://localhost:11434`; `--backend ollama` only) |
| `-p, --prompt TEXT` | Prompt sent with the image (default `" SVG:"`; the leading space matches upstream after the image token) |
| `-n, --max-tokens N` | Maximum tokens to generate (default `30000`, matching upstream) |
| `--temperature FLOAT` | Sampling temperature (default `0.0`; upstream recommends 0–0.3 for text/diagrams and 0.5–0.8 for photos) |
| `--seed INT` | Sampling seed for reproducible output |
| `--best-of N` | Generate 1 or 2 prompt variants and keep the closest render (default `2`; use `1` for a single pass) |
| `--num-ctx N` | Context window size (default `32768`) |
| `--png` | Also export a sibling `.png` |
| `--preview / --no-preview` | Show/hide the inline terminal preview (auto: single image in a terminal) |
| `--preview-width N` | Preview width in terminal columns (default `48`) |
| `--verify` | Report render similarity against the prepared input image |
| `-f, --force` | Overwrite existing output files |
| `-q, --quiet` | Print only output paths on stdout; errors go to stderr |
| `--json` | Print machine-readable JSON results on stdout |
| `--list-models` | List the configured llama.cpp model files, or Ollama models with `--backend ollama` |
| `--check` | Verify the configured backend/model files and rasterization backend, then exit |
| `--version` | Show the version |

Environment variables: `IMAGE_TO_SVG_LLAMA_CLI`, `IMAGE_TO_SVG_MODEL_PATH`,
`IMAGE_TO_SVG_MMPROJ_PATH` configure the llama.cpp backend; `OLLAMA_HOST` and
`IMAGE_TO_SVG_MODEL` configure the Ollama backend.

## JSON output

`--json` prints one object with a `results` list. Each result contains:

- `image`, `output`, `png`, `status` (`ok`, `warning`, or `error`), `error`, `notes`,
  `similarity` (0–1 float when `--verify` ran, otherwise `null`)
- `svg`: `valid`, `width`, `height`, `viewbox`, `elements`, `paths`, `bytes` (or `null`)
- `tokens`: `generated`, `prompt`, `tokens_per_second` (or `null`)
- `timings`: `elapsed_s`, `first_token_s`, `prefill_s`, `generate_s`, `load_s`,
  `total_server_s`, `done_reason`

If preflight fails (missing llama.cpp CLI/model files, or unreachable Ollama server /
missing model), the output is `{"error": "...", "results": []}` with exit code `1`.

## Troubleshooting

- **`llama.cpp CLI not found`** — pass `--llama-cli PATH` or set
  `IMAGE_TO_SVG_LLAMA_CLI`, and run `--check` to verify.
- **`Model file not found` / `mmproj file not found`** — pass `--model-path` /
  `--mmproj-path` or set the corresponding environment variables.
- **`cudaMalloc failed: out of memory` with `--mmproj-offload`** — the 2048 vision graph
  needs ~19 GiB of free VRAM. Drop `--mmproj-offload` (CPU vision default) or free GPU
  memory.
- **Text or fine detail looks wrong** — stock llama.cpp preprocesses DeepSeek-OCR as a
  1024 global view plus 640px tiles, while Unlimited-SVG was trained on one 2048 global
  view. Use a patched llama.cpp build with 2048 no-tiling preprocessing and the prompt
  fix that removes the spurious newline after image tokens (the default `llama.cpp`
  branch workflow). Keep `--best-of 2` enabled so the two prompt variants are reranked
  against the input, or with Ollama try several low-temperature seeds
  (`--temperature 0.2 --seed N`). The model itself is only ~0.5B active parameters and
  can still misspell stylized letterforms; reranking cannot invent text the model never
  drew.
- **`Cannot reach Ollama at ...`** — Ollama backend only: start the server or point
  `--host` at the right URL.
- **`Model '...' is not installed`** — Ollama backend only: run `--list-models --backend
  ollama` to see installed tags and pass `--model TAG`.
- **`SVG rasterization unavailable`** — previews and `--png` are skipped; generation and
  SVG saving still work. Rasterization needs `cairosvg` (and system cairo) available in
  the environment.
- **`Output already exists`** — choose another path or pass `--force`.
- **`done_reason: length`** — generation hit `--max-tokens`; raise `-n` if the SVG looks
  cut off.
