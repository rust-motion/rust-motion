<p align="center">
  <b>English</b> | <a href="README.ko.md">한국어</a> | <a href="README.ja.md">日本語</a> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg" />
    <img src="./assets/logo.svg" alt="Rust Motion" width="560" />
  </picture>
</p>

<p align="center">
  <b>Write video as code and render it without a browser.<br />
  A deterministic video and graphics engine in Rust, built for people and coding agents.</b>
</p>

<p align="center">
  <a href="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml"><img src="https://github.com/rust-motion/rust-motion/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-4ec9b0?style=flat-square" alt="License" /></a>
  <a href="docs/specifications/stability.md"><img src="https://img.shields.io/badge/API-SemVer%202.x-22c55e?style=flat-square" alt="SemVer 2.x" /></a>
</p>

<p align="center">
  <img src="./assets/showcase.gif" alt="Rust Motion showcase: the logo and title spring in, a code card plots spring(frame, fps) while a square follows the value, and a timeline playhead runs underneath" width="720" />
  <br />
  <sub>One Rhai script, <a href="./examples/showcase.rhai"><code>examples/showcase.rhai</code></a>, 1080p60 ·
  <a href="./assets/showcase.mp4">MP4</a> · <a href="./scripts/make-showcase.sh">how it is generated</a></sub>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#built-for-agents">For agents</a> ·
  <a href="#gpu-rendering">GPU</a> ·
  <a href="#3d-preview">3D (preview)</a> ·
  <a href="#status">Status</a> ·
  <a href="#documentation">Docs</a>
</p>

---

## What it is

Rust Motion turns a function of a frame number into video. Each frame is a typed scene graph that is rasterized natively and encoded by a built-in encoder: no Chromium, no Node.js, no external media program.

- **Deterministic.** The CPU rasterizer is the reference. The same frame index gives the same pixels, whether frames are rendered in order, in reverse or at random.
- **Fast to run.** One native process, frames rasterized in parallel, an optional [GPU backend](#gpu-rendering) and hardware encoders.
- **One engine, several front ends.** Rhai scripts, Rust, Python, WebAssembly and JSON projects all produce the same scene graph.
- **Agent-friendly.** Machine-readable output, stable exit codes, live editing over MCP and a skill that teaches a coding agent to use the tool.
- **Batteries included.** Springs and easing, transitions, shapes and SVG paths, text layout, captions, audio mixing, charts, noise and color tools.

---

## Install

> **The latest release is 1.3.0, and this page describes `main`, which will be released as 2.0.0.** For everything below, build from source: `cargo install --locked --git https://github.com/rust-motion/rust-motion rust-motion-cli`

```bash
# Prebuilt binary (installs to ~/.local/bin; set RUST_MOTION_INSTALL_DIR to change)
curl -fsSL https://raw.githubusercontent.com/rust-motion/rust-motion/main/scripts/install.sh | bash

# From crates.io
cargo install --locked rust-motion-cli

# Homebrew (macOS, Linux x86-64)
brew install rust-motion/tap/rust-motion

# Python 3.10-3.13
pip install rust-motion
```

Run `rust-motion doctor` to check the machine, including its GPU. Rust libraries depend on the workspace crates they need, for example `rust-motion-composition` and `rust-motion-rasterizer`.

---

## Quick start

Render a composition from the built-in registry. This needs no other files:

```bash
rust-motion render --composition HelloWorld --output video.mp4
rust-motion list-compositions
```

Or download the Rhai example and its JSON props, and render them:

```bash
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello.rhai
curl -fsSLO https://raw.githubusercontent.com/rust-motion/rust-motion/main/examples/hello-props.json
rust-motion render \
  --script hello.rhai \
  --props hello-props.json \
  --output hello.mp4 \
  --width 1280 --height 720 --fps 30 --duration 90
```

See the [Quickstart guide](docs/user-guide/quickstart.md) and the [Hello World tutorial](docs/user-guide/hello-world.md) for a walkthrough, and the [CLI reference](docs/user-guide/cli.md) for every flag.

---

## Write a video

A script is a function of the frame that returns a scene. This is `examples/hello.rhai`:

```rhai
fn render(ctx, props) {
    let output = scene();
    let width = ctx.width.to_float();
    let height = ctx.height.to_float();

    output.rect(0.0, 0.0, width, height, props.background);

    let content = scene();
    let x = interpolate(
        ctx.frame.to_float(),
        0.0,
        (ctx.duration - 1).to_float(),
        -120.0,
        width * 0.12
    );
    content.circle(width * 0.5, height * 0.5, 96.0, props.accent);
    content.text_bold(x, height * 0.48, props.title, 56.0, "#ffffff");
    content.text(x, height * 0.58, props.subtitle, 24.0, "#9ee7ff");

    output.group(content, 0.0, 0.0, 1.0, ctx.progress * 4.0, 1.0);
    output
}
```

| Front end | Use it for | Guide |
|---|---|---|
| Rhai | Templates without a compile step, sandboxed | [Script reference](docs/user-guide/rhai.md) |
| Rust | Type-safe compositions, sequencing, Flexbox and Grid layout | [Hello World](docs/user-guide/hello-world.md) |
| Python | Rendering from Python programs and notebooks | [Python guide](docs/user-guide/python.md) |
| JSON project | A timeline of tracks and clips that tools can edit | [Project format](docs/specifications/project-format.md) |
| WebAssembly | An in-browser player and scrubber | [`rust-motion-wasm`](crates/wasm/README.md) |

```python
import rust_motion

rust_motion.render_script("hello.rhai", "output.mp4",
                          props={"title": "Hello", "subtitle": "From Python",
                                 "background": "#0f172a", "accent": "#6c63ff55"},
                          width=1920, height=1080, fps=30.0, duration=90)
```

Output is H.264 MP4 with AAC audio, animated GIF, lossless RMLC, or PNG, JPEG and WebP stills; H.264 and HEVC MP4 files can be used as input. See [codec and container support](docs/user-guide/media-support.md) for the exact limits.

---

## Built for agents

```bash
rust-motion skill install                 # (preview) teaches your coding agent the workflow
rust-motion validate --script video.rhai  # finds errors before a render
rust-motion --json doctor                 # machine-readable output
```

- **Live editing over MCP (preview).** `rust-motion mcp --project video.rust_motion.json` lets an agent edit a project while you watch it in the browser, and edit it yourself at the same time. With Claude Code: `claude mcp add rust-motion -- rust-motion mcp --project /absolute/path/video.rust_motion.json --open`. See [the MCP guide](docs/user-guide/cli.md#313-mcp).
- **Studio (preview).** `rust-motion studio --project video.rust_motion.json` serves the same editor over HTTP and WebSocket, without an agent.
- **Predictable.** [Stable exit codes](docs/user-guide/cli.md#1-exit-code-contract), JSON results with warnings, and a sandbox for the files a script may read (`--sandbox-root`).

---

## GPU rendering

The `wgpu` backend is **production ready**. It runs on Metal, Vulkan and Direct3D 12, is built into the CLI by default, and is covered by the 2.x stability policy.

```bash
rust-motion render --composition HelloWorld --backend gpu -o video.mp4   # or: auto
```

| `--backend` | What it does |
|---|---|
| `native` (default) | The CPU reference renderer |
| `auto` | The GPU if a hardware adapter works, otherwise the CPU, and says why |
| `gpu` | The GPU; fails instead of silently using another renderer when there is no adapter |

What to know before relying on it:

- GPU output matches the CPU reference within the [conformance tolerances](docs/architecture/backends.md), not byte for byte.
- Content the GPU path does not implement is drawn on the CPU and counted in the result; `--strict-gpu` makes that an error.
- Verified on Apple Silicon and NVIDIA hardware. AMD and Intel GPUs are not verified.
- The GPU is not always faster. On an Apple M4 Pro, from 1080p to 8K, it rendered 1.2 to 4.3 times as many frames per second as the CPU for vector, effect, noise and 3D scenes, while text-only and image-only scenes were faster on the CPU (rendering only, without encoding: [measurements](docs/performance/benchmarks.md#hardware-measurement-apple-m4-pro-2026-12-28)).

`shader()` nodes run your WGSL, which only the GPU can do:

<p align="center">
  <img src="./assets/luna-moth-collage.jpg" alt="Collage of a luna moth with eyes on its wings above a stone arch, between a scalloped sky and a flower meadow" width="360" />
  <br />
  <sub><a href="examples/luna-moth-collage.rhai"><code>examples/luna-moth-collage.rhai</code></a>: one script with WGSL shaders, no image files</sub>
</p>

---

## 3D (preview)

3D is a **preview**: it ships in the CLI and is documented, but its commands, document formats and APIs may change in any minor release.

| ![Rows of glossy inflated hearts](assets/3d-art/hearts.jpg) | ![Coils and ribbons of rolled paper](assets/3d-art/quill.jpg) | ![An iridescent jelly dome with a cherry](assets/3d-art/jelly.jpg) |
|---|---|---|
| ![Floating clear glass shapes](assets/3d-art/glass.jpg) | ![A cluster of glossy toy flowers and blocks](assets/3d-art/flower-cluster.jpg) | ![A small toy creature holding a lollipop](assets/3d-art/toy-creature.jpg) |

Everything in these pictures is generated from code: no model, texture, image or font file.

A scene document says what is in the picture and how the parts relate ("the cup rests on the table"); the engine works out positions and the camera. The document's `version` picks the renderer:

| | Version 1: scene documents | Version 2: path-traced documents |
|---|---|---|
| Renderer | CPU rasterizer, fast | CPU path tracer (reference), GPU and MetalRT backends |
| Output | PNG | PNG, frame sequences, MP4 |
| Live preview | `rust-motion studio --project scene.json` | |
| Guide | [Scene documents](docs/user-guide/scene3d-documents.md) | [Path-traced rendering](docs/user-guide/scene3d-render.md) |

```bash
# From a checkout of this repository
rust-motion scene3d render examples/scene3d/cup-table-lamp.json -o cup.png
rust-motion scene3d render examples/3d/hearts.json --tier preview -o hearts.png
rust-motion scene3d render --preset jelly --tier final -o jelly.png
rust-motion scene3d inspect examples/3d/hearts.json   # exposure, framing and focus as numbers
```

In a composition, the `Scene3D` viewport draws 3D geometry (primitives, extruded SVG paths, and meshes, including ones decoded from glTF) inside a 2D frame. It is part of the stable scene types and is drawn by both the CPU and the GPU backend: see [3D scene rendering](docs/user-guide/scene3d-rendering.md).

---

## Status

Rust Motion follows [SemVer 2.x](docs/specifications/stability.md).

| Level | What it covers |
|---|---|
| **Production** | `Scene` types, `SceneEmitter` and the temporal containers, the project format, the renderer API, the commands `render`, `render-project`, `validate`, `validate-project`, `inspect`, `doctor`, `probe`, `serve` and `list-compositions`, the CPU renderer, the `wgpu` GPU backend and the Python bindings |
| **Preview** | 3D: `rust-motion scene3d`, both scene document formats and the path tracer; live editing with `rust-motion studio` and `rust-motion mcp`; `rust-motion font` and `rust-motion skill` |
| **Experimental** | The browser worker backend, the Remotion bridge and `migrate`, `webcodecs-drift`, the native `metal` backend, the VEX vector IR, the editing tools of the `rust-motion-mcp` server |

---

## How it works

```text
 Rust · Rhai · Python · WebAssembly · JSON project
                       │  evaluate frame N
                       ▼
          Deterministic scene graph (Scene IR)
              ┌────────┴────────┐
              ▼                 ▼
      CPU rasterizer       GPU rasterizer
      tiny-skia + Rayon    wgpu
      (reference)          (production)
              └────────┬────────┘
                       ▼  ordered frames
   Built-in H.264 + MP4 · GIF · RMLC · PNG / JPEG / WebP
```

### Rust Motion and Remotion

Rust Motion is not a drop-in replacement for Remotion. The two make different trade-offs:

| | Remotion | Rust Motion |
|---|---|---|
| Rendering | Headless Chromium captures a React DOM | A scene graph rasterized natively |
| What you can draw | Anything a browser can | What the scene graph supports |
| Authoring | TSX | Rhai, Rust, Python, WebAssembly, JSON |
| Runtime | Node.js and Chromium | One native binary |
| Ecosystem | Large | Young and small |

Choose Remotion when you need arbitrary web content or the React ecosystem. Existing Remotion projects can run through the optional [compatibility bridge](docs/user-guide/remotion-compat.md) (`rust-motion remotion render src/index.ts --composition HelloWorld`), which uses the official Remotion renderer, needs Node.js and Chromium, and is subject to Remotion's licence.

---

## Workspace

| Package | Purpose |
|---|---|
| [`rust-motion-cli`](crates/cli) | The `rust-motion` binary and the Rhai runtime |
| [`rust-motion-composition`](crates/composition) | `SceneEmitter`, sequencing, time events, layout |
| [`rust-motion-rasterizer`](crates/rasterizer) | Scene IR, CPU and GPU rasterizers, filters, text |
| [`rust-motion-raytrace`](crates/raytrace) | Path tracer and version 2 3D documents (preview) |
| [`rust-motion-renderer`](crates/renderer) | Frame pipeline and encoding |
| [`rust-motion-animation`](crates/animation) | Interpolation, springs, easing, color transitions |
| [`rust-motion-typeface`](crates/typeface) | Typefaces drawn by code, without a font file |
| [`rust-motion-python`](crates/python) / [`wasm`](crates/wasm) | Python and WebAssembly front ends |

The [other crates](crates) cover codecs, media, captions, charts, shapes and color science. Every crate has micro-benchmarks; performance claims follow [these rules](docs/performance/benchmarks.md).

## Development

```bash
cargo xtask ci   # format, lint, tests, dependency checks and benchmark smoke run, as in CI
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

## Documentation

- [Documentation index](docs/README.md)
- [CLI and agent reference](docs/user-guide/cli.md), [AI-first rendering](docs/specifications/ai-first-rendering.md)
- [Backends](docs/architecture/backends.md), [hybrid rendering](docs/architecture/hybrid-rendering.md), [security](docs/architecture/security.md)
- [API stability](docs/specifications/stability.md), [Remotion migration](docs/user-guide/migration-1.0.md), [compatibility matrix](docs/specifications/compatibility-matrix.md)
- [Changelog](CHANGELOG.md)

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE](LICENSE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
