# 3D path-traced rendering (`scene3d`)

> **Preview.** Commands, document formats and APIs on this page may change in any minor release
> ([stability policy](../specifications/stability.md#22-preview-capabilities)).

Rust Motion renders 3D in two paths inside the `rust-motion-raytrace` crate:

- **CPU reference path tracer** — `hearts` and `quill` artworks and version 2 scene documents
  (the M1 slice of the [design note](../superpowers/specs/2026-12-25-agent-first-3d-design.md)).
  Documents say what is in the picture and how the parts relate; the engine resolves positions,
  spacing, lighting, camera and grading.
- **GPU SDF path tracers** (`--features gpu`) — `jelly`, `glass`, `cluster` (flower cluster) and
  `creature` (toy creature), ported from the standalone prototypes in
  [`examples/3d-art`](../../examples/3d-art). They are fixed procedural scenes for now, traced by
  wgpu compute shaders with CPU post-processing (bloom, glints, tone map, dither, optional
  denoiser).

All six README artworks can now be rendered by the engine. Everything is generated from code:
the engine needs no image, texture, mesh or font file.

## Cycles-aligned transport, denoising and inspection

The engine now closes several core rendering gaps against Blender Cycles (pure Rust / WGSL, no
external C++ dependencies, deterministic per ADR 0014):

- **Volumetric transport (`rust_motion_raytrace::volume`)**: Henyey-Greenstein anisotropic phase
  function, equiangular importance sampling along ray segments, Veach power-heuristic MIS, and
  unbiased Woodcock / null-scattering free-flight sampling (mirroring
  `intern/cycles/kernel/integrator/shade_volume.h`). The `megacity`/`diorama` night kernel uses
  equiangular sampling with Henyey-Greenstein phase and 2D-DDA building/skybridge occlusion rays
  inside the searchlight cones for shadowed volumetric god-ray shafts.
- **Guiding-pass edge-avoiding denoiser (`rust_motion_raytrace::denoise`)**: albedo-demodulated,
  variance-guided 4-level à-trous wavelet filter with optional 3×3 normal/depth guiding-pass
  prefiltering (mirroring the guide-pass architecture of `denoiser_oidn.cpp`). `megacity.wgsl`
  outputs bounce-0 albedo, normal, depth and luminance-squared variance buffers when `--denoise`
  is enabled.
- **BSDF closures on CPU (`Material`)**: retroreflective grazing microfiber `sheen` (Charlie /
  Estevez & Kulla approximation, inspired by `bsdf_sheen.h`) and deterministic bounded
  random-walk subsurface scattering (`sss`, `sss_radius`), both defaulting to `0.0` so existing
  M1 golden digests remain byte-identical.
- **Self-inspection (`scene3d inspect`)**: renders a fast sketch frame and prints quantitative
  exposure, clipping, contrast, saturation, warmth, center-to-border focus ratio, quadrant
  balance, and typed improvement warnings with suggestions (`--json` supported).

Cross-vendor GPU triangle ray tracing runs through our unified TLAS+BLAS SAH-BVH compute path
tracer (`--backend gpu-bvh`, `rust_motion_raytrace::gpu::bvh`), and on macOS Apple Silicon
native hardware ray tracing runs through `MTLAccelerationStructure` +
`metal::raytracing::intersector` (`--backend metal-rt`, `--features "gpu metal"`). Only NVIDIA
`OptiX` remains a reserved variant on `AccelBackend`.

Measured on Apple M4 Pro (14 CPU cores, Metal GPU; CPU row is release, GPU rows are debug host
binaries):

| Scene (1080×1350, 512 spp, depth 6) | Triangles | CPU oracle | `gpu-bvh` (wgpu 22) | `metal-rt` (hardware RT) |
|---|---|---|---|---|
| `hearts` (35 instances) | 245,488 | 123.7 s | 52.3 s (2.37×) | **7.74 s (15.98×)** |
| `quill` (1 instance) | 600,778 | 121.7 s | 28.3 s (4.30×) | **7.40 s (16.45×)** |

With persistent BLAS/TLAS caching (`MetalRtSession::render_scene_cached` driven by
`SceneDepsGraph`), camera-only animation frames skip vertex packing, material uploads and
acceleration-structure rebuilds completely: a 10-frame `hearts` orbit at 540×676, 32 spp renders
in **2.98 s** (`0.30 s / frame`, +0.17 s H.264 MP4 encode) on Apple M4 Pro.

Scene evaluation foundation (`rust_motion_raytrace::depsgraph`, `rust_motion_raytrace::eval`):
- `SceneDepsGraph` classifies changes into `DirtyFlags` (`CAMERA`, `MATERIALS`, `TRANSFORMS`,
  `GEOMETRY`, `LIGHTS`) so renderers only rebuild what actually changed.
- `compile_timeline_frame` compiles `ActionVerb` intents into per-target `EvaluatedFrame` node
  transforms (`translation`, `rotation_xyz_rad`, `scale`) and rejects unknown targets explicitly;
  `EvaluatedSceneIr` defines the backend-neutral frame snapshot bridging ADR 0013 and ADR 0014.

Asset import, material graphs and character animation (pure Rust, `libm`-only determinism):
- **glTF 2.0 / GLB (`rust_motion_raytrace::gltf`)**: `load_gltf_json` (embedded `data:` base64
  buffers) and `load_glb` parse nodes, meshes (`POSITION`/`NORMAL`/`TEXCOORD_0`/`TEXCOORD_1`/
  `COLOR_0`/`TANGENT`/`JOINTS_0`/`WEIGHTS_0`/morph targets), PBR materials, skins and
  `STEP`/`LINEAR`/`CUBICSPLINE`
  animation clips with explicit resource limits. `GltfAsset::build_scene(clip, time_s)` converts
  glTF `+Y`-up coordinates into the ray tracer's `+Z`-up frame with morph targets and skeletal
  linear-blend skinning applied.
- **Textures & Material Graph IR (`rust_motion_raytrace::material_graph`)**: `MeshData` carries
  optional `uv`/`tangent` attributes (`compute_tangents()`, left empty on legacy procedural meshes
  so M1 golden digests stay identical). `TextureImage` supports `Repeat`/`ClampToEdge`/
  `MirroredRepeat`, bilinear sampling, sRGB-to-linear conversion and tangent-space normal maps;
  `MaterialGraph` validates cycles, socket types and texture slots and compiles to `Material`.
- **Animation Mixer (`rust_motion_raytrace::anim_clip`)**: `AnimationClip`, `KeyframeCurve`,
  `MorphWeightCurve` and `AnimationMixer` support multi-layer `Override`/`Additive` blending,
  crossfades and per-layer `node_mask` filtering.
- **Rigging, IK & Retargeting (`rust_motion_raytrace::rig`)**: `Skeleton` FK and skinning
  matrices, `apply_skinning` (LBS), `apply_morph_targets`, `solve_fabrik_ik` (segment-preserving
  chain IK), and `retarget_pose` (cross-skeleton rotation-delta transfer via `BoneMap`).

```bash
# Apple Silicon native hardware ray tracing (requires --features "gpu metal")
cargo run -p rust-motion-cli --features "gpu metal" -- scene3d render --preset quill \
  --backend metal-rt --tier final -o out/quill-metal-rt.png

# Cross-vendor GPU BVH path tracer (Metal, Vulkan, DX12)
cargo run -p rust-motion-cli --features gpu -- scene3d render --preset hearts \
  --backend gpu-bvh --tier final -o out/hearts-gpu-bvh.png

# Fast quantitative framing/exposure/focus check (~0.36 s on M4 Pro)
cargo run -p rust-motion-cli --features gpu -- scene3d inspect examples/3d/diorama.json --json

# Render megacity/diorama with shadowed volumetric shafts + guide-pass denoising
cargo run -p rust-motion-cli --features gpu -- scene3d render examples/3d/diorama.json \
  --spp 32 --denoise --tonemap agx-punchy -o out/diorama-v4.png
```

## Materials, lights and environment

The path tracer draws the same scene on `cpu`, `gpu-bvh` and `metal-rt`, and tests compare the
GPU backends with the CPU reference.

| Feature | What it does | How a scene gets it |
|---|---|---|
| Glass | Rough dielectric with refraction, total internal reflection, highlights from the lights and absorption inside a solid; solids can sit inside one another, such as a core in a ball or a drink in a glass; a thin wall lets light straight through | `Material::transmission`, `ior`, `absorption`, `thin_walled`; glTF `KHR_materials_transmission`, `_ior`, `_volume` |
| Dispersion | A glass solid bends red, green and blue by their own index, which splits white light at edges | `Material::dispersion`; glTF `KHR_materials_dispersion` |
| Metal | Reflects its own colour, without a diffuse layer; opaque whatever its transmission | `Material::metallic`; glTF `metallicFactor` |
| Cutout | Points whose alpha is below the cutoff are not there, for camera and shadow rays | `MaterialGraph::cutout`; glTF `alphaMode: MASK` |
| Blend | A surface is there for a share of the rays equal to its alpha, and light reaches it through what it does not cover, without tint or bending | `MaterialGraph::cutout` with `cutoff: None`; glTF `alphaMode: BLEND` |
| Vertex colours | Multiply the base colour, and the alpha of a cutout or blend | `MeshData::color`; glTF `COLOR_0` |
| Second texture coordinates | Each texture, and the cutout, can be read from either of two coordinate sets | `MeshData::uv1`, `MaterialNode::TexCoord1`; glTF `texCoord: 1` |
| Unlit | Shows the base colour as it is | `Material::unlit`; glTF `KHR_materials_unlit` |
| Emission | Surfaces that glow, as bright as asked | glTF `emissiveFactor` with `KHR_materials_emissive_strength` |
| Texture placement | Offsets, turns and scales each texture, and the cutout with it | glTF `KHR_texture_transform` |
| Local lights | Point, spot, directional and rectangular area lights | `SceneBuilder::light`; glTF `KHR_lights_punctual` |
| Environment map | Replaces the gradient sky and is importance sampled | `--env-map`, or `Environment::with_map` |

Version 2 documents do not have words for glass, cutouts or local lights yet. They come from glTF
files and the Rust API.

Where glass solids overlap, the one that a ray entered last is what it travels through; the
camera is taken to be in air, unless a ray leaves a solid before it has entered any. A camera
inside one solid that is itself inside another is not handled. The primitives of
one glTF mesh are parts of one solid, so a closed mesh may be split between materials. Solids
should not share a face: let a liquid overlap its glass slightly, or leave a gap between them.

Shadows through glass are straight and tinted, which is quiet but focuses nothing. `--caustics`
(`Settings::caustics`) lets glass solids focus light: past a solid, area lights, softboxes and the
environment map are found only by rays that bend through it. It is noisier, so give it more
samples, and it works best with large lights. Point, spot and directional lights without a size,
and thin walls, keep straight shadows.

```bash
rust-motion scene3d render glass.glb --caustics --spp 2048 -o out/caustics.png
```

Limits: glass that is not thin-walled is taken to be the surface of a closed solid, so a single
sheet of it renders wrongly; a ray can be inside at most four solids at once; a shadow ray that
crosses more than 16 glass or blended surfaces counts as blocked; and a blended surface that lies
exactly on a single-sided wall can let light through the wall, so give a decal a small offset. A glTF
material with a `transmissionTexture` stays opaque, and a file that requires
`KHR_materials_transmission` for one is refused. On Windows without a GPU driver, `gpu-bvh` runs
on the software adapter (WARP), which cannot compile glass, environment maps, cutouts or blended
surfaces; use `--backend cpu` there.

`WGPU_BACKEND` chooses the graphics API of the GPU path tracers, as it does for the rasterizer
(for example `vulkan` or `dx12`). DirectX 12 compiles the `gpu-bvh` shader with FXC, which can
take minutes for a scene that uses several of these features. `WGPU_DX12_COMPILER=dxc` compiles
it with DXC, which is many times faster, where `dxcompiler.dll` and `dxil.dll` can be loaded;
FXC is used where they cannot.

`--env-map` takes an equirectangular image for `hearts`, `quill`, version 2 CPU documents and
glTF models, up to 8192 pixels a side. A Radiance `.hdr` file is read as linear light; a PNG
or JPEG is decoded from sRGB. +Z is up, the top row is the zenith and the middle column looks
along +Y.
`--env-intensity` multiplies the map and `--env-rotation` turns it about the up axis, in degrees.
The softboxes of the look stay in the scene.

```bash
cargo run --release -p rust-motion-cli -- scene3d render --preset hearts \
  --env-map sky.hdr --env-intensity 0.6 --env-rotation 90 -o out/hearts-sky.png
```

## glTF models

`scene3d render` path traces a `.glb` file, or a `.gltf` file whose buffers and images are
embedded as `data:` URIs, from a view that frames it, with its materials and lights in a studio
environment. The size is 1280×720 unless `--width`, `--height`, `--scale` or `--tier` say
otherwise.

```bash
# A still; an animated model is posed at the start of its clip
rust-motion scene3d render model.glb --backend metal-rt -o out/model.png

# One pass of the clip as a video, from a camera that stays put
rust-motion scene3d render model.glb --clip 0 --backend metal-rt -o out/model.mp4
```

A video or a frame sequence of a model plays one pass of its animation clip (`--clip`, 0 by
default) unless `--duration` says otherwise; a clip over 600 s needs `--duration`. The view
frames the model as the clip starts, and the camera only moves when `--camera-move` asks. A
model without animation turns under `--duration`, as the presets do. The ground lies where the
model stands at the start of the clip and stays there while the model moves; its shading is
sized to the model.

`KHR_lights_punctual` intensities are divided by 683 (lumens per watt), as Blender's importer
does, and the lights are added to the studio environment. Textures are read from `TEXCOORD_0` or
`TEXCOORD_1`; a texture placed on a third set or higher is read from the first. `COLOR_0` colours
are linear and multiply the base colour.

Khronos' official [sample models](https://github.com/KhronosGroup/glTF-Sample-Assets) are not
part of this repository. A script downloads a pinned set of them to try the importer with:

```bash
python3 scripts/samples/fetch_khronos.py    # into target/khronos-samples
cargo run --release -p rust-motion-cli -- scene3d render \
  target/khronos-samples/DamagedHelmet.glb --width 640 --height 360 -o out/helmet.png
```

Each model keeps its own license, which the script prints; DamagedHelmet includes CC-BY-NC-4.0
work, which may not be used commercially.

## Quick start

From the repository root:

```bash
# Check a document (exit 4 on invalid documents, with a typed error and suggestion)
cargo run --release -p rust-motion-cli -- scene3d check examples/3d/hearts.json

# Print each resolved constant (camera, lens, lights, grade, layout)
cargo run --release -p rust-motion-cli -- scene3d explain examples/3d/hearts.json

# CPU path tracer: fast iteration at 540x675, 32 samples per pixel (about 2-3 s on an M4 Pro)
cargo run --release -p rust-motion-cli -- scene3d render examples/3d/hearts.json \
  --tier preview -o out/hearts-preview.png

# CPU sketch: long side 480 px, 1 sample per pixel, direct light only (under a second)
cargo run --release -p rust-motion-cli -- scene3d render examples/3d/hearts.json \
  --tier sketch -o out/hearts-sketch.png

# CPU final: full 1080x1350 at 512 samples per pixel (about 2 minutes on an M4 Pro)
cargo run --release -p rust-motion-cli -- scene3d render examples/3d/hearts.json \
  --tier final -o out/hearts.png

# Built-in CPU presets: hearts and quill
cargo run --release -p rust-motion-cli -- scene3d render --preset quill \
  --tier preview -o out/quill-preview.png

# GPU SDF presets (requires the gpu feature; wgpu select Metal, Vulkan or DX12)
cargo run --release -p rust-motion-cli --features gpu -- scene3d render --preset jelly \
  --tier preview -o out/jelly-preview.png
cargo run --release -p rust-motion-cli --features gpu -- scene3d render --preset jelly \
  --tier final --spp 1024 -o out/jelly.png
cargo run --release -p rust-motion-cli --features gpu -- scene3d render --preset glass \
  --tier final --spp 1024 -o out/glass.png
cargo run --release -p rust-motion-cli --features gpu -- scene3d render --preset cluster \
  --tier final --spp 512 -o out/cluster.png
cargo run --release -p rust-motion-cli --features gpu -- scene3d render --preset creature \
  --tier final --spp 512 -o out/creature.png
```

`rust-motion scene3d render` accepts `--spp`, `--noise`, `--depth`, `--seed`, `--scale`,
`--width`, `--height`, `--exposure`, `--aperture`, `--denoise`, `--out` and `--json`. The tier
(`sketch`, `preview`, `final`) is a host setting; it is never stored in a document.

With `--noise` above 0, a pixel stops sampling once the error estimate of its brightness is
below the threshold, from 96 samples in steps of 32, on `cpu`, `gpu-bvh` and `metal-rt`; the
summary reports the mean as `mean_spp`. All three draw shuffled, Owen-scrambled Sobol samples, so
at the same count their pictures are about equally noisy. Sample counts that are powers of two
cover a pixel most evenly.

These options apply to version 2 documents and presets. The same command also draws version 1
[scene documents](scene3d-documents.md) with the CPU rasterizer, which takes only `--out`; with
`--renderer path` they are [path traced](scene3d-documents.md#path-tracing) and take these options.

### Tiers and measured speed

Measured on an Apple M4 Pro (14 CPU cores, Metal GPU, 20-core GPU), single process. CPU rows are
`hearts` and `quill`; GPU rows are the four SDF presets. Command totals include scene build,
GPU transfer/readback, post and PNG write.

| Tier | Resolution | Samples | CPU hearts | CPU quill |
|---|---|---|---|---|
| `sketch` | long side ≤ 480 | 1 | 0.61 s (384x480) | 0.48 s (384x480) |
| `preview` | 0.5x (540x675) | 32 | 2.71 s | 2.41 s |
| `final` | 1.0x (1080x1350) | 512 (or `--spp`) | 123.7 s | 121.7 s |

| GPU preset | `sketch` (384x480, 1 spp) | `preview` (540x675, 32 spp) | `final` (1080x1350) |
|---|---|---|---|
| `jelly` | 0.19 s | 0.53 s | 31.1 s (1024 spp) |
| `glass` | 0.15 s | 0.58 s | 32.4 s (1024 spp) |
| `cluster` | 0.16 s | 1.11 s (denoised) | 52.3 s (512 spp) |
| `creature` | 0.15 s | 1.10 s (denoised) | 52.8 s (512 spp) |

The first GPU invocation in a fresh process compiles the shaders and initialises the device,
which adds about two seconds to cold-start wall time (for example `jelly sketch` took 2.1 s wall
while reporting 0.19 s of render time). CPU rendering: each pixel depends only on its own
samples; adding threads only makes it finish sooner.

### GPU SDF presets

| Preset | Scene | Default seed | Look / post |
|---|---|---|---|
| `jelly` | Iridescent fluted jelly dome with a cherry on a black mirror floor | 7 | neon strips, bloom 0.62, hero + extra glints |
| `glass` | Floating clear glass shapes with spectral dispersion on a dark backdrop | 7 | prism strips, bloom 0.35, extra glints |
| `cluster` (alias `flower-cluster`) | Candy toy flowers, blocks and swirls over a pastel sweep | 1 | toy-soft lights, bloom 0.025; denoiser available |
| `creature` (alias `toy-creature`) | "Pim", the sprout-bulb critter holding a swirl candy | 1 | toy-soft lights, bloom 0.025; denoiser available |

- `--features gpu` enables the optional `wgpu`/`pollster`/`bytemuck` path in
  `rust-motion-raytrace` (`gpu` feature of the CLI forwards to it). Without the feature the
  presets fail with code `gpu_unavailable` and exit 1; no silent CPU fallback exists for the SDF
  scenes yet.
- Supported overrides for GPU presets: `--tier`, `--spp`, `--seed`, `--scale`, `--width`,
  `--height`, `--exposure`, `--out`, `--json`, and `--denoise` (cluster/creature only). The
  integrators are fixed: `--noise`, `--depth` and `--aperture` are rejected with exit 4 instead
  of being ignored. Preview enables the edge-avoiding à-trous denoiser for `cluster` and
  `creature` automatically.
- The CLI uses wgpu primary backends (Metal on macOS, Vulkan/Direct3D 12 elsewhere). Jelly/glass
  process 8 samples per pass with 135-row bands; the toys process one sample per pass in
  225-row strips with four submissions in flight. These constants are fixed so repeated renders
  on the same device/driver give byte-identical frames (tested); other GPUs or driver versions
  are not guaranteed to match bit for bit, as the prototypes note.
- At 108×135, 4 spp the engine reproduces all four standalone prototypes pixel for pixel
  (jelly/glass use batch 8, toys seed 1).

## Document version 2 (M1 words)

See [`examples/3d/hearts.json`](../../examples/3d/hearts.json):

```json
{
  "version": 2,
  "viewport": { "width": 1080, "height": 1350 },
  "seed": 7,
  "look": "candy_pop",
  "backdrop": { "type": "flat", "colors": ["#f9d4c2", "#d6c6f4"], "blend": "diagonal" },
  "camera": { "view": "flat_lay", "lens": "long", "tilt": "slight" },
  "nodes": [
    {
      "id": "hearts",
      "shape": { "type": "inflate", "outline": { "name": "heart" }, "puff": "balloon", "back": "shallow" },
      "material": { "preset": "candy", "colors": { "palette": "candy", "assign": "neighbours_differ" } },
      "arrange": { "type": "tile", "pattern": "brick", "across": 3, "spacing": "snug", "jitter": "lively", "bleed": true }
    }
  ]
}
```

There is no x/y/z position, rotation triple or path data in the document. Sizes, counts and
relation words are the only numbers. Omitting a value derives it from the look and the seed;
`scene3d explain` prints every resolved value.

| Field | Values | Default |
|---|---|---|
| `version` | `2` (read before the strict parse; anything else is `unsupported_version`) | required |
| `viewport` | `{width, height}` in pixels, 1..8192 | 1080×1350 |
| `seed` | non-negative integer; content and sampling seed | 1 |
| `look` | `candy_pop`, `plain` (sets backdrop, light rig, camera and grade defaults) | `plain` |
| `backdrop` | `type: "flat"`, `colors`: one or two `#rgb` / `#rrggbb`, `blend: "diagonal"` | look's |
| `camera` | `view: "flat_lay"`, `lens: "long" \| "normal"`, `tilt: "none" \| "slight" \| "strong"` | look's |
| `nodes[].id` | non-empty unique string; `ground` is reserved | required |
| `nodes[].shape` | `type: "inflate"`, `outline: {"name": "heart"}`, `puff: "flat" \| "soft" \| "plump" \| "balloon"`, `back: "flat" \| "shallow" \| "full"` | `balloon`, `shallow` |
| `nodes[].material` | `preset: "candy" \| "matte"`; either `color` or `colors: {"palette": "candy", "assign": "neighbours_differ"}` | `matte` grey |
| `nodes[].arrange` | `type: "tile"`, `pattern: "brick"`, `across` 1..8, `spacing: "touching" \| "snug" \| "airy"`, `jitter: "none" \| "calm" \| "lively"`, `bleed` | no arrange (one copy), `brick`, 3, `snug`, `lively`, `true` |

Constants resolved by the engine:

- Camera: `flat_lay` frame half-height 2.78 world units; `long` lens distance 15 (vertical FOV
  21.00°), `normal` lens 35° vertical; tilt slope 0 (`none`), 0.10 (`slight`, 5.71°),
  tan 24° (`strong`). Aperture is 0 for documents (depth of field arrives with M4 camera words).
- Lights: `candy_pop` uses the `candy_studio` rig (key softbox, reflection-only streak and
  catch-light cards, cool rim) over the gradient sky; `plain` drops the reflection cards and uses
  grade exposure 1.0 with no bloom or vignette.
- Material presets: `candy` roughness 0.16, f0 0.045, rim glow 0.025; `matte` roughness 0.7,
  f0 0.03. The palette (`candy`) is seven colours: `#e9233f #1f8ff5 #ffa514 #7b3fe4 #12b981
  #ff4f9a #ffcc12`; `neighbours_differ` assigns them so the six lattice neighbours of every copy
  differ.
- Tile: `touching` pitch 1.00×0.95, `snug` 1.45×1.22, `airy` 1.75×1.50 (heart width is 1);
  `bleed` adds a column on each side (3 across → 5 columns); rows cover the viewport height and
  are odd so the brick rows centre; jitter scales spin, offset and size deviation by 0, 0.5 or 1.
- Inflate: Poisson `Δu = -4`, `u = 0` on the outline, height `sqrt(u)`, front scale `puff` and
  back scale `back` (flat/soft/plump/balloon = 0.35/0.65/0.85/0.98; flat/shallow/full =
  0.30/0.62/0.85). The solution is a 300-cell Shortley-Weller grid with red-black SOR and
  marching-squares triangulation.

Unknown names are always errors, never ignored:

```console
$ rust-motion scene3d check bad.json
error: bad.json: $: unknown name `looks`; did you mean `look`?
$ echo $?
4
```

Other typed codes: `missing_field`, `invalid_value`, `invalid_color`, `duplicate_id`,
`too_large` (1 MiB document limit, 4096 placed copies), `unsupported_version`, `parse`.

## Determinism and oracle

- All CPU arithmetic is `f32`; every transcendental comes from `libm`. The sampler is
  Owen-scrambled Sobol computed with integer hashing. No wall clock, no unordered iteration, no
  platform math.
- CPU pixels are independent per sample; rendering with 1 or 14 rayon threads produces identical
  bytes. A 16×20 golden frame digest is checked in `crates/raytrace/tests/determinism.rs`.
- The document resolver reproduces the built-in `hearts` artwork pixel for pixel at identical
  settings (tested), and the engine reproduces the standalone prototypes pixel for pixel at
  108×135, 4–8 spp for all six artworks (CPU hearts/quill at 8 spp, GPU presets at 4 spp).
- GPU preset output is checked for repeat-run equality on the same adapter
  (`crates/raytrace/tests/gpu.rs`; tests skip when no adapter exists). GPU images are not the 3D
  oracle; see [ADR 0014](../adr/0014-cpu-ray-tracer-is-the-3d-oracle.md).

## Status

Implemented:

- Glass, metals, cutouts, local lights and environment maps on all three path-tracing backends
  (see [Materials, lights and environment](#materials-lights-and-environment)).

- `rust-motion-raytrace`: CPU reference path tracer (GGX coat + Lambert, softbox NEE/MIS,
  thin-lens camera), post, M1 document parser, `hearts`/`quill` artworks, and behind the optional
  `gpu` feature the four wgpu SDF tracer presets (jelly, glass, cluster, creature).
- `rust-motion scene3d`: `check`, `explain`, `render` for M1 documents and all six presets, typed
  errors, JSON output, tiers (`sketch`/`preview`/`final`) and measured fast iteration.

Not implemented yet (the M2+ vocabulary remains a proposal):

- Version 2 document words beyond the current CPU/GPU set: SVG lift, arbitrary multi-family mixing in one document, physics/rigging, and per-node curve editors.
- Camera controls for GPU presets beyond timeline moves (`--camera-move`), a denoiser for jelly/glass, and CPU/GPU cross-vendor parity gates.

## Editable GPU documents & animation timelines

All four GPU SDF artworks now have editable coordinate-free version 2 JSON documents in
`examples/3d/`:

- [`examples/3d/jelly.json`](../../examples/3d/jelly.json) — `jelly_dome` (`flutes`, `twist`,
  `height`, `cherry`, `pearls`, `pearl_size`, `rim`, `material.color`, `color2`, `cherry_color`,
  `ior`)
- [`examples/3d/glass.json`](../../examples/3d/glass.json) — `glass_form` (`orb`, `torus`, `cube`,
  `gem`, `capsule`, `twist_bar`, `coil`, `knot`, `wavy_ring`, `fluted_orb`; `tint`, `dispersion`,
  `coating`, `arrange: float|center`)
- [`examples/3d/cluster.json`](../../examples/3d/cluster.json) — `toy` (`flower`, `rosette`,
  `daisy`, `block`, `heart`, `star`, `ring`, `swirl`, `spring`, `ball`, `pill`, `jelly_drop`,
  `jelly_block`; finishes `gloss|vinyl|chrome|pearl|jelly|lamp`, patterns `stripes|dots|swirl|segments`,
  `arrange: bouquet`)
- [`examples/3d/creature.json`](../../examples/3d/creature.json) — `creature` (`species: "pim"`,
  `prop: "lollipop"|"none"`, `heart_badge`, `bokeh`, custom skin/belly/blush/ear/bead/lollipop colors)
- [`examples/3d/megacity.json`](../../examples/3d/megacity.json) — `megacity` (`megacity_day`:
  skyscrapers, skybridges, rooftop gardens, traffic, and neon billboards baked from
  `rust-motion-typeface` — Latin and Hangul, zero font/image files)
- [`examples/3d/diorama.json`](../../examples/3d/diorama.json) — `megacity` (`diorama_night`:
  dark vertical megastructure with twin waterfall, billowing mist, searchlights and signage)
- [`examples/3d/cyberdeck.json`](../../examples/3d/cyberdeck.json) — `cyberdeck` (`crt_retro`:
  3D wireframe corridor, volumetric cumulus clouds, 8 live curved CRT monitors and backlit console)

`scene3d render` also accepts `--tonemap neutral|agx|agx-punchy|standard` (Blender 4.x AgX;
`standard` applies no curve, and is the default for a version 1 scene document) across all
renderers, plus `--multi-ggx` and `--shadow-terminator <0..1>` on the CPU path tracer and
`--caustics` on all three path tracers. Tier-scaled
MP4 outputs automatically round odd dimensions up to even values for H.264 YUV420.

`scene3d check` and `scene3d explain` validate all four documents on every build (even without
`--features gpu`). Rendering them requires `--features gpu`.

### Animation, MP4 output and `--resume`

Add an optional `timeline` block to any v2 document (or pass `--duration` / `--fps` / `--loop` /
`--camera-move` on the CLI for any preset or still document):

```json
"timeline": {
  "duration": 2.0,
  "fps": 24,
  "loop": true,
  "shots": [
    {
      "from": 0.0,
      "to": 2.0,
      "camera": { "move": "sway", "amount": 12.0 },
      "actions": [
        { "target": "jelly", "verb": "wobble", "amount": 0.45, "cycles": 2 },
        { "target": "jelly", "verb": "spin", "amount": 360.0, "cycles": 1 }
      ]
    }
  ]
}
```

- Camera moves: `static`, `orbit`, `push_in`, `pull_out`, `tilt_sweep`, `sway`.
- Action verbs: `spin`, `bob`, `sway`, `pulse`, `wobble`, `float`, `breathe`.
- Output targets: `.mp4`/`.m4v`/`.mov` (encoded with the built-in pure-Rust/VideoToolbox H.264
  encoder via `NativeMp4Writer`, no FFmpeg required; requires even dimensions), a directory, or a
  pattern such as `out/anim/frame_%04d.png`.
- `--resume` checks `<frames_dir>/manifest.json` (SHA-256 fingerprint of document/preset, size,
  spp, seed, exposure, denoise, and timeline), skips completed frames, and fails with exit 4
  (`resume_mismatch`) if settings changed. Use `--keep-frames` or `--frames-dir` to retain PNG
  frames alongside an MP4 output.

### Motion blur

`--motion-blur <SHUTTER>` blurs what moves in a path-traced animation: version 1 and `cpu`-family
version 2 documents, glTF models, `hearts` and `quill`, on `cpu`, `gpu-bvh` and `metal-rt`.
`SHUTTER` is the part of a frame's time that the shutter is open, over 0 and at most 1; 0.5 is
the 180 degrees of a film camera. The shutter opens at the time of the frame and closes early at
a cut, so that no frame shows both sides of one: where a shot starts or ends, where the animation
ends and where a model's clip starts over. The last frame of a timeline that does not loop is
therefore sharp.

A frame is the mean of `--motion-steps` moments (8 unless set, 2 to 64) spread over that time,
so it blurs the camera, timeline actions and posed or morphed meshes alike. The moments share
the samples of a pixel, rounded up to the same number each and so at least one: a blurred frame
traces about as many samples as a sharp one, unless it has fewer samples than moments. The
scene is posed once for each moment. Something that moves a
long way in one frame shows as separate copies: raise `--motion-steps`.

Stills and GPU SDF scenes refuse `--motion-blur`, and it cannot be combined with `--noise`.
`--resume` renders nothing over frames of another shutter.

```bash
rust-motion scene3d render model.glb --backend metal-rt --motion-blur 0.5 -o out/model.mp4
```

```bash
# Editable GPU document -> looping MP4 (reuses a single compiled GPU session across frames)
cargo run --release -p rust-motion-cli --features gpu -- scene3d render examples/3d/jelly.json \
  --tier preview -o out/jelly-loop.mp4

# Quick turntable on any preset with resumable frame cache
cargo run --release -p rust-motion-cli --features gpu -- scene3d render --preset creature \
  --tier preview --duration 2.0 --fps 24 --loop --camera-move sway --resume -o out/pim.mp4
```
