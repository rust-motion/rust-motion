# Rust Motion 3D art: words in, path-traced film out

Status: **M1 slice and all six preset artworks implemented** in `rust-motion-raytrace` and
`rust-motion scene3d` (see [3D path-traced rendering](../../user-guide/scene3d-render.md)); the
remaining milestones and document words (M2+) are **proposed, not approved**. Date: 2026-12-25.
Code references are to `main` at `a04a14af`.
This file and [the vocabulary](2026-12-25-agent-first-3d-vocabulary.md) replace the earlier rasterization-first proposal; the rules
kept from it are in the vocabulary.
The M1 hearts document, the six preset artworks (hearts/quill on the CPU path tracer and
jelly/glass/cluster/creature as GPU SDF presets behind `--features gpu`), the CLI and the CPU
reference path tracer are implemented in the engine; nothing else below has been parsed by one.

Companion files (`vocabulary.md` is committed beside this one; the others are evidence kept in
`$S/design2`, outside the repository):

| File | Content |
|---|---|
| `vocabulary.md` (`2026-12-25-agent-first-3d-vocabulary.md`) | Normative: every word, value set, constant, owning milestone, acceptance document |
| `check_vocabulary.py` | Checks those documents against the `M` columns (15 documents, 0 failures; not an engine parser) |
| `fixtures/logo-lockup.svg` | Original SVG with ids `wordmark` and `ring` for the M8 document |
| `references.sha256` | Hashes of the reference stills and prototype source trees |
| `spike/out/compare_*.png` | Approved stills beside the same scenes with non-physical terms removed |

`$S` is the scratch directory of the session that produced the evidence, outside the repository.
**`$S` is temporary storage.** Making it durable is a stop point before M1 (open decision 5).

Evidence labels: **checked** (read or run while writing this), **measured** (a log or measurement
file in `$S`), **reported** (from the task brief, not verifiable), **calc** (arithmetic), **(p)**
proposed number with no measurement behind it.

## 1. Intent

An agent says what is in a picture, how the parts relate, what moves and which style it has. The
engine supplies positions, shapes, character design, materials, light and camera, renders with
its own path tracer and composites the result into the 2D timeline. There is no format that
positions primitives: an agent writes no x, y, z positions, path data, rotation triples or shader
code. It may write sizes, fractions of a face, direction angles, counts and seconds. It supplies
no visual asset except an SVG that already exists.

## 2. Maintainer decisions (2026-12-25)

1. "Math-heavy is hard for agents" means an agent must not hand-compute coordinates, as in SVG
   path data. This covers shapes too.
2. Lifting existing SVG into 3D is in scope.
3. Quality bar: (a) modern glossy 3D art (inflated hearts, iridescent jelly, dispersive glass,
   toy-like characters, candy clusters, paper quilling); (b) surreal layered collage (radial
   op-art sky converging on an eye, rocky landform, dense flower meadow, vintage print grade).
4. All visual material is generated from code. Agents supply no image, texture, mesh or font file.
5. Film-style offline rendering comes first, with a fast preview; near-real-time later if possible.
6. The engine, not the agent's skill, carries character design quality.
7. The prototype path tracer goes into the engine. Speed optimisation can come later.
8. Out of scope: camera tracking and compositing onto real footage.

## 3. Evidence and its limits

| Finding | Label | Limit |
|---|---|---|
| Agents writing raw coordinates scored 58/60, relation documents 56/60 | reported | Five simple objects, a ceiling. Failures: ambiguous "lean", no grouping |
| Three prototype path tracers (Rust CPU; WGSL compute on Metal; SDF and mesh) reached 7-8/10 next to the quality bar | reported | No score sheet found. Hand-written scenes, tuned numbers, faked effects, no comparison with any renderer |
| The six final prototype images and the collage image each read as their intended subject | checked | One viewer, not blind, not the maintainer. The collage shows a moth, not the eye of maintainer decision 3b |
| Jelly and glass re-rendered with every non-physical boost removed (section 7.3), also with an energy-conserving Airy film: glass and the jelly body look materially the same as the stills; the black floor turns brown (it now reflects the lights) and the cherry loses its hand-lit glow | checked | `spike/out/compare_{jelly,glass}.png`; one viewer. Pixel RMSE against the stills: glass 6.9, jelly body 28 |
| Hearts without the 0.025 glow term, same seed, 128 spp: RMSE 1.25 levels, 0.1% of pixels differ by more than 8 | measured | `spike/out/`; not visible by eye |
| Jelly loop, 48 frames at 540x675, 256 spp: 144.3 s on an Apple M4 Pro | measured | Hand-written motion (`$S/anim-spike/frames/jelly.log`) |
| SDF creature loop at the same size: 681.8 s for 48 frames, 14.2 s/frame (6.5-23.1) | measured | Loaded machine; frame times on disk give about 14.5 s; a later re-run 7-10 s |
| That jelly loop closes: mean change across the wrap 5.14 levels against a median step 5.09 | checked | `loopcheck.py`; nothing about noise |
| CPU and GPU, same sample sequence: 8-bit RMSE 0.027-0.14 at 16-1024 spp (256x192), 0.046-0.078 at 128x96; two seeds 2.4-4.9 | measured | Apple M4 Pro Metal only; 51-sphere probe, no mesh (`measure/twin*.txt`, `measure/ci-size/`) |
| Denoiser: at 256 spp worst 16x16 block error 0.97-1.00 raw, 2.5-4.1 denoised; worst pixel 33-39 raw, 53-68 denoised; RMSE lower denoised (2.0-2.6 against 2.7-2.8). At 1024 RMSE is 1.50 raw, 1.79 denoised (creature) and 1.46, 1.42 (cluster) | measured | `measure/toys_errors.txt`; 512 spp never measured denoised |
| A character grammar draws 24 consistent, finished-looking toys from seeds | checked | Drawn by a **ray marcher** (AO, soft shadows, rim, sheen), never path traced |
| On five requests, grammar outputs look better finished; raw-primitive outputs contain the requested features (robot, cloud, armour) far better | checked | `$S/characters/out-grammar` against `out-primitives`; my own unblinded reading |
| The collage still is drawn by a 1,187-line script with five `shader()` calls, hand-typed arch (41 points) and opening (13), a hand-drawn moth and no eye | checked | GPU only: the CPU backend draws a placeholder (ADR 0008) |
| Three prototype copies differ: `examples/3d-art` is a cleaned copy of `$S/render-spike`; `$S/polish` is a richer, different variant (its hearts image is a cream height field with sockets and bead clusters) | checked | The stills below come from `render-spike` |

The contact sheet `$S/characters/preview/seeds1to24.png` comes from a 2D Python preview, not from
the generator, so its accessory collisions are not evidence about the generator.

### 3.1 Defects in the current 3D code

Re-checked: painter's sort by mean face depth (`scene3d/software_render.rs:185-190`); a face with a
clipped vertex is dropped (`:119-129`); an out-of-range face index panics (`:123`); the document
version is checked after the strict parse (`scene3d/document/resolve.rs:582`); the MCP crate is
`publish = false`. Carried from the previous design, not re-checked: `metallic` and `roughness`
change no pixels, `Unlit` is lit, every face gets a dark outline, small faces get a fake normal
(`mesh3d.rs:52`), no video or preview of a 3D document from any front end, and the GPU backend
repeats the painter algorithm.

### 3.2 Reference stills

"Approved" in section 10 means the maintainer compares the render with the named still. Full
hashes are in `references.sha256`.

| Subject | File under `$S` | sha256 prefix |
|---|---|---|
| hearts | `render-spike/inflate/out/hearts_final.png` | `814aab7d` |
| quilling | `render-spike/inflate/out/quill_final.png` | `ca72dad4` |
| candy cluster | `render-spike/toys/out/final_cluster_512spp.png` | `4df6da87` |
| creature | `render-spike/toys/out/final_creature_512spp.png` | `97295cb7` |
| jelly | `render-spike/jelly/out/jelly_final.png` | `02ae9c1f` |
| glass | `render-spike/jelly/out/glass_final.png` | `85ff0098` |
| collage (sky, landform, meadow, grade only) | `collage/procedural-r2/still.png` | `364f2681` |
| character sheet (ray marched) | `characters/gen/out/ex_sheet24.png` | `5a3a5483` |

The `$S/polish` variants are not targets. An eye still does not exist yet (M10 entry gate).

## 4. Goals, non-goals, anti-goals

Goals:

1. Documents made of words produce the seven quality-bar subjects.
2. Character quality comes from engine rules; a seed and a few words are enough.
3. An existing SVG becomes an inflated, extruded or tubed 3D object.
4. Film-quality offline stills and video, and a preview fast enough to iterate.
5. A deterministic CPU reference, with the GPU checked against it.
6. Facts and diagnostics measured by the same intersection code that draws the picture.
7. 3D composes with the 2D timeline, from CLI, Rust and Rhai.

Non-goals: camera tracking and footage compositing; CAD and B-Rep; an interactive editor; physics,
rigging and IK; a general constraint solver; formula visualisation; a near-real-time mode (later,
its own record); path-tracer optimisation beyond what milestones need; neural denoisers;
hardware ray tracing; subsurface scattering in this programme.

Anti-goals, any of which makes the result a failure:

- Facts and pixels from different geometry or projection code.
- Silent defaults, clamps, placeholders, fallbacks or quality-tier changes.
- Changing what the author wrote so that a check passes.
- A positioned-primitive or shader escape hatch as the route to quality.
- Scene-specific shader code or undeclared non-physical material terms inside the engine.
- A speed, quality or agent-benefit claim without a measurement.
- Font, texture, mesh or HDRI files in the repository.

## 5. Constraints

- The CPU renderer defines correct output (ADR 0001); built-in assets are generated by code (ADR
  0006); shader source written by users is outside the oracle (ADR 0008).
- Correctness must not depend on wall clock or thread scheduling; fixed seeds (AGENTS.md).
- `main` has 2.0.0 prepared (version and changelog) but not published: there is no `v2.0.0` tag and
  crates.io serves 1.3.0 (checked 2026-12-25). `SceneNode`, `RasterError`, `FrameConfig`,
  `BackendRenderStats` and the released 3D types are exhaustive there, so publishing 2.0.0 as it is
  makes the break list of section 7.7 wait for 3.0.0.
- wgpu 22, MIT/Apache-compatible dependencies (`deny.toml`), wasm32 `cargo check` keeps passing.
- MSRV 1.92 is claimed only in documentation; CI builds with 1.100.0, so it is unverified.
- CI has no hardware GPU: lavapipe on Linux, WARP on Windows; the macOS GPU job does not require
  an adapter, so its GPU tests can skip.
- Vendored or ported code is not checked by `cargo deny`. The prototypes follow published code:
  Quilez (MIT), Khronos PBR Neutral (Apache-2.0), pbrt-v2 (BSD-2, `sobol_y`), PCG (MIT), and
  listings from JCGT papers by Burley and Heitz whose documents are CC BY-ND 3.0
  (`hearts-quill/src/rng.rs`, `render.rs`).

## 6. Approaches considered

| Approach | For | Against | Verdict |
|---|---|---|---|
| A. Previous design: tiled rasterizer with a studio PBR look, path tracing postponed | Simple determinism; cheap frames expected | No honest route to dispersion, deep glass or glowing jelly; contradicts maintainer decision 7 | Rejected |
| B. Path tracer in the engine: CPU reference plus GPU twin | One light model for the quality bar; exact goldens; per-pixel GPU check | Two kernels; CPU finals are slow | **Recommended** |
| C. GPU path tracer only, statistical tests | Half the kernel code | No exact reference; contradicts ADR 0001; no render without a GPU | Rejected |
| D. Drive Blender, Bevy or three.js | Mature | Contradicts maintainer decisions 4 and 7 and the oracle | Comparison only |
| E. Move the prototypes in as they are | Fastest pictures | Three renderers, hand-tuned scene code; fails maintainer decisions 1 and 6 | Rejected; reuse parts |

Authoring: raw coordinates violate maintainer decision 1; relations alone are a convenience that the test
could not separate from coordinates; **words for shapes, arrangements, materials, looks and
characters, with relations for layout**, is recommended. It carries the craft, and its risk is
coverage (section 11).

## 7. Architecture

### 7.1 Crates and pipeline

```text
crates/raytrace (new: rust-motion-raytrace; rayon, libm, bytemuck, serde, thiserror;
        ^        feature gpu: wgpu, pollster; no internal dependencies)
crates/rasterizer   documents v2, SVG lift, character grammar, art generators, scene nodes
        ^
composition, cli, mcp, wasm, python
```

A separate crate keeps the build and test loop small, lets one `clippy.toml` ban platform math,
and gives fuzzable geometry. The cost is a public SemVer surface; keep it small. It goes before
`rust-motion-rasterizer` in `.github/release-crates.txt`, with `benches/micro.rs` and
`tests/common/mod.rs`. `wgpu` moves to `[workspace.dependencies]`.

```text
document v2 / Rust builder
   | resolve words and relations, expand grammar, lift SVG         (rasterizer::scene3d)
raytrace::Scene   one instant, parametric, serde; optional shutter-close transforms
   | prepare: flatten outlines, tessellate, inflate/extrude, BVH, SDF bounds, light CDF
   | integrate: CPU (reference) or GPU, in bands and fixed sample batches
Film              linear premultiplied HDR + albedo, normal, depth, object id, luminance moment
   | denoise (preview, or on request) -> develop: exposure, bloom, tone map, grade, dither
Layer             premultiplied RGBA8 or GPU texture -> 2D compositor -> PNG / MP4
```

Facts come from three queries on the same prepared scene (definitions and thresholds in
`vocabulary.md` section 10): **probe** (primary rays: ids, coverage, depth, visibility),
**contact** (closest-point gap and penetration on prepared geometry, tested against an all-pairs
brute force) and **measure** (a small fixed-seed CPU render: clipping and separation). Modules:
`scene`, `geom/{outline,inflate,extrude,ribbon,revolve,sdf,bvh}`, `material`, `light`,
`sampler`, `cpu/`, `gpu/`, `denoise`, `develop`, `query`, `service`.

### 7.2 Scene representation

The IR describes parametric shapes, not triangles, so it stays small (the GPU plan cache
serialises the whole 2D scene, `render_ir/cache.rs:71`). It has no mesh variant, so no version 2
document and no serialised `Render3D` scene can carry agent triangles. The `Scene3D` adapter passes meshes through a
separate Rust-only `prepare` entry, keyed by content hash.

```text
Scene    { camera, backdrop, lights, materials, geometries, objects, look }
Object   { geometry, material, transform, transform_close?, warp?, paint, decals, visibility }
Geometry (non_exhaustive, all parametric)
  Primitive  sphere, ellipsoid, rounded box, capsule, round cone, torus, disc, plane
  Blend      primitives with union, smooth union, subtract, each with modifiers
  Revolve    { profile }                       (cylinder, cone, hollow cone, lathe)
  Inflate    { contours with holes, puff, back, cells }           (hearts, lifted SVG)
  Extrude    { contours, depth, bevel }
  Ribbon     { curve, height, thickness }                         (quilling)
  Tube       { curve, radius }
  Gem { facets }    Mould { flutes, twist, foot }
Modifiers on a Blend part
  superellipsoid exponents, torus arc, per-axis squash, up to two rounded half-space clips,
  twist, radial flutes, ring waves, mirror, bounded relief (plush, clay, knit);
  every one states its distance (Lipschitz) bound
Paint      regions of colour in object space (belly, blush, spots)
```

Other shape words expand into these (flowers and candies into blends, coil and torus knot into
tubes, lathe into revolve, fluted sphere and twisted bar into modified blend parts). The modifiers
carry what the grammar and the glass prototype need and primitives lack. The prototype's fake dome normal becomes a real clipped cap. Features
placed by marching the body's distance field stay a deterministic fixed-step loop in the grammar.

**Deformation** has exactly two mechanisms. A **warp** `{height, shear x, shear z, squash}` with
weight `clamp(y/height, 0, 1.3)^2`, from the jelly animation spike: the SDF is evaluated at the
exactly inverted rest point with a distance bound, and meshes are warped in `prepare`. A
**rebuild** regenerates a character's parts per frame (pose, wave, blink, hop). Neither gets
motion blur; only rigid motion does. No skinning, no curve animation (`unfurl` is dropped).

Outlines are typed curve segments. Intersection is two-level: a sequentially built binned-SAH
tree over objects, whose leaves are a triangle BVH, a sphere-traced blend group or an analytic
shape. **Overlapping dielectrics** follow a priority rule (the higher-priority medium owns the
overlap; lower interfaces inside it are ignored), with fixtures; the cluster needs it at M5.

Every limit is a named constant with a typed error: outline points, inflation cells, triangles,
blend parts, objects, pixels, samples, bounces, geometry bytes. The IR is untrusted input once
`SceneNode` can deserialise it, so `prepare` validates everything.

### 7.3 Materials, light and develop

One closed material model: metallic-roughness base, coat, sheen, dielectric transmission with IOR
and dispersion, energy-conserving thin film, medium (absorption, scattering, emission, density
noise, particles), surface emission, procedural colour and normal patterns, projected decals.
Presets are named values of this model. There is **no translucency or subsurface lobe**.

The spikes' non-physical terms are not ported:

| Term in the prototype | Replaced by |
|---|---|
| thin film times 2.4 (jelly) and 2.6 (glass), Fresnel +0.10, reflection times 1.5, added sheen, pearl and rim film boosts | the energy-conserving film |
| floor reflectance times 3.2 clamped, painted floor light pool | plain Fresnel |
| floor bounce sees the lights at 0.012 | declared: `black_mirror` excludes lights from floor reflections |
| cherry glow and toned reflections | surface `emission` under the coat |
| hand-shaped jelly core, base and veil glow | heterogeneous emission with density noise |
| analytic air halo | declared camera-only `halo` |
| hearts rim glow 0.025 | nothing |

Declared stylisations that stay, printed by `explain`, and switched off in furnace, closed-form
and estimator tests: reflection-only cards, camera-only backdrop and halo, floor light exclusion,
straight-line transparent shadows until caustics exist, painted catch lights, the pearl view tint,
exaggerated dispersion, bloom and glints, radiance clamping only where a look or document asks.

Lights are softboxes and strips over procedural backdrops. Rigs are defined by direction and
size in units of the stage radius, so a look has a **fixed exposure** and there is no metering.

### 7.4 Execution

| Tier | Resolution | Samples | Denoise | Command |
|---|---|---|---|---|
| sketch | long side at most 480 | 1 primary ray, flat colours | none | `sketch` |
| preview | 0.5 scale by default | 32, same bounces as final | on | `preview` |
| final | full | fixed: 512 unless the look or caller says otherwise | off unless asked | `render` |

The tier is a host setting, never stored in a document, and is printed with device and samples.
Without settings (a Rust or Rhai composition as it is), a `Render3D` node renders at the final tier.

- `service.rs` owns one thread and its own rayon pool and serves one request at a time. Video
  frames already run as jobs on a pool (`render/pipe.rs:261-266`); tracing there would multiply
  film memory and risks a lock-steal deadlock (analysis, not reproduced). On wasm32 it is inline.
- **Host settings** reach the node through `TinySkiaBackend::with_render3d(settings)` and
  `WgpuBackend::with_render3d(settings)`: tier, samples, preview scale, denoise, noise, device,
  a `RenderCancellationToken` and an optional layer cache. `render3d_report()` returns per node
  the tier, device, adapter, samples, fallback reason, estimate, elapsed time and cache hit.
- Samples per dispatch is a constant. Band (and GPU tile) height may shrink with adapter limits or
  measured dispatch time, to stay under OS watchdogs; output is invariant to it, and a test says
  so. Cancellation is checked between bands and batches. Device loss is a typed error.
- Film is 48 bytes per pixel in the toys spike: 70 MB at 1080x1350 and 1.59 GB at 8K (calc), so
  large frames use bands. Bloom is global, so developed HDR stays whole (531 MB at 8K, calc).
- **Layer cache** (only with `--resume`, M6): `<output>.3dcache/`, atomic writes, 10 GiB default
  budget (p), least recently used first. Key: crate version, `GOLDEN_DIGEST` (section 8), scene at
  that frame, settings, device class (`cpu-<arch>` or backend, adapter and driver).

### 7.5 Timeline integration

```rust
SceneNode::Render3D { x, y, w, h, scene: Arc<rust_motion_raytrace::Scene>, opacity }
```

It is rendered lazily by the backend (a composition may be evaluated for every frame just to find
audio, so emission must stay cheap). CPU: a new arm that calls the integrator and `draw_pixmap`.
wgpu: a new pass writing a storage texture, composited like `FractalNoise`. A missing GPU feature
falls back to the CPU with a reported reason and fails under `--strict-gpu`; the native Metal
executor reports the node unsupported. Under a scaled group, trace at device resolution.

`rust-motion render` defaults to `--backend native` (`cli/src/args.rs:297`), which would trace a
composition's 3D layers on the CPU for hours without being asked. Proposed (open decision 7): when a
composition holds `Render3D` nodes and no `--backend gpu`, `metal` or `native` was given (`auto`
picks the CPU rasterizer for such content), it exits 2 naming the choices. `scene3d render`
is a new command and defaults to a hardware GPU when one exists, printed.

Alpha is camera coverage. Glow outside a silhouette raises alpha to the largest colour channel.
Each backdrop type states its geometry, shadows and alpha (`vocabulary.md` section 7): `flat`
is a real ground plane that receives shadows, as in the hearts prototype; `none` leaves alpha as
coverage, with an optional shadow catcher so objects sit on a 2D picture. Glass over a transparent
background does not refract the 2D layers beneath, and two nodes share no depth.

### 7.6 Layered 2.5D pictures

A document with `layers` lowers to ordinary 2D nodes, `Render3D` nodes and one new
`SceneNode::Artwork { rect, art: Arc<ArtSpec>, opacity }` for the generators. Each generator is a
per-pixel kernel written twice: Rust (reference) and WGSL. Parallax is a per-frame 2D offset from
layer depth. Blend modes, masks, mattes, vignette and grading already exist in the 2D scene types.
No `shader()`.

### 7.7 API, SemVer, targets, `Scene3D`

`raytrace` exposes `Scene` builders, `RenderSettings`, `Renderer::{cpu, gpu(device, queue)}`,
`render`, the three queries, `Film`, `Layer`, `Error`; all public types are `non_exhaustive`.
Exposing `wgpu` types means a `wgpu` major is a major here; a second device would forbid texture
sharing. Document v2 uses separate types, so released v1 types need no field changes. The release
semver job skips crates not yet on crates.io. wasm gets the CPU kernel (no threads, no clock):
the preview tier at best, unbenchmarked. If the measured binary growth is too high, a default-on
feature whose absence makes `Render3D` an error.

**Break list (M2), which `cargo semver-checks` must match exactly:** `SceneNode`, `RasterError`
and `BackendRenderStats` become `non_exhaustive` (existing `SceneNode` variants keep struct-literal
construction; new variants get constructors); the released `Geometry3D`, `Material3D`,
`Scene3DBackground` and `Light3DType` enums and the public structs and enums of `scene3d` and
`scene3d::document` (with `ShapeSpec`, `LightSpec`, `PatchOp`, `DocumentError`) become
`non_exhaustive` with constructors, to use the window once. `FrameConfig` is unchanged.

**Adapter (M11).** `Scene3D` keeps its API and is drawn by a direct-light kernel on **both** CPU and
GPU (today's wgpu path compiles `Scene3D` natively, so a CPU-only adapter would break
`--strict-gpu`): primary rays with fixed antialiasing; ambient, directional, point and spot lights
with today's range and decay (`evaluate_face_color`); flat face normals; wireframe from
barycentrics at 1 px; matcap as its tint (textures are ignored today too); unlit colour exact, no
tone mapping; instancing; no dark face outline; its own `libm` tessellators. Painter paths are
removed only after both exist and benchmarks are accepted. Pixels change (open decision 9).

### 7.8 Prototype code and licences

| Source (`$S/render-spike` unless noted) | Action |
|---|---|
| `inflate`: scrambled Sobol, binned SAH BVH, math, GGX/NEE/MIS integrator, softboxes | Reuse; bound BVH depth, assign dimensions by (bounce, purpose), remove adaptive stopping |
| `inflate`: Poisson inflation | Reuse the solver; rewrite input (panics on bad paths, one sub-path, no limits) |
| `toys`: SDF functions, buffer packing, a-trous denoiser | Reuse SDFs; rewrite intersection, studio and denoiser (band-safe, alpha-aware, `libm`) |
| `jelly`: Fresnel, film, spectral WGSL; `anim-spike/jelly`: warp | Reuse; drop PCG/R4 sampling and scene code |
| `characters/gen` | Port as a front end that emits IR; ray marcher and wgpu 31 host unused |
| GPU hosts, scene files | Rewrite on the rasterizer's device; scenes become documents |

The stills came from `render-spike`, so it is the port source; `examples/3d-art` (cleaned copies,
untracked, the hearts copy is named `hearts-quill`) is not committed. M1 records a licence check:
listing-derived functions (Owen scrambling, visible-normal sampling, basis) are implemented
independently from the published equations, the Sobol direction numbers are generated rather
than copied from pbrt, PCG is not used, and `crates/raytrace/THIRD_PARTY.md` ships the Quilez MIT
and Khronos Apache-2.0 notices (the Khronos port stays Apache-2.0).

## 8. Oracle and determinism

This becomes **ADR 0014**, extending ADR 0001.

- The CPU path tracer defines the frame for (document, settings, seed, frame index). A feature
  lands on the CPU first.
- CPU bytes are equal across CI operating systems, thread counts, band sizes and frame order. From
  document to pixel use only `+ - * /`, `sqrt` and `libm`. (Measured: `std` and `libm` differ on
  1-10% of inputs on one Mac.) Enforced in three places: a `clippy.toml` with
  `disallowed-methods` for the whole `raytrace` crate; in `rasterizer`, which has about 175
  existing `std` transcendental calls, its own `clippy.toml`, a crate-level allow and a
  module-level `deny` on every new module (v2 resolution, lift, grammar, art, adapter); and new `libm` tessellators, because
  `scene3d/geometry.rs`, `instancing.rs` and `mesh3d.rs` use `std` trigonometry.
- **Stated exception.** usvg and svgtypes compute `rotate` and `skew` with `std`, and kurbo does so
  for arcs. Lifted outlines are quantised to a 2^-16 grid of the viewBox (p); cross-OS byte
  equality is claimed for documents and for SVGs without rotate, skew or arcs. Three-OS goldens of
  rotate, skew, arc and circle fixtures detect a difference in those fixtures only.
- No estimate instructions, unordered iteration, NaN-bit or signed-zero dependence; `total_cmp`
  with an index tie-break in sorts.
- Randomness is an integer function of (seed, noise key, pixel, sample, dimension), identical on
  CPU and GPU. No pixel-dependent stopping rule.
- The GPU kernel mirrors the CPU kernel function by function, with constants generated from Rust.
  GPU pixels are never goldens. Byte reproducibility across machines needs `--backend native`.
- Shaders never test `x != x`, use compensated summation or rely on subnormals (measured on Metal:
  fused multiply-add, flushed subnormals). Samples per dispatch is fixed (measured: batch 4
  against 16 changes pixels by up to one level; band height did not).
- Before M7, ADR 0014 is amended with the heterogeneous-medium method (ray marching or delta
  tracking) and the spectral sampling scheme, chosen by measurement.

A CPU/GPU comparison cannot see a mistake both share, so there are both kinds of check:

| Check | Size | Pass rule |
|---|---|---|
| Sampler known answers | - | exact |
| Kernel functions, CPU against GPU | 262,144 inputs | ULP: `+ * floor fract`, conversions 0; `/ sqrt` <= 4; `sin cos exp log` <= 16; `pow` <= 256; `dot normalize` within 1e-5 of input magnitude (p; measured 0, 2, 3-8, 128 on Metal) |
| Furnace, convex Lambertian | 1024 samples | relative 1e-6 |
| Furnace, GGX (weak white) and coat | 4096 view and roughness points x 1024 | integral within 0.01 of 1; coat out <= in x (1 + 1e-3) |
| Furnace, clear glass (M5) | depth 64, 1024 spp | mean within 1e-3 of 1 |
| Occluder under uniform sky, rectangle light (closed forms) | 4096 points x 1024 spp | per point <= 0.02; relative <= 2e-4; signed mean <= 5e-4 |
| Brute-force ray caster, no BVH | 64x48, 1 centre ray | same id and depth; pixels whose 3x3 neighbourhood has several ids are excluded, and at most 20% may be |
| BSDF `sample()` against `pdf()` chi-square; f64 estimator z-test | - | significance 0.01, Sidak-corrected |
| Goldens, three OSes | 64x48x16 spp | exact bytes |
| GPU against CPU image | **128x96 at 16 and 64 spp** | RMSE <= 0.3; pixels off by > 2 <= 0.2% (24 px); every 16x16 block mean within 0.25 (48 blocks); mean radiance within 1e-4 |
| `develop` and denoiser, CPU against GPU | fixed 128x96 film buffers | at most 1 level |

At 128x96 on Metal the probe gives RMSE at most 0.078, 0.016% of pixels off and block 0.027,
while two seeds give RMSE 2.4 or more and block 0.53 or more, so the gates separate. 64x48 would
leave 6 pixels and 12 blocks. The limits come from one adapter: they run report-only on lavapipe,
WARP and Metal until M3's closing PR records five runs per adapter and makes them blocking in
that PR. When the macOS job has no adapter its GPU tests print **not run**, never passed. A
hardware run is recorded before a release that changes a kernel.

**Budget.** Tracer tests add at most 60 core-seconds per PR (`raytrace` builds with
`opt-level = 3` in the dev profile; the estimator was 5.7 times slower in debug). Larger
statistical runs and the 200-seed character sweep go to `extended.yml`, reported as not run in PRs.

**Cache safety.** `GOLDEN_DIGEST`, a constant digest of all golden files, is part of the layer
cache key; a test fails when the constant and the files differ. A kernel change that moves no
golden is not caught, so the crate version is in the key too.

**Denoiser:** a pure function of one frame, defined by its CPU code, in no analytic or statistical
test. It is biased (section 3), so it is **on for preview and off for finals** unless asked, until
M3 has compared 512 spp raw and denoised by eye. It has goldens and is the identity at zero
variance.

**Temporal:** frame n rendered alone equals frame n in sequence; no history. `noise` is `fixed` by
default; `animated` hashes the frame index into the noise key. Content randomness is keyed by
node identity, never by frame or insertion order.

## 9. Authoring format

Version 2 JSON; version 1 documents keep their fields and meaning; the version is read before the
strict parse; unknown names are typed errors listing the nearest valid ones; everything omitted is
derived from `(seed, node id)`; `explain` prints each resolved constant and its source
(`authored`, `look`, `preset`, `derived`, `seed`); the engine never changes an authored value.

`vocabulary.md` defines placement, pointing, size, shapes, operations, arrangements, materials
with constants, character fields, SVG lift, lights and rigs, camera, backdrops, looks, art layers,
timeline verbs with their formulas and kind (transform, warp, rebuild, grade), diagnostics with
query and threshold, `expect` checks, patch operations, CLI and MCP, and one acceptance document
per subject, each tagged with its milestone. The M1 document:

```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "candy_pop",
  "backdrop": { "type": "flat", "colors": ["#f9d4c2", "#d6c6f4"], "blend": "diagonal" },
  "camera": { "view": "flat_lay", "tilt": "slight", "lens": "long" },
  "nodes": [
    { "id": "hearts",
      "shape": { "type": "inflate", "outline": { "name": "heart" }, "puff": "balloon", "back": "shallow" },
      "material": { "preset": "candy", "colors": { "palette": "candy", "assign": "neighbours_differ" } },
      "arrange": { "type": "tile", "pattern": "brick", "across": 3, "spacing": "snug",
                   "jitter": "lively", "bleed": true } } ] }
```

**Characters** have two routes. The grammar carries quality: proportions are compiler constants,
each field has its own random stream, and new fields (`fin` ears, `holds`, `topper`, `badge`,
`display`) are never drawn from a seed, so existing seeds do not change. It gains the body plans
`robot` and `cloud` and the parts `helmet`, `armour`, `shield` and `sword`. The composed route
(shapes, relations, `blend`) covers the rest; its report says `composed`, and **no quality is
claimed for it**. Whether fixed body plans satisfy maintainer decision 6 is open decision 10.

**SVG lift** reports every ignored item and never drops one silently. The repository's
`assets/logo.svg` has no `wordmark` or `ring` ids, hence the fixture. Paths resolve from the
document's directory, which is the sandbox root.

## 10. Milestones

Sizes are judgement, not measurement: S under 1k changed lines with tests, M 1-3k, L 3-8k. Each
milestone is shippable, runs L0 and L1, adds micro-benchmarks for new hot paths, updates
`CHANGELOG.md`, adds its words to `catalog`, gives each new diagnostic code a positive and a
negative fixture, and records time per frame (machine, load, settings) for its documents.

**Stop points (a human decides; work does not continue past them on a guess):** approval of this
design; reference stills and durable storage before M1; the look approval of M1, M5, M7, M9a,
M10; a preview above 10 s at M3; the 512 spp denoise comparison at M3; the grammar path-trace
review at M5; the noise clips at M6; the five requests at M9b; the eye and landform reference
before M10; painter removal at M11.

**M1. First light: inflated hearts from a document, through the CLI, CPU only (L).** Needs the
references confirmed and copied out of `$S`. New crate; opaque and coat integrator, softboxes
(some reflection-only), thin lens; inflate and the heart outline; `flat` ground with shadows;
`tile` brick with bleed; `flat_lay`, tilt, long lens; develop with exposure, bloom, tone map,
saturation, vignette; the minimal parser (the M1 words of `vocabulary.md`); `check`, `render`.
No denoiser.
- `scene3d render examples/3d/hearts.json` writes 1080x1350 at 512 spp; a test asserts the
  document has no position, rotation or path key. Approved against `814aab7d`. This approval is
  final: a later change that moves the hearts golden says so in its pull request.
- Same bytes for 1 and 8 threads and two band heights; the golden matches on three OSes.
- Furnace (Lambertian, GGX, coat), occluder, rectangle-light and ray-caster checks pass.
- Unknown words and over-limit inputs give typed errors; property tests find no panic.

**M2. Release window and input safety (S).** Needed by M3, which adds a `SceneNode` variant.
- The break list of section 7.7, and nothing else, in `cargo semver-checks`.
- `try_render_scene3d_software` returns a typed error for an out-of-range face index (panics
  today); a newer document says `unsupported_version` (says `parse` today).
- glTF: an external URI outside the document directory, an oversized buffer, a non-finite vertex,
  an out-of-range index or too many triangles each give a typed error; the loader is fuzzed.
- Benchmark scenes `grid_688` and `sphere_field` (1920x1080) committed with current timings.
- `wgpu` in workspace dependencies; MSRV checked in CI or the claim removed.

**M3. GPU twin, preview and the timeline node (L).** Needs M1, M2. `Render3D`, service, both
backends, ADR 0014, denoiser, `preview`, host settings and report, Rust builders, Rhai
`scene3d(document, x, y, w, h)` (the `t` argument arrives with timelines at M6).
- Kernel differentials pass; image gates go from report-only to blocking in the closing PR.
- `--strict-gpu` renders the node with no CPU island.
- A Rhai composition places the hearts inside 2D layers on both backends; `rust-motion render` of
  it without an explicit `gpu`, `metal` or `native` backend behaves as open decision 7 says, tested.
- Denoiser: golden on fixed buffers, identity at zero variance, thread-independent; `develop` and
  denoiser CPU/GPU comparisons pass.
- Preview gate: `hearts.json` at 540x675 (0.5 scale), 32 spp, denoised, Apple M4 Pro Metal, load
  below 2, median of five runs at most 10 s (p; the toys prototype needed 18 s for a 1080x1350,
  64 spp preview on a loaded machine).
- 512 spp raw and denoised compared by eye and recorded.

**M4. Words to layout, with facts (L).** Needs M3. Primitives (revolve meshes for cylinder and
hollow cone), placement, pointing, groups, `extent`, camera words, `sweep` and `none`, look
`studio` at fixed exposure, the three queries, M4 diagnostics, `expect`, patches, `sketch`,
`explain`, `catalog`, `schema`, ADR 0011 (document format).
- The grouping document renders. Desk lamp: rod tips within 1 mm of their joins; the shade's mouth
  axis within 1 degree of the authored direction.
- Probe visible fraction within 0.03 of a 4x supersampled brute-force caster; contact within
  max(0.5 mm, 1% of the smaller extent) of all-pairs brute force.
- `catalog` and the schema come from the parser's own tables; typo fixtures are rejected.
- `check --summary` is at most 4096 bytes for a 500-node document.

**M5. Opaque art and basic glass (L).** Needs M4. SDF blend groups and modifiers on both devices,
lathe, quilling ribbon, tube, coil, flowers, swirl candy; paint and patterns; every arrangement
except `float`; `sheet`, `pin`; smooth dielectric transmission with Beer-Lambert and homogeneous
emission, the overlap priority rule, straight-line transparent shadows (the cluster's jelly blocks
need these); materials `paper chrome pearl glass jelly lamp`; looks `paper_craft`, `toy_pastel`.
- The quilling and cluster documents are approved against `ca72dad4` and `4df6da87`.
- Arrangements are identical across runs and OSes; a node added elsewhere does not change another
  node's seeded colours; `arrange_incomplete` fires when a pack cannot be filled.
- Nested-sphere and overlapping-sphere refraction fixtures match closed forms; glass furnace.
- CPU/GPU gates pass for blend groups. If they cannot on lavapipe and Metal, or a 1080x1350 512 spp
  cluster frame takes over 10 minutes on the M4 Pro GPU (p), blend groups are polygonised in
  `prepare`; the IR does not change.
- Six grammar seeds, converted by a throwaway tool, are path traced and reviewed before M9a
  starts (open decision 10).

**M6. Motion and film output (L).** Needs M4. Shots, camera moves, transform verbs, riders, loops,
motion blur, MP4 with the built-in encoder, `--estimate`, `--resume`, the layer cache, `--strip`,
`scene3d(..., t)`.
- Frame n alone equals frame n in sequence; frame N of a loop equals frame 0's scene.
- A static scene with fixed noise gives identical frames and one trace with `--resume`; an
  interrupted render resumes without retracing finished layers (counted, not timed).
- `--estimate` is within 30% of the measured time of a hearts camera move (p).
- Two clips of one moving scene, fixed and animated noise, are watched and the default recorded.

**M7. Glass and jelly (L).** Needs M5, M6 and the ADR 0014 amendment. Thin film, dispersion,
heterogeneous media and particles, mould and the glass shapes, `float`, the warp verbs, `springy`,
surface emission, `halo`, floor light exclusion, glints; looks `jelly_night`, `crystal_night`.
- Snell, Fresnel, Beer-Lambert and prism-deviation closed forms pass; GPU gates pass for the new
  kernels; a zero-amplitude warp equals no warp and the inverse warp round-trips within 1e-6.
- The jelly still and loop and the glass document are approved against `02ae9c1f` and `85ff0098`,
  allowing only the declared stylisations of section 7.3 (open decision 11).

**M8. SVG lift and extrusion (M).** Needs M5, M6. `lift`, `extrude`, `svg`, text outlines.
- The logo document renders; meshes are watertight (every edge shared by two triangles of
  opposite orientation); front faces projected along the depth axis cover the visible outline
  area within 0.5%; rasters and external references are rejected with their codes.
- The determinism fixtures of section 8 are golden; a fuzz target covers lifting; every ignored
  element appears in the report.

**M9a. Character grammar (L).** Needs M5, M6 and the review at M5. The five existing body plans,
relief, poses and rebuild verbs, fin, topper, badge, swirl candy, `face_hidden`, fit rules,
`toy_dusk`, string lights, the kitten and monster documents.
- Per PR, 8 seeds x 8 poses, probe and contact at 120x150; weekly, 200 seeds x every pose:
  accessory penetration at most 1% of character height outside declared seats, face visible at
  least 0.95; the same document gives the same character on three OSes.
- The character document is approved against `97295cb7`; a 24-seed sheet at final quality against
  `5a3a5483` (a ray-marched sheet: expect lighting differences).

**M9b. Robots, clouds, armour (M).** Needs M9a. `robot`, `cloud`, `display`, `helmet`, `armour`,
`shield`, `sword`. None of these has a prototype.
- The maintainer accepts that each of the five request documents shows what was asked.
- The 24 M9a seed goldens are unchanged.

**M10. Layered collage (L).** Needs M6 and M8. **Entry gate:** a spike of the `eye` generator and a
parameterised `landform` produces a new reference still with the eye of maintainer decision 3b, approved
first; generator quality is unproven. Then `layers`, `Artwork`, generators, parallax,
`vintage_print`, `flow wind drift`.
- The collage document renders on both backends with no `shader()` and no placeholder; art
  kernels differ by RMSE at most 0.5, at most 0.5% of pixels by more than 2 (p); offsets increase
  from `backdrop` to `front` under a camera move; approved against the new still (and `364f2681`
  for sky, landform, meadow and grade).

**M11. Legacy `Scene3D`, MCP, evaluation (M).** The adapter needs M3 and may ship right after it;
the MCP tools and the evaluation need M8.
- Regression tests that fail today pass: a 20 m floor crossing the near plane draws; a cup at the
  back of a table is visible; unlit red is (255,0,0); nothing draws outside the node.
- Painter paths are removed only after `grid_688` and `sphere_field` are compared with the M2
  numbers and accepted.
- `rust-motion mcp` launches and serves check and preview; one trial of each evaluation arm runs
  end to end and records every metric of section 12.

## 11. Risks

- **Vocabulary coverage is unproven.** It comes from about seven pictures and five character
  requests. A request outside it fails. Add a word only with a golden image.
- **Quality may drop on generalising.** The spikes are tuned per scene. Approval at each look
  milestone is the only gate. Characters have no path-traced evidence yet; the collage generators
  and the eye have none at all.
- **Video is long** (section 12): an SDF character clip is hours on the GPU and days on the CPU.
  CPU character finals are **not usable** until bounds culling or polygonising is measured.
- CPU/GPU agreement is unmeasured for meshes, dispersion, thin film, deep glass, other vendors.
- CPU bit-exactness is unverified on any second OS or CPU.
- No caustic sampling: glass and jelly on a floor may look wrong or stay noisy.
- Fixed noise may look like a dirty window on moving objects; animated noise may boil.
- Delta tracking may cost too much; ray marching a medium is biased.
- Twelve milestones are a large programme, ahead of #193's critical path (#194, #198).
- Publishing 2.0.0 without the break list freezes `SceneNode` until 3.0.0.
- The evidence and the character generator live only in temporary storage.

## 12. Measurement plan

**Performance.** Fixed document set (the acceptance documents); preview and final at 1080x1350,
final at 4K once; CPU and hardware GPU separately; at least five runs with spread, machine and
load stated; peak memory and deterministic counters in `scripts/ci/check_perf_budget.py`;
criterion for BVH build, intersection, inflation, shading, denoise. Budgets come from recorded
baselines; optimisation claims need before and after.

Current estimates per 1080x1350 frame at 512 spp, to be replaced by measurement:

| Content | GPU | 300 frames GPU | CPU | 300 frames CPU | Basis |
|---|---|---|---|---|---|
| Mesh stills (hearts, quilling) | 33-47 s | 2.8-3.9 h | 110-160 s | 9-13 h | reported stills (512-1024 spp) |
| Jelly loop (SDF mould) | about 24 s | about 2 h | not measured | - | calc: 8 x 3.0 s at 540x675, 256 spp |
| SDF character loop | about 114 s | about 9.5 h | about 30 min | about 150 h | calc: 8 x 14.2 s; CPU from a naive 51-primitive probe at 0.03 M samples per core-second on 14 cores |

`render --estimate` prints the figure before a long run.

**Look.** At each look milestone, the maintainer judges the render beside its reference still and
the quality bar. Once, after M7, two or three scenes are rebuilt in Blender Cycles outside the
repository to expose systematic errors and look gaps; it is not an oracle.

**Characters.** Blind preference between grammar, composed and agent-written raw primitives, with
a separate question "does it show what was asked". The prepared blind set has no scores yet.

**Agent benefit (a hypothesis).** At least 20 frozen prompts that the earlier test could not
reach (shapes, grouping, pointing, SVG, motion), some written by outsiders. Arms: A screen-space
Rhai or SVG; B v2 without previews; C with previews; D with previews and diagnostics; X what
agents already write well (Blender Python or three.js), run outside the repository. At least 5
trials per cell, 4 revisions, pinned models, blind human grading. Report pass rate at first try
and within 4, tokens to pass, invalid documents, false `ok` and false alarms, hand-computed
numbers authored, and visual preference, with confidence intervals. Claim a benefit only if D
beats A and X by 15 points of pass rate, or cuts median tokens to pass by 30% without losing more
than 5 points; thresholds are fixed before running.

## 13. Conflicts between the inputs and the side taken

Inputs: `$S/design2/{integration,oracle,authoring}.md` and the previous design.

| Conflict | Taken |
|---|---|
| Integration: GPU compared statistically. Oracle: per pixel with a shared sequence | Oracle (measured) |
| Integration: dispatch size adapts to time. Oracle: batch size changes pixels | Both: samples per dispatch fixed, band height adapts |
| Integration: adaptive finals. Oracle: no pixel-dependent stopping | Oracle; fixed counts first |
| Integration: fixed noise by default. Oracle: animated for finals | Integration until clips are watched at M6: static regions stay identical, preview predicts the final, static layers cache. Against it: Cycles recommends animated seeds for animation |
| Integration: missing GPU features never become a CPU island. Oracle: fall back, fail under strict | Oracle, with the reason reported |
| Integration: denoise by look. Oracle: off at 1024 spp and above | Off for finals by default; on for preview |
| Authoring: MCP runs final renders as jobs. Integration: MCP returns the CLI command | Integration first |
| Authoring needs patterns, decals and art layers that integration lacks | Added |
| Authoring: meter exposure per shot | Removed; rigs are scale independent, exposure is fixed |
| Previous design: rasterizer, path tracing and extrusion postponed; formulas as a goal | Replaced (maintainer decisions 1, 3, 7) |

Kept from the previous design: the defect list, relations, timing rules, version read before
parse, typed errors, patches, diagnostics from the renderer's own code, the verified-fix policy,
input validation first (all written out in `vocabulary.md`).

## 14. Open decisions for the maintainer, with defaults

1. **Approve this design and `vocabulary.md`.** Default: not approved; nothing is built.
2. **Does the break list of section 7.7 go into 2.0.0 before it is published?** Default: yes, as
   its own small change, so M3 can add its node in a 2.x release. If 2.0.0 is published first, M2
   gates 3.0.0.
3. **Order against #193.** Default: ahead of #194 and #198.
4. **Reference stills** are the `render-spike` finals of section 3.2; `polish` variants are not.
   Default: yes.
5. **Durable storage** for prototype sources and stills. Default: a never-merged branch
   `archive/3d-art-prototypes` holding the trees of `references.sha256`, pushed before M1.
6. **Licences** (section 7.8). Default: reimplement listing-derived functions, ship notices.
7. **`render` with 3D layers and no explicit `gpu`, `metal` or `native` backend.** Default: refuse with exit 2;
   the alternative is to choose the GPU and say so.
8. **Metre sizes and `attach.at` fractions** in documents. Default: keep; they size and relate,
   they do not position primitives.
9. **`Scene3D` pixels change** under the adapter. Default: accept, stated in the changelog.
10. **Does quality for fixed body plans satisfy maintainer decision 6,** with none claimed for composed
    characters? Default: yes.
11. **Jelly look:** accept the declared floor light exclusion, halo and cherry emission (see
    `spike/out/compare_jelly.png`), or lower M7 to the boosts-removed image. Default: accept.
12. **Noise for finals.** Default: fixed; decided by watching at M6.
13. **Pixel differences across GPU vendors** in finals. Default: acceptable within ADR 0014.
14. **Glass refracting 2D layers beneath.** Default: not in the first release.
15. **Version 1 glTF against maintainer decision 4.** Default: kept for version 1 only.
16. **Publish `rust-motion-mcp`** and add `rust-motion mcp` at M11. Default: yes.
17. **Agent evaluation budget.** Default: not funded; no benefit claim without it.
18. **MSRV 1.92.** Default: keep the claim and check it in CI.

## 15. Calls made without asking

- One new crate below `rasterizer`; documents, grammar and art generators stay above it.
- Version 2 is redefined; the earlier version 2 proposal was never built.
- Basic transmission moved to M5; no translucency term; no exposure metering; `studio` in M4.
- M1 renders undenoised; bloom, `tile` and the flat-lay camera are M1 work.
- Deformation is one warp plus per-frame rebuild; `unfurl`, the `moth` body plan and `wings` are
  dropped (no quality-bar subject or request needs them). The collage keeps its eye.
- The adapter runs on both devices and therefore follows M3.
- No mesh in the serialisable IR; engine shapes are parametric.
- Non-physical prototype boosts and the hearts glow are not ported.
- Test sizes, thresholds, verb amplitudes and other values marked (p) are proposals.
- Missing GPU features fall back to the CPU, reported.
