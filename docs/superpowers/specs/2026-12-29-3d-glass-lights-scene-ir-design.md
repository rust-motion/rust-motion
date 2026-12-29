# 3D: glass, lights, environments, one scene path, glTF extensions

Date: 2026-12-29. Status: approved for implementation ("proceed").

## Intent

README-quality images should come out of the triangle path tracer, from scenes that are
quicker to author than in Blender. Three gaps stand in the way: the tracer cannot express
glass, cutouts, local lights or image-based lighting; scene documents edited in the studio or
over MCP can only be previewed, not path traced; and common glTF extensions are rejected.

The work ships as three stacked changes: A (rendering), B (one scene path), C (glTF,
motion blur, adaptive sampling).

## Goals and non-goals

Goals: the same scene renders on `cpu`, `gpu-bvh` and `metal-rt`; output of existing scenes
stays byte-identical on the CPU; every new feature has a test against an analytic value or the
CPU reference.

Non-goals: caustics, nested or overlapping media, spectral dispersion, `AlphaMode::Blend`,
importing `.blend` files, binary assets in the repository.

## A. Rendering

- **Material** gains `metallic`, `transmission`, `ior`, `thin_walled`, `absorption` (per
  metre) and `unlit`, with `Default`. New sampler dimensions are drawn only when a feature is
  present, so existing images do not change.
- **Glass** is a stochastic dielectric lobe chosen with probability `transmission`: visible
  microfacet normals, exact dielectric Fresnel, reflection or refraction chosen by it, total
  internal reflection, Beer-Lambert absorption inside a solid. A thin wall passes light
  straight through.
- **Shadows through glass** are straight and tinted. This is an approximation without
  caustics. A light that a bent ray can also find (softbox, environment map, area light) must
  not count twice: past glass such a shadow ray adds only the diffuse share, and the bent ray
  adds the specular share. Lights no ray can hit (point, spot, directional) keep both shares,
  and give glass surfaces highlights through a rough reflection lobe.
- **Metal is opaque**: the effective transmission is `transmission × (1 − metallic)`.
- **The last bounce** is followed, when the scene has an environment map or area lights, by one
  segment that only collects them, so that both sampling strategies are complete at any depth.
- **Alpha mask** is a cutout applied during intersection, for camera and shadow rays alike.
- **Lights**: point, spot, directional and rectangular area lights with next-event
  estimation. Point and spot lights take inverse-square falloff or a ranged falloff that
  matches `Scene3D`. Area lights are visible in reflections, not to the camera, and do not
  block light.
- **Environment maps**: equirectangular HDR, +Z up, importance sampled from luminance times
  `sin(theta)`, combined with BSDF sampling by multiple importance sampling. Files are limited
  to 8192 pixels a side, and texels are clamped to a finite range.
- **GPU**: `gpu-bvh` stays within eight storage buffers, so lights and the environment share
  its texture data buffer; `metal-rt` gives them a buffer of their own and applies cutouts in
  an intersection function.

## B. One scene path

The intermediate representation is the resolved scene document that already exists
(`ResolvedScene`). `rust-motion-raytrace` gets an optional `scene-document` feature with an
adapter from it to a path-traced scene; no second document format is introduced. The adapter
converts +Y up to +Z up, sRGB colours to linear and light intensities to radiometric units, and
rejects what it cannot express instead of dropping it. `scene3d render` and MCP
`scene3d_render` choose `preview` (rasterizer, default) or `path`.

## C. glTF, motion, sampling

- `KHR_materials_emissive_strength`, `KHR_materials_unlit`, `KHR_texture_transform`,
  `KHR_lights_punctual`, next to `KHR_materials_transmission`, `_ior` and `_volume` from A.
- Khronos sample models are fetched by a script pinned by commit and SHA-256 and tested by
  opt-in tests. They are not committed.
- Motion blur averages linear radiance over shutter sub-steps. It behaves the same on all
  three backends and reuses acceleration structures; Metal's motion instance API is not used.
- Adaptive sampling on GPU backends keeps a per-pixel sample count and luminance moments, with
  the stopping rule of the CPU renderer.

## Approaches considered

- *Scene IR*: a new shared crate that both renderers consume, or an adapter from the existing
  resolved document. The adapter is chosen: the document is already the authored form, and a
  new IR would have to be kept in step with both.
- *Motion blur*: Metal motion instances, or shutter sub-steps. Sub-steps are chosen: one
  definition for the CPU reference and both GPU backends.
- *Shadows through glass*: opaque shadows, straight tinted shadows, or photon mapping.
  Straight tinted shadows are chosen: opaque ones make glass look like stone, and photon
  mapping is a separate renderer.
