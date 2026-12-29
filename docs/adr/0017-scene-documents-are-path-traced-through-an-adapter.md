# ADR 0017: Version 1 scene documents are path traced through an adapter

- Status: Accepted
- Date: 2026-12-29

## Context

There are two descriptions of a 3D scene. Version 1 scene documents
(`rust_motion_rasterizer::scene3d::document`) are what the studio and the MCP server edit: +Y up,
sRGB colours, preview light intensities, drawn by the CPU rasterizer. The path tracer
(`rust-motion-raytrace`) has its own scene: +Z up, linear colours, radiometric lights, with CPU,
`gpu-bvh` and `metal-rt` backends. An agent that built a scene with the first could not render it
with the second.

Two ways were considered: move both renderers onto one new scene representation, or adapt the
resolved version 1 scene to the path tracer's scene.

## Decision

- `rust-motion-raytrace` adapts a resolved version 1 scene (`scene_document::artwork`, behind the
  `scene-document` feature). It depends on the rasterizer; the rasterizer does not depend on it.
- The adapter converts the up axis, colours and light intensities, and takes the triangles from the
  rasterizer's own triangulation, so both renderers draw the same surfaces.
- What the path tracer cannot express is refused with an error that names it. It is never dropped
  or replaced, so a path-traced picture does not silently differ in content from the preview.
- The preview renderer stays the default. The path tracer is chosen with `--renderer path`,
  `"renderer": "path"` or the studio's switch.
- The CPU path tracer stays the oracle ([ADR 0014](0014-cpu-ray-tracer-is-the-3d-oracle.md)). The
  preview is not compared with it pixel by pixel: tests compare coverage and brightness.

## Consequences

- A field added to the version 1 document has to be handled by the adapter or refused by it.
- Brightness matches the preview only roughly: the preview has no shadows from ambient light and
  no indirect light.
