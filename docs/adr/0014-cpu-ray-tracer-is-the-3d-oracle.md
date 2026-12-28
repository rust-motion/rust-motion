# ADR 0014: The CPU path tracer defines 3D frames

- Status: Accepted
- Date: 2026-12-26

## Context

Rust Motion is adding a 3D path tracer (`rust-motion-raytrace`) driven by agent-first version 2
scene documents ([design note](../superpowers/specs/2026-12-25-agent-first-3d-design.md)).
ADR 0001 makes the CPU reference renderer the oracle for 2D frames: GPU backends must match it.
The same question applies to 3D: images that depend on the platform's math library, thread
scheduling, wall clock or an unordered traversal cannot be an oracle, and the design's quality
bar depends on comparing stills across machines.

## Decision

- The CPU path tracer is the oracle for a 3D frame defined by `(document, settings, seed)`.
  GPU backends, when added, are compared against it; a GPU image is never a golden.
- Determinism is enforced by construction:
  - every transcendental goes through `libm`;
  - sampling is integer-hashed Owen-scrambled Sobol (a pure function of seed, pixel, sample index
    and dimension);
  - BVH construction is sequential and sorted deterministically before traversal;
  - each pixel is traced from its own samples only, so thread count, chunk order and band size
    cannot change bytes; no wall-clock or pixel-dependent stopping rule changes a finished frame.
- Render tiers (`sketch`, `preview`, `final`) are host settings, never stored in a document.
  A tier fixes resolution scale, sample cap and depth; the same tier and overrides give the same
  bytes on every machine.
- Golden frames are checked in tests (a small deterministic digest). Changing pixels requires
  updating the golden in the same change and explaining why.
- A source document is untrusted input: it is size-limited, read for version before strict
  parsing, and unknown names are typed errors with the nearest known word suggested.
- `SceneNode::Scene3D` ([ADR 0013](0013-scene3d-reference-rasterizer.md)) remains the shared
  draw-list rasterizer for 2D-embedded 3D layers and Live 3D Studio (#348). Unifying the v1
  `Scene3D` and v2 path-tracer document schemas, geometry descriptors and timeline semantics
  behind a single evaluated scene IR is tracked as a follow-up architectural milestone so both
  renderers consume the same scene state.

## Consequences

- 3D stills are reproducible and diffable; the engine's CPU rendering is the reference for
  quality and performance comparisons.
- CPU finals are slower than a GPU path tracer (about 2 minutes for 1080×1350 at 512 spp on an
  Apple M4 Pro); `sketch` (under a second) and `preview` (about 3 seconds) make editing fast.
- The CPU kernel restricts 3D rendering to deterministic scalar math, which keeps the crate
  portable (including wasm targets) at the cost of not using SIMD intrinsics directly.
- New 3D features (materials, glass, animation, GPU) must add CPU reference behaviour and
  determinism tests before a GPU path is promoted.
