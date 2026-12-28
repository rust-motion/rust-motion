# ADR 0015: Maturity levels, and 3D is a preview

- Status: Accepted
- Date: 2026-12-28

## Context

The documentation had two levels, stable and experimental. 3D grew into several new surfaces
(scene documents, `rust-motion scene3d`, the path tracer crate) that ship in the default CLI and
are meant to be used, while their commands and document formats are still being shaped. Neither
level says that. The GPU backend became stable in ADR 0012, but the backend matrix did not call it
production ready as it does the CPU renderer.

## Decision

There are three levels, defined in the [stability policy](../specifications/stability.md):

- **Stable (production)**: covered by SemVer for the whole 2.x series.
- **Preview**: shipped in the default build and documented, but commands, document formats and
  APIs may change in any minor release. Every such change is listed in the changelog.
- **Experimental**: may change or be removed, and may need a flag or a feature.

3D is a preview: `rust-motion scene3d`, the `rust-motion-raytrace` crate, version 1 and version 2
scene documents, the studio scene mode and the `scene3d_*` MCP tools. `SceneNode::Scene3D` stays
part of the stable scene types.

The `wgpu` backend is production ready within the limits of ADR 0012.

## Consequences

- A preview surface can change without a new major version. `cargo semver-checks` findings for
  `rust-motion-raytrace` or `scene3d::document` are reviewed against this record rather than
  treated as a release blocker by themselves.
- Moving 3D to stable needs a new record that names the formats and commands that are frozen.
