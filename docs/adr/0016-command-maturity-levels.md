# ADR 0016: Every `rust-motion` command has a maturity level

- Status: Accepted
- Date: 2026-12-28

## Context

[ADR 0015](0015-maturity-levels-and-3d-preview.md) named three maturity levels. The
[stability policy](../specifications/stability.md) gave none to the commands `studio`, `mcp`,
`font`, `skill`, `list-compositions`, `validate-project` and `webcodecs-drift`, or to the editing
tools of the `rust-motion-mcp` server.

`list-compositions`, `validate-project` and `webcodecs-drift` were in 1.3.0. `font`, `skill` and
`mcp` are new in 2.0.0. In 1.3.0 `studio` was a read-only preview; its editing server and HTTP and
WebSocket API are new in 2.0.0. `studio` and `mcp` ship in the default CLI and have integration
tests and a guide. Neither authenticates its callers: any process on the machine can edit and save
the project.

The `rust-motion-mcp` server is a separate program with its own editing session. Its
`render_composition` tool is not implemented and it writes no project file; a client can only read
the project back, from the `motion://project` resource.

## Decision

- `list-compositions` and `validate-project` are **stable**.
- `studio`, `mcp`, `font` and `skill` are a **preview**. For `studio` and `mcp` that covers the
  commands and their options, the HTTP and WebSocket API, the edit operations, the built-in page,
  the tools of `rust-motion mcp` and the Rust exports in `rust_motion_cli::studio`. The project file
  they edit is the stable project schema.
- `webcodecs-drift` is **experimental**, like the browser worker backend that it measures.
- The editing tools of the `rust-motion-mcp` server, `render_composition` among them, are
  **experimental**. Its `scene3d_*` tools stay a preview.

## Consequences

- A preview command can change in a minor release, for example when `studio` gains authentication.
  Each change is listed in the changelog.
- 2.0.0 offers live editing by an agent as a preview, not as a production promise.
- A preview command can become stable in a minor release, while a stable one cannot be withdrawn
  before the next major release.
- Moving `studio` or `mcp` to stable needs a new record that names the frozen commands, API and
  tools, and settles whether the server authenticates its callers.
