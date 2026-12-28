# ADR 0016: `studio` and `mcp` are a preview; the editing tools of `rust-motion-mcp` are experimental

- Status: Accepted
- Date: 2026-12-28

## Context

[ADR 0015](0015-maturity-levels-and-3d-preview.md) named three maturity levels. The
[stability policy](../specifications/stability.md) gave none to `rust-motion studio`,
`rust-motion mcp` or the editing tools of the `rust-motion-mcp` server.

In 1.3.0 `studio` was a read-only preview and there was no `mcp` command. The editing server, its
HTTP and WebSocket API and `rust-motion mcp` are new in 2.0.0. Both commands ship in the default
CLI and have integration tests and a guide. Neither authenticates its callers: any process on the
machine can edit and save the project.

The `rust-motion-mcp` server is a separate program with its own editing session. Its
`render_composition` tool is not implemented and it writes no project file; a client can only read
the project back, from the `motion://project` resource.

## Decision

- `rust-motion studio` and `rust-motion mcp` are a **preview**: the commands and their options, the
  HTTP and WebSocket API, the edit operations, the built-in page, the tools of `rust-motion mcp`
  and the Rust exports in `rust_motion_cli::studio`. The project file they edit is the stable
  project schema.
- The editing tools of the `rust-motion-mcp` server, `render_composition` among them, are
  **experimental**. Its `scene3d_*` tools stay a preview.

## Consequences

- The API can change in a minor release, for example to add authentication. Each change is listed
  in the changelog.
- 2.0.0 offers live editing by an agent as a preview, not as a production promise.
- Moving `studio` or `mcp` to stable needs a new record that names the frozen commands, API and
  tools, and settles whether the server authenticates its callers.
