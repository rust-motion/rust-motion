# 3D scene documents

> **Preview.** Commands, document formats and APIs on this page may change in any minor release
> ([stability policy](../specifications/stability.md#22-preview-capabilities)).

A scene document describes a 3D scene by what is in it and how objects relate. The engine works out
the transforms and the camera, then reports facts about the result. An agent writes "the cup rests on
the table" instead of computing coordinates and projections.

This is the first slice of [#249](https://github.com/rust-motion/rust-motion/issues/249). The Rust API
is `rust_motion_rasterizer::scene3d::document`, and the MCP server exposes it as `scene3d_create`,
`scene3d_apply`, `scene3d_inspect`, `scene3d_render` and `scene3d_export`.

## Conventions

- World units are meters. +Y is up, and the scene is right-handed.
- The `front` view looks from +Z toward -Z. Primitives are centered on their own origin.
- Nodes form a flat list, and every node has a unique `id` of at most 256 bytes.
- Relations and camera targets refer to nodes by `id`.
- Unknown fields are rejected, so a typo is an error, not a silently ignored field.

## Example

```json
{
  "viewport": { "width": 1280, "height": 720 },
  "nodes": [
    { "id": "table", "shape": { "type": "box", "size": [1.2, 0.75, 0.8] },
      "material": { "color": "#8b5a2b" } },
    { "id": "cup", "shape": { "type": "cylinder", "radius": 0.04, "height": 0.1 },
      "material": { "color": "#c0392b" }, "place": { "on": "table" } },
    { "id": "lamp", "shape": { "type": "cylinder", "radius": 0.1, "height": 1.4 },
      "place": { "next_to": "table", "side": "left", "gap": 0.1 } }
  ],
  "camera": { "frame": { "margin": 0.1 } }
}
```

The only numbers here are sizes, the 10 cm gap and the 10% margin. No object has a position.

## Fields

| Field | Meaning |
|---|---|
| `version` | Optional. Must be `1`. |
| `viewport` | `{width, height}` in pixels. Defaults to 1920×1080. Framing and screen facts use its aspect ratio. |
| `background` | CSS color. Transparent when absent. |
| `camera` | `fov_y_deg` (45), `near` (0.01), `far` (1000). Then either `frame` or `position` with `target`. With neither, the camera frames every node. |
| `lights` | List of `ambient`, `directional` (`direction`) or `point` (`position`, `range`) lights. When absent, a default ambient plus directional rig is used. An empty list means unlit flat colors. |
| `nodes[].shape` | `box` (`size: [w, h, d]`), `sphere` (`radius`), `cylinder` (`radius`, `height`), `torus` (`major_radius`, `minor_radius`), `plane` (`width`, `depth`), or `gltf` (`path`). |
| `nodes[].material` | `color` (CSS), `metallic`, `roughness`. |
| `nodes[].position` | Explicit translation. Cannot be combined with `place`. |
| `nodes[].rotation_deg` | Rotation in degrees about the world X, then Y, then Z axes. |
| `nodes[].scale` | A number or `[x, y, z]`, applied on top of the shape's dimensions. |
| `nodes[].place` | A relation to another node. See below. |

### Model files

A `gltf` shape names a `.glb` file or a self-contained `.gltf` file, read in its own units (glTF
uses meters).

The path is relative to the scene file's folder, or through MCP to the server's media root. An
absolute path is accepted when it names something inside that folder, however the folder is written
in it, such as through `/tmp` for `/private/tmp` on macOS. On Windows it must start on the drive or
network share of that folder, as the folder is given or as it resolves: one that reaches the folder
from another, such as through `subst` or a mapped drive, is refused without being looked up. `.`
and `..` are worked out from the text of the path, so `..` after a symlink leads back to the folder
that holds the link, not to the parent of the link's target. A relative path that climbs out of the
folder is refused from its text alone, before anything on disk is looked up for it. Every other
path that leads outside is refused in the same words whether or not anything is there.

The file must be a regular file of at most 256 MiB. Its `POSITION` values must be finite numbers,
every accessor must lie inside its `bufferView`, and only the first buffer of a GLB may leave out
its `uri`. Animations and skins are not read.

## Relations

Relations are resolved from the world-space axis-aligned bounds of the meshes, after rotation and
scale. Each node has at most one relation, and chains are resolved in dependency order.

| Relation | Result |
|---|---|
| `{"on": "table"}` | The node's bottom rests on the top of `table`'s bounds, centered on it. `offset: [dx, dz]` shifts it horizontally. |
| `{"next_to": "table", "side": "left", "gap": 0.1}` | The node stands beside `table` on the same floor level, `gap` meters away, centered along the other horizontal axis. `side` is `left` (-X), `right` (+X), `front` (+Z) or `back` (-Z). |
| `camera.frame` | `targets` (all nodes when empty), `margin` (an empty border on each side, as a fraction of the frame, `0 <= m < 0.5`), and `view` (`front`, `back`, `left`, `right`, `top` or `three_quarter`). The camera looks at the center of the targets' combined bounds along `view`. It sits at the smallest distance that keeps every bound corner inside the margin. |

Requests that cannot be resolved fail with a typed error and never fall back to a default:

| Code | Cause |
|---|---|
| `missing_id` | A relation, camera target or patch names a node that does not exist. |
| `relation_cycle` | Relations form a cycle, such as `a` on `b` and `b` next to `a`. |
| `empty_bounds` | A relation or framing target has no geometry. |
| `conflicting_placement` | A node sets both `position` and `place`. |
| `invalid_value` | A value is out of range, a color cannot be parsed, or the camera is set both ways. |
| `invalid_id` | An id is empty, duplicated or longer than 256 bytes. |
| `asset` | A glTF file cannot be read, lies outside the scene's folder or the media root, is not a regular file, or does not decode. |
| `parse` | The JSON does not match the schema. |
| `unsupported_version` | The document's `version` is not `1`. |

## Inspection

`inspect` (and every MCP tool result) reports:

- **Camera:** position, target, field of view, clip planes, and the framing request with its targets made explicit.
- **Each node:**
  - world bounds, size and center
  - screen box: the projected mesh vertices, in pixels from the top-left
  - frame coverage
  - `in_frame` (`full`, `partial` or `none`), and whether the frame edge or the near or far plane clips it
- **`out_of_frame`:** the ids that are not entirely in frame.
- **`interpenetrations`:** pairs whose bounds overlap by more than 0.1 mm on every axis. Bounds that only touch, like a cup resting on a table, are not reported. Only the first 1000 pairs, in document order, are listed; when there are more, `notes` gives the total.

Numbers are rounded: meters to 0.01 mm, pixels to 0.01 px, fractions to 1e-4. Reports therefore
compare equal across platforms. A golden report is checked in at
`crates/rasterizer/tests/fixtures/scene3d/cup_table_lamp.inspect.json`, and CI compares it on Linux,
macOS and Windows.

The report also lists these limits in its `notes`:

- Bounds are axis-aligned boxes, so rotated or concave shapes can report overlap their meshes do not have.
- Occlusion between nodes is not computed.

## Patches

`apply_patch` (MCP `scene3d_apply`) runs a list of operations on a copy of the document. The copy
replaces the document only when every operation succeeds and the result resolves. A failing
operation is named by its index, and the document stays unchanged.

| Operation | Effect |
|---|---|
| `{"op": "add", "node": {...}}` | Add a node with a new id. |
| `{"op": "remove", "id": "lamp"}` | Remove a node and drop it from the framing targets. Nodes placed against it must be re-placed in the same patch. |
| `{"op": "set", "id": "cup", "path": "material.color", "value": "#2980b9"}` | Replace one field by its dotted path, of at most 8 segments. `null` clears an optional field, such as `place`. Ids cannot be changed. |
| `{"op": "place", "id": "cup", "on": "shelf", "offset": [0.1, 0]}` | Rest a node on another. This clears its `position`. |
| `{"op": "next_to", "id": "lamp", "target": "table", "side": "right", "gap": 0.2}` | Stand a node beside another. This clears its `position`. |
| `{"op": "frame_camera", "targets": [...], "margin": 0.1, "view": "front"}` | Frame nodes. |
| `{"op": "set_camera", "position": [...], "target": [...], "fov_y_deg": 35}` | Place the camera explicitly. |

The MCP result also lists the ids that were added, moved or resized (`changed`), and those that were
removed (`removed`).

## Rendering

A document has two renderers. The **preview** is the CPU reference rasterizer described in
[3D scene rendering](scene3d-rendering.md): it is fast, and draws no shadows or reflections of other
objects. The **path tracer** (`rust-motion-raytrace`) draws shadows, reflections and indirect light,
on the CPU or a GPU.

| How | Preview | Path traced |
|---|---|---|
| `rust-motion scene3d render scene.json -o scene.png` | one PNG at the viewport size | add `--renderer path` |
| `rust-motion studio --project scene.json` | a browser page that follows the file | the **Path traced** switch on the page |
| MCP tool `scene3d_render` | the picture in the tool result | add `"renderer": "path"` |
| MCP tool `scene3d_export` | | a new PNG or MP4 in the media root |

In Rust, `render_png(&resolved, None)` returns the preview. `ResolvedScene::scene` is an ordinary
`Scene3D`, so you can also draw it with `render_scene3d_software`, or put it on a composition with
`Scene3DEmitter::from_scene`. Scene documents are not placed on the MCP timeline yet.

### Path tracing

```bash
rust-motion scene3d render scene.json --renderer path --backend metal-rt --spp 128 -o still.png
rust-motion scene3d render scene.json --renderer path --backend metal-rt --spp 64 \
  --duration 4 --camera-move orbit -o turn.mp4
```

With `--renderer path`, the command takes the [path-traced render options](scene3d-render.md),
except `--aperture`: the camera of a version 1 document has no lens. Without `--spp` it traces 512
samples a pixel, which is slow on the CPU.

The path tracer reads the same document as the preview and frames it the same way:

- A directional or point light is about as bright as in the preview, and a point light keeps its
  `range`. Ambient light becomes light from the sky, so it is shadowed where the sky is hidden.
- The `background` colour is seen by the camera and reflected by nothing; it lights nothing.
- Without a `background` colour the camera sees that sky, where the preview leaves the picture
  transparent.
- No tone curve is applied (`--tonemap standard`), so colours come out as in the preview and light
  brighter than the screen is clipped. With `"lights": []` the colours are drawn as they are.
- A flat surface, such as a plane, is seen from both sides; the preview hides its back.
- A translucent colour, of a material or the background, is refused, and so is a camera `near` or
  `far` that would cut into the scene: the error names it. Use the preview for such a scene.

The command line traces on the CPU unless `--backend` says otherwise. The studio and the MCP
server take the fastest backend that starts when none is named.

| Backend | Runs on | Needs |
|---|---|---|
| `cpu` | every machine; the [reference](../adr/0014-cpu-ray-tracer-is-the-3d-oracle.md) | |
| `gpu-bvh` | a GPU through `wgpu` | the `gpu` feature, which `rust-motion-cli` has by default |
| `metal-rt` | Apple ray-tracing hardware | macOS and the `metal` feature |

`--denoise` filters the noise of a GPU picture. The studio and the MCP server filter GPU pictures
without being asked; `scene3d_render` and `scene3d_export` take `"denoise": false`.

### Live preview

```bash
rust-motion studio --project scene.json
```

The studio takes a `--project` file for a scene document by what it holds, not by its name: it has at
least one of the top-level keys `viewport`, `background`, `camera`, `lights` and `nodes`, and none of
a project's, such as `composition` or `settings`. It does not start on a file that is missing or is
not a JSON object. It opens `http://localhost:1420`, and the picture changes when you save the file.
When the file cannot be drawn, even because it stopped being JSON, the page keeps the last good
picture and shows the error over it. A model file that appears or changes is drawn too. The picture is
at most 1920 pixels on its longer side.

The studio listens on `127.0.0.1` and refuses what a web page from elsewhere could send (see
[the trust model](cli.md#trust-model)), so other web pages cannot read your scene. A program can read
the same state, and [the CLI guide](cli.md#scene-mode) describes the WebSocket:

| Request | Answer |
|---|---|
| `GET /api/scene` | `{revision, error, width, height, has_frame}`; `revision` grows with every change |
| `GET /api/scene/frame.png` | the last good picture, or 404 before there is one |
| `GET /api/scene/path.png` | the same scene path traced, at most 1280 pixels on its longer side |

The **Path traced** switch shows `path.png` after every save. Only the studio's own page, or a
program that is not a browser, can ask for it. The route takes `?backend=cpu`,
`gpu-bvh` or `metal-rt` (the fastest that starts without it) and `?spp=` from 1 to 1024 (16 on the
CPU and 64 on a GPU without it). The response names the backend in `x-render-backend`. A scene that
cannot be path traced answers 422 with the reason, which the page shows over the preview.

[`examples/scene3d/cup-table-lamp.json`](../../examples/scene3d/cup-table-lamp.json) is a scene to
start from.

### MCP server

The server is not published on crates.io, so build it from a checkout of this repository:

```bash
cargo build --release -p rust-motion-mcp                  # path tracing on the CPU
cargo build --release -p rust-motion-mcp --features gpu    # also gpu-bvh
cargo build --release -p rust-motion-mcp --features metal  # also metal-rt, on macOS
```

It speaks MCP over standard input and output, so give your client the path of
`target/release/rust-motion-mcp` as the command. The folder it is started in is its media root: a
`gltf` path must lie inside it, and `scene3d_export` writes only inside it.

| Tool | Arguments |
|---|---|
| `scene3d_render` | `max_side` (64 to 4096, default 1280); `renderer`: `preview` (default) or `path`; with `path`, `backend` (the fastest that starts), `spp` (1 to 4096, default 64) and `denoise` |
| `scene3d_export` | `output_path`, a new `.png` or `.mp4` file; `backend`, `spp`, `max_side`, `denoise`; for a video `duration` (up to 60 s, default 4), `fps` (1 to 60, default 30) and `orbit_deg` (default 360) |

`scene3d_export` never overwrites a file. It renders every frame before it answers.

## Not implemented

These parts of #249 are not implemented:

- Occlusion fractions and object-ID masks.
- Intent-level animation (`turntable`, `orbit`, `move_to`, `follow_path`).
- `align`, `distribute`, `array` and `look_at`.
- A Rhai builder.
- Mesh-level collision.
- A constraint solver.

The issue also asks to measure whether this interface needs fewer tokens and edit iterations than
the screen-space Rhai 3D functions. That comparison has not been run, so this page makes no
efficiency claim.
