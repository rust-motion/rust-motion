# Agent-first 3D: truthful pixels, an intent layer, and math as input

Status: **proposed, not approved**. Date: 2026-12-25. Code references are to commit `ce282127`.

Statements marked "exists" describe current behaviour. Everything else is to be built: nothing
in this design has been implemented or benchmarked. Related issues: #193 (roadmap), #249
(agent 3D), #200 (real-time 3D), #202 (animation).

## 1. Intent

Rust Motion should become a 3D rendering engine that an AI agent can drive to good results
without doing the math. The agent states what is in a scene, how the parts relate, what happens
over time and, for mathematical content, the formulas. The engine computes the numbers, renders
them with a deterministic CPU reference renderer and a matching GPU path, and reports facts
measured by the same rasterization code that draws the picture.

This reads "math-heavy 3D animation is hard for agents" as: coordinates, rotations, camera math
and timing are what agents get wrong. Formula-driven visualisation is included as a second,
smaller part (see decision 1 in section 17).

The work extends the existing #249 scene document. It is not a second scene format or solver.

## 2. Starting point

Exists: `Scene3D` (scene graph, camera, lights, materials, instancing), a versioned JSON scene
document with `place.on`, `place.next_to`, `camera.frame`, `inspect`, atomic patches, typed
errors, three MCP tool handlers, and `Scene3DEmitter` (Rust only).

A probe rendered the document path with the software renderer. Defects that shape the plan:

| Defect | Where |
|---|---|
| Painter's sort by average face depth, no depth buffer. A table top paints over the objects standing on it, while `inspect` reports them in frame. | `scene3d/software_render.rs:185-190` |
| A face with any vertex behind the near plane is dropped. A 5 m floor draws nothing; a 4 m floor draws. | `software_render.rs:112-137` |
| `metallic` and `roughness` change no pixels. `Unlit` materials are lit. Every face gets a dark outline. | `software_render.rs:162-178, 238` |
| Faces smaller than a fixed threshold get a fake normal, which matters for meter-sized scenes. | `mesh3d.rs:52` |
| An out-of-range face index panics the renderer. | `software_render.rs:123` |
| No animation, preview image or video for a document through the CLI, MCP or scripting. The Rust API can emit a resolved scene with a turntable. | `composition/src/scene3d.rs` |
| The MCP server cannot be launched by a user: the crate is `publish = false`, has no binary and no CLI subcommand. | `crates/mcp/Cargo.toml` |
| The document version is checked after the strict parse, so a newer document that uses new fields fails as `parse`. | `scene3d/document/resolve.rs:582` |

The GPU path repeats the same painter algorithm (`wgpu_backend/compile/nodes.rs`, from line
967). It is unreleased: v1.3.0 has no `Scene3D` code there.

## 3. Goals, non-goals, anti-goals

Goals:

1. Correct pixels, and facts that agree with them.
2. One document that covers time: shots, relational actions, expectations.
3. A good-looking result without numeric art direction.
4. Geometry from formulas, with labels and equations tied to it.
5. PNG and MP4 output from the CLI, MCP and Rust.
6. A measured GPU route toward 8K and high frame rates.
7. A measured benefit for agents, including against tools they already write well.

Non-goals: CAD and B-Rep (#193), an interactive editor or modelling tool, a general constraint
solver, physics, rigging and IK (#202), a node graph (#198), a geometry kernel (#194) and path
tracing (#201). The frame plan of section 7 is where the last four can attach later.

Anti-goals, any of which makes the result a failure:

- Facts and pixels computed by different projection or coverage code.
- Silent defaults, clamps or placeholders (today unsupported geometry draws a 100-unit cube).
- Changing what the author asked for in order to pass a check.
- A speed or efficiency claim without a reproducible measurement.
- Font, texture or HDRI files in the repository.
- A general scripting language inside the document.

## 4. Constraints

- The CPU reference renderer defines correct output ([ADR 0001](../../adr/0001-cpu-reference-renderer-is-the-test-oracle.md)).
- Same bytes on the three CI operating systems, and under random seek.
- MIT or Apache compatible dependencies (`deny.toml`). wgpu stays the GPU layer. MSRV 1.92.
  The wasm32 check keeps passing.
- `Unreleased` already contains breaking changes, so the next release is major. The 3D public
  types released in 1.3.0 are exhaustive structs and enums.
- The CLI exit-code contract and the legacy screen-space Rhai 3D functions do not change.

## 5. What other tools and studies show

Ideas are reimplemented. No engine becomes a dependency.

| Source (license) | Idea taken |
|---|---|
| Manim CE, Motion Canvas (MIT) | functions as geometry, draw-on, sequence and relative timing |
| model-viewer (Apache-2.0), drei `Stage` (MIT) | intent framing, stable orbit distance, contact shadow, default stage |
| three.js `RoomEnvironment` (MIT) | studio environment generated in code |
| Filament (Apache-2.0) | metallic-roughness shading and exposure |
| Khronos PBR Neutral (Apache-2.0) | tone mapping |
| BOSL2 (BSD-2-Clause) | named anchors |
| MoVer (Apache-2.0) | checkable motion predicates, and the controls needed to measure feedback |

GSAP, Cinemachine and ToricCam are not permissively licensed: ideas only, no code.

Findings from the literature that drive the design. Each is the authors' own evaluation. Only
VibePrevisBench evaluates 4D scenes with camera moves, and it measures the reproduction of
reference videos:

- Relations solved by the engine beat model-written coordinates (Holodeck: layout MRR 0.706
  against 0.364).
- A model reviewing its own renders is unreliable. In VibePrevisBench, runs that claimed a
  match were no more accurate.
- Structured diagnostics help, but less than headline numbers suggest. On MoVer's 2D tasks,
  retrying without feedback reached 71.0%, pass/fail feedback 77.9% and detailed reports 93.6%.
- Camera intent drifts to the common case: in VibePrevisBench only 4% of reference orbits
  stayed orbits.

## 6. Approaches

Four designs were written independently and scored by three reviewers (agent success,
engineering, picture and performance).

| Approach | What it gives | What it costs | Scores |
|---|---|---|---|
| Authoring first: timeline and verdicts on the document, minimal renderer fixes | Attacks the measured agent failures; early video | Output stays flat for most of the plan | 7.5, 7.5, 4 |
| Renderer first: tiled CPU renderer with PBR and shadows, then time | Best picture soonest; strong CPU/GPU parity | Agent features arrive late | 5.5, 6, 8 |
| One vertical slice (parts explainer) | Very testable | A genre compiler, not a 3D engine | 6, 5.5, 5.5 |
| Geometry kernel and node graph first (#194, #198) | Follows the roadmap's critical path | About 11-12k lines before a good picture, by its own estimate | 4.5, 4.5, 3.5 |

A fifth option, rendering through an existing engine (Bevy, three.js in a browser, a Blender
bridge), was not prototyped. It breaks the CPU oracle and cross-OS determinism, and facts would
not come from the code that draws the pixels. It stays only as a comparison arm in section 15.

**Recommended: one frame plan, two tracks.** Fix the release window and the pixels first, then
run an agent track (A) and a pixel track (P) over the same document and the same frame plan.
It combines the two highest-scoring designs, which are complementary.

## 7. Architecture

```text
 front ends   JSON file + CLI `scene3d`      MCP scene3d_*      Rust API
                          \                       |               /
 intent          Scene3DDocument v1 | v2   <---  atomic patch ops
                          |  validate, resolve relations, build static geometry
 shot            CompiledScene   (immutable: meshes, tracks, camera track, schedule)
                          |  sample(t): pure, any order
 frame           Scene3D (existing type)  +  2D overlay nodes (labels, equations)
                          |  lower
 plan            FramePlan   (crate-private: draws, lights, shadow view, camera, display)
                        /                       \
 pixels        CPU raster (reference)        wgpu 3D pass (compared with CPU)
                  |          \
                  |           ids + coverage -> facts -> diagnostics -> report
                  v
            premultiplied layer -> existing 2D compositor -> existing PNG / MP4 encoders
```

Lowering boundaries:

1. **Document to `CompiledScene`.** Ids, relations and verbs end here. Every failure is a typed
   error naming the id and the field.
2. **`CompiledScene` to `Scene3D` at time t.** Numbers only. No state is carried between frames.
   Formula shapes travel as a new indexed triangle-mesh variant with normals
   (`Geometry3D::TriMesh`), shared by `Arc` between frames.
3. **`Scene3D` to `FramePlan`.** The only projection code. Both backends consume it, which
   removes today's duplicate. #194 and #201 plug in here later.

Modules, with no new crate:

```text
crates/rasterizer/src/scene3d/
  mesh.rs, plan.rs            new: TriMesh, lowering
  raster/                     new: clip, tile, shade, display, shadow, probe
  software_render.rs          keeps the public signature, becomes an adapter
  document/                   existing schema, resolve, patch, inspect (extended)
    timeline.rs, shapes.rs, expr.rs, check.rs, overlay.rs   new
crates/rasterizer/src/wgpu_backend/scene3d/     new (P1)
crates/composition/src/scene3d.rs               + document emitter
crates/cli/src/scene3d.rs                       new
crates/mcp                                      + tools, + a way to launch it
```

The code stays in `rasterizer` because it needs `Vec3`, `Mat4`, `Color` and rayon; a lower crate
would force a type move and a release-order change. Its imports stay narrow so #169 or #194 can
extract it.

## 8. Document format

Version 1 documents keep their meaning: same transforms, same camera, same plain look. New
fields are accepted only with `"version": 2`. Version 2 grows additively by milestone. The
version is read before the strict parse, and an unknown field in a v2 document is reported as
`unsupported_field` with the field name and the engine version.

### 8.1 Relational example

"Carry the saucer and its cup from the left of the table onto the book, without hitting the
vase. A wide shot, then a closer one that drifts around the cup." The author writes sizes,
insets, times and view angles, and no positions.

```json
{
  "version": 2,
  "viewport": { "width": 1920, "height": 1080 },
  "background": "#dfe6ee",
  "nodes": [
    { "id": "floor", "shape": { "type": "plane", "width": 4, "depth": 4 },
      "material": { "color": "#b8b2a8" } },
    { "id": "table", "shape": { "type": "box", "size": [1.2, 0.75, 0.8] },
      "material": { "color": "#8b5a2b" }, "place": { "on": "floor" } },
    { "id": "book", "shape": { "type": "box", "size": [0.24, 0.05, 0.18] },
      "material": { "color": "#2c3e50" },
      "place": { "on": "table", "anchor": "right", "inset": 0.18 } },
    { "id": "vase", "shape": { "type": "cylinder", "radius": 0.06, "height": 0.26 },
      "material": { "color": "#2e86c1" }, "place": { "on": "table" } },
    { "id": "saucer", "shape": { "type": "cylinder", "radius": 0.07, "height": 0.012 },
      "material": { "color": "#ecf0f1" },
      "place": { "on": "table", "anchor": "left", "inset": 0.18 } },
    { "id": "cup", "shape": { "type": "cylinder", "radius": 0.045, "height": 0.1 },
      "material": { "color": "#c0392b" }, "place": { "on": "saucer" } }
  ],
  "timeline": {
    "fps": 30,
    "shots": [
      { "id": "wide", "duration_s": 2,
        "frame": { "targets": ["table", "vase", "saucer", "cup"], "margin": 0.1,
                   "azimuth_deg": 0, "elevation_deg": 20 } },
      { "id": "hero", "duration_s": 2, "orbit_deg": 30,
        "frame": { "targets": ["cup", "saucer", "book"], "margin": 0.2,
                   "azimuth_deg": 60, "elevation_deg": 20 } }
    ],
    "actions": [
      { "id": "carry", "node": "saucer", "verb": "move", "to": { "on": "book" },
        "at_s": 0.5, "duration_s": 1.2 }
    ]
  },
  "expect": [
    { "id": "landed", "check": "on", "node": "saucer", "support": "book",
      "at": { "end_of": "carry" } },
    { "id": "cup_seen", "check": "visible", "node": "cup", "min_fraction": 0.9 },
    { "id": "vase_safe", "check": "clear", "a": "cup", "b": "vase" }
  ]
}
```

The engine derives: the saucer starts at x = -0.35 and ends at (0.3, 0.806, 0). The cup has no
action of its own; it rides the saucer and ends at y = 0.862. The straight path would pass
through the vase (top at 1.01 m), so the engine lifts the pair over it and reports that it did.

### 8.2 Formula example

A flat plane bends into a saddle, two cross-sections are drawn on it, a point and an equation
appear, and the camera orbits.

```json
{
  "version": 2,
  "viewport": { "width": 1920, "height": 1080 },
  "background": "#101218",
  "look": "studio",
  "params": { "a": 0.0 },
  "nodes": [
    { "id": "saddle",
      "shape": { "type": "height", "y": "a*(x^2 - z^2)", "x": [-1, 1], "z": [-1, 1],
                 "segments": [96, 96] },
      "material": { "color": "#4682b4", "preset": "satin" },
      "place": { "on": "ground", "gap": 0.1 } },
    { "id": "axes", "parent": "saddle",
      "shape": { "type": "axes", "x": [-1.2, 1.2], "y": [-0.7, 0.7], "z": [-1.2, 1.2],
                 "tick": 0.5 } },
    { "id": "up_cut", "parent": "saddle",
      "shape": { "type": "curve", "x": "s", "y": "a*s^2", "z": "0", "s": [-1, 1],
                 "radius": 0.012 },
      "material": { "color": "#ffd700", "preset": "metal" } },
    { "id": "down_cut", "parent": "saddle",
      "shape": { "type": "curve", "x": "0", "y": "-a*s^2", "z": "s", "s": [-1, 1],
                 "radius": 0.012 },
      "material": { "color": "#ff6347" } },
    { "id": "point", "shape": { "type": "sphere", "radius": 0.05 },
      "material": { "color": "white" },
      "place": { "at": "saddle", "param": [0, 0] } }
  ],
  "overlays": [
    { "id": "equation", "type": "math", "tex": "y = a(x^2 - z^2)", "anchor": "top_left" },
    { "id": "point_label", "type": "text", "text": "saddle point",
      "anchor": { "node": "point" } }
  ],
  "timeline": {
    "fps": 30,
    "shots": [
      { "id": "build", "duration_s": 5,
        "frame": { "targets": ["saddle", "axes"], "margin": 0.1,
                   "azimuth_deg": 35, "elevation_deg": 40 } },
      { "id": "tour", "duration_s": 5, "orbit_deg": 90,
        "frame": { "targets": ["saddle", "axes"], "margin": 0.1,
                   "azimuth_deg": 35, "elevation_deg": 40 } }
    ],
    "actions": [
      { "id": "bend", "verb": "param", "name": "a", "to": 0.6, "at_s": 1, "duration_s": 2 },
      { "id": "draw_up", "node": "up_cut", "verb": "draw", "after": "bend", "duration_s": 1 },
      { "id": "draw_down", "node": "down_cut", "verb": "draw", "with": "draw_up",
        "delay_s": 0.5, "duration_s": 1 },
      { "id": "mark", "node": "point", "verb": "enter", "style": "grow",
        "after": "draw_down", "duration_s": 0.4 }
    ]
  },
  "expect": [
    { "id": "point_seen", "check": "visible", "node": "point", "min_fraction": 0.5,
      "during": { "shot": "tour" } },
    { "id": "up_seen", "check": "visible", "node": "up_cut", "min_fraction": 0.5,
      "during": { "shot": "tour" } },
    { "id": "down_seen", "check": "visible", "node": "down_cut", "min_fraction": 0.5,
      "during": { "shot": "tour" } }
  ]
}
```

Derived schedule: `bend` 1.0-3.0 s, `draw_up` 3.0-4.0 s, `draw_down` 3.5-4.5 s, `mark`
4.5-4.9 s, 300 frames. The lowest the surface reaches is -0.6 m in its own space, so it is
placed with its origin at y = 0.7 from the first frame and does not jump as it bends.

The elevation matters. Throwaway ray casters over this geometry (not the engine) show that at
25 degrees the point and `down_cut` are completely hidden during part of the tour (0.00). At 40
degrees the point is fully visible and the worst fractions of `up_cut` and `down_cut` are about
0.8 and 0.7. That is the kind of mistake the checks must catch.

### 8.3 Rules

**Ids.** Nodes, overlays, shots, actions and `expect` entries share one namespace, and all of
them require an id. `ground` is reserved. Unknown ids and fields are errors that list the
nearest valid names.

**Ground.** The plane y = 0. It is a placement target, not drawn by the `plain` look; the
`studio` look draws shadows on it.

**Placement.**

- `on`: rest on the top of a node or `ground`. Optional `anchor` (`center` default, `left`,
  `right`, `front`, `back`, `back_left` and the other corners), `inset` (metres from the named
  edge to the node's footprint), `gap`, `offset` (as in v1).
- `next_to`: as in v1.
- `at`: rest on a curve or surface at `param`, given in the shape's own variables (`s` for a
  curve, `[x, z]` for a height field, `[u, v]` for a surface). The node's support is along the
  surface normal, and it follows the surface.
- `parent`: transform is relative to the parent, which it inherits (translation, rotation,
  scale). A node with a parent cannot also use `on` or `next_to`. A parent's bounds do not
  include its children; a framing target includes its descendants.
- A shape that changes over time is placed by its bounds over the whole timeline.
- `look_at: "<id or point>"` sets orientation.

**Directions** are world axes. Reports add what the camera sees ("cup is screen-left of vase"),
and the `screen` check tests it.

**Shapes added:** `height`, `surface` (x, y, z over u, v), `curve` (swept tube), `arrow`, `axes`
and `repeat` (grid, ring, along a curve). Surfaces are double-sided.

**Expressions** are a closed grammar: numbers; `+ - * / ^` with `^` binding tighter than unary
minus; parentheses; `sin cos tan asin acos atan atan2 sinh cosh tanh sqrt abs sign exp ln log10
min max floor ceil round fract clamp mix`; `pi`, `tau`; `params`; the shape variables; `t`
(seconds); and `i`, `n` inside `repeat`. No assignment, loops or recursion. A non-finite value,
or `clamp` with `lo > hi`, is a typed error naming node, field and variable values. Normals come
from forward-mode derivatives; degenerate points (poles) average their neighbours. Tube frames
are rotation-minimising, seeded from the world axis least parallel to the first tangent.

**Timing.** At most one of `at_s`, `after`, `with`, plus `delay_s` and `duration_s` (default
0.6 s). `after` and `with` name an action or a shot. With none, an action follows the previous
one. Times round up to the next frame. The resolved schedule is echoed back; nothing is clamped,
and an action past the end of the last shot is an error.

**Verbs** (closed set). Easing is `in_out` (cubic) by default; also `linear`, `in`, `out`.

| Verb | Parameters | Notes |
|---|---|---|
| `move` | `to`: `{on}`, `{next_to}`, `{at}` or `[x, y, z]`; `path`: `auto`, `straight`, `lift` or `{along: <curve id>}` | A destination is evaluated against the target's pose at that time. `{at}` and `along` arrive with A3 |
| `turn` | `axis`: `x`, `y` or `z`; `degrees` | Signed; full turns are kept |
| `scale` | `to`: number or `[x, y, z]` | Factor of the authored size |
| `fade` | `to`: 0 to 1 | |
| `enter`, `exit` | `style`: `grow`, `fade` or `drop` | The node is absent before `enter` and after `exit` |
| `draw` | | Curves, arrows and axes; absent before it starts |
| `param` | `name`, `to` | Animates a value in `params` |

Two actions writing one property at the same time is an error naming both.

**Shots** are sequential, with hard cuts.

- `frame`: `targets`, `margin`, and either a v1 `view` or `azimuth_deg` and `elevation_deg`.
  Azimuth 0 puts the camera on +Z, 90 on +X. Elevation is positive above, limited to
  -85..85. Up is +Y.
- Or `position` and `target`. `orbit_deg` adds to the azimuth over the shot. `to` gives an end
  framing: angles interpolate linearly, distance logarithmically, the aim point linearly.
- With shots present a top-level `camera.frame` or `camera.position` is an error. Without a
  timeline, a v2 document is a single frame at t = 0 with the v1 camera rules.

**Riders.** A node placed `on` a support is carried rigidly by it until it has its own action
that moves it. After `move` to `{on: X}` it becomes a rider of X.

**Swept bounds** are boxes swept per time interval or path segment, compared at matching times,
never one union box over the whole motion (which would make the lifted carry contain the vase).

**Paths.** `auto` takes the straight line unless the swept bounds of the moving group hit a node
that is not moving during the action (contact with the start and end supports within 0.1 mm does
not count). It then goes up, across and down, clearing the tallest obstacle in the corridor by
2 cm, and reports the choice. If the lifted path also hits something, compilation fails with the
typed error `path_blocked`; there is no fallback. An author who writes `straight` gets that path,
and any overlap is reported. Simultaneous movers are not planned around each other; their overlap
is reported.

**Overlays in time.** An overlay anchored to a node inherits the node's presence and opacity. A
screen-anchored overlay is always shown. There are no overlay actions.

**Schemas named but not detailed here** (`repeat`, `arrow`, `axes`, the `drop` style, overlay
anchors and text style) are fixed in ADR 0010 and the JSON schema at the milestone that adds
each. Axes have no numeric tick labels at first.

**Checks** return `ok`, `fail` or `unknown`; `unknown` is not a pass. `during` is `all`
(default), `{shot}` or `{action}`; `at` is `{start_of}`, `{end_of}` or `{t_s}`.

| Check | Fields | Passes when |
|---|---|---|
| `visible` | `node`, `min_fraction` (0.75) | Visible fraction (section 9) is at least the minimum |
| `in_frame` | `node`, `min_fraction` (1.0) | Enough of the unclipped projection is inside the frame |
| `on` | `node`, `support` | Gap within 1 mm and footprints overlap |
| `clear` | `a`, `b`, `min_gap` (0) | Swept bounds never closer than the gap |
| `screen` | `a`, `b`, `relation`: `left_of`, `right_of`, `above`, `below` | Screen centres satisfy it |

Parent and child, rider and support, and `at` attachments are not reported as overlaps.

**Derived checks** run without being written (A5). A node's own riders and descendants do not
count as occluding it here, and `axes`, `arrow` and `curve` shapes are exempt from them.

| Code | Fires when | Severity |
|---|---|---|
| `target_hidden` | A framing target is less than 0.25 visible during its shot | warning |
| `target_out_of_frame` | A framing target is partly outside the frame during its shot | warning |
| `move_unsupported` | A `move` to `{on}` does not end within 1 mm of the support | error |
| `moving_overlap` | Swept boxes of two non-exempt nodes intersect while either moves | error |
| `fast_motion` | A node or the camera crosses the frame faster than 3 frame widths per second | warning |

A node resting on nothing is reported as a fact, never as a diagnostic.

## 9. Agent surface

| CLI (`rust-motion scene3d ...`) | MCP | From |
|---|---|---|
| `check FILE.json` | `scene3d_create`, `scene3d_apply`, `scene3d_inspect` (exist), `scene3d_check` | M2, A5 |
| `preview` (stills, then a labelled contact strip) | `scene3d_preview` (image content) | M2, A1 |
| `render -o out.mp4` | `scene3d_render` | A1 |
| `schema` | the schema as an MCP resource | M2 |

- The CLI works with any agent that can run a command. Exit codes: 0 the check ran (`ok` is in
  the JSON), 1 render failed, 2 bad arguments, 4 invalid document, or errors found with
  `--deny error`. Asset paths resolve from the document's directory under the existing media
  sandbox. `--fps` overrides the document, and facts are recomputed.
- MCP rendering writes only inside the media root (no symlinks, no overwrite unless asked,
  bounded frames and pixels). Above the bound, the error names the CLI command instead.
- Patch ops extend the seven that exist: `add_action`, `add_shot`, `add_expect`, `set_param`;
  `set` and `remove` work on any id. `apply` returns cleared, introduced and remaining
  diagnostics, matched by (code, source, nodes).
- Reports are small by default: verdict, schedule, shot cameras, grouped diagnostics. Full node
  facts on request. Today a 688-node scene produces 445 KB.
- The Rust emitter, and a Rhai `scene3d(document, x, y, w, h, t)` call (A4), place a scene in the
  2D timeline. A document compiles once, cached by content hash. A rectangle whose aspect does
  not match the viewport is a typed error, so framing and pixels cannot diverge.
- `crates/cli/skill/SKILL.md` teaches the loop: write, check, fix, preview, render.

**Visibility.** Probe at 480 pixels on the long side, at every output frame.
`visible_fraction` = pixels the node owns inside the frame / pixels the node alone would cover,
unclipped. Overlay boxes are drawn into the id buffer, so a label can hide a node. A surface with
effective alpha below 0.5 does not occlude; a node with effective alpha below 0.05 is not
visible. Below 16 probe pixels the result is `unknown`.

A diagnostic for the failing variant of section 8.2 (elevation 25; times are illustrative). A5
reports the measurement, the blocker and the authored fields involved:

```json
{ "code": "occluded", "severity": "error", "source": "point_seen", "nodes": ["point"],
  "by": ["saddle"], "t_s": [6.8, 7.9], "measured": 0.0, "limit": 0.5,
  "authored": ["tour.frame.elevation_deg", "tour.orbit_deg"] }
```

**Fix policy (A6).** A6 adds searched patch ops to diagnostics, as `fix` and `options`. A `fix`
may change only what the author left unset or `auto`, and is returned only after it was applied
to a copy, rechecked, cleared its diagnostic and added no error. A change to an authored value is
offered as a labelled `option` and left to the author.

## 10. Renderer (CPU reference)

1. **Mesh.** Indexed `TriMesh` with normals. Primitives and formula shapes have analytic
   normals; other meshes are welded by position, then angle-weighted with a crease split.
   Degeneracy is relative to edge length.
2. **Plan.** Nodes and instances become draws: mesh, model matrix, material, node index; camera,
   lights, shadow view, display settings.
3. **Clip.** Sutherland-Hodgman against the frustum with reverse-Z. Output is clipped to the node
   rectangle. The node's 2D affine transform is applied to projected vertices, so rotated and
   scaled groups rasterize at device resolution. Shared edges are clipped identically.
4. **Coverage.** 24.8 fixed-point vertices, `i64` edge functions, top-left rule, 4 samples at the
   standard Direct3D positions, per-sample `f32` depth, ties kept in submission order. 64x64
   tiles on rayon. Scratch belongs to the tile task, not a thread-local, because this nests
   inside frame-parallel rendering.
5. **Shade.** Per-tile visibility buffer; shade once per (pixel, triangle), attributes from the
   triangle plane equations so tile size cannot change a bit, evaluated at the first covered
   sample when the pixel centre is outside.
6. **Translucency.** After opaque geometry, sorted per triangle back to front, depth-tested
   without depth writes. A faded opaque node gets its own depth prepass. Intersecting
   translucent surfaces are reported as approximate.
7. **Resolve.** Average samples in the look's blend space, premultiplied, then encode. The layer
   composites once with the node opacity.
8. **Probe.** The same clip and coverage code, writing ids and per-node coverage.
9. **Framing.** The existing corner fit extended to any azimuth and elevation, over target
   bounds sampled at 60 Hz plus action boundaries (the same rule places changing shapes). An
   orbit uses the largest distance over the sweep, so the camera does not breathe.
10. **Overlay.** Labels project their anchor into 2D `Text` and `math_typeset` output. One side
    and offset per shot, so labels do not jump. No overlap is promised only when a candidate
    placement exists; otherwise `label_overlap` or `label_out_of_frame` is reported.

Two looks:

- **`plain`** (default, and all v1 documents): today's Lambert lighting computed in sRGB space,
  so existing scenes change only where they were wrong. Curved primitives are shaded smoothly
  per pixel (faceting counts as a defect), boxes and planes stay flat, and tessellation counts
  do not change. The difference is shown in the M1a images.
- **`studio`** (P2, opt-in): linear light; GGX metallic-roughness; a sky and ground gradient plus
  soft boxes as analytic lobes with a fitted environment term (no cube maps or lookup files);
  exposure fixed by the rig; PBR Neutral tone mapping; rounded box and cylinder edges at true
  size; one key shadow map fitted to shot-wide bounds with a fixed PCF kernel; ground shadow
  catcher and contact shadow; dithering. Flat backgrounds are composited after tone mapping,
  because PBR Neutral cannot reproduce every display colour.
  The rig applies when `lights` is absent. Authored lights replace its direct lights and keep its
  environment; the first directional light casts the key shadow, and with none there is no key
  shadow, with a warning. Presets are `matte`, `satin`, `gloss` and `metal`; explicit material
  values override them.

Existing features in the new rasterizer: `Wireframe` draws edges as screen-space quads with a
depth test; orthographic cameras clip and cull against an orthographic volume; instance colour
overrides stay; `BlinnPhong` has no colour field and stays white under the lights; `MatCap`
keeps its flat tint and `Skybox` keeps today's behaviour. The last three warn.

**GPU (P1).** A wgpu pass with its own colour and `Depth32Float` targets, 4x MSAA, meshes cached
by content hash, instance buffers. It runs as a pre-pass, like custom shaders, so 2D pipelines
never see depth. The CPU island also covers 3D nodes inside `Group` and `NullObject`.

**8K.** The CPU path holds one output frame (about 133 MB) plus tile buffers per task. On the
GPU, 4x colour and depth at 8K is about 1.1 GB with 8-bit colour (`plain`) and 1.6 GB with a
16-bit float target (`studio`), so it renders in bands above a stated budget.
Readback (about 8 GB/s for RGBA at 60 fps) and encoding are the likely next limits; measure them
before building GPU colour conversion. The native Metal executor has no 3D path.

## 11. Determinism and oracle

- Every transcendental on the document-to-pixel path uses `libm`, including 3D tessellation,
  rotation and camera math. The legacy screen-space path keeps its own math. `resolve` and
  `inspect` switch to the same meshes, and the inspect golden is regenerated with an explanation.
- No `mul_add`, reciprocal estimates, wall clock, accumulated time or unordered iteration.
  `t = frame / fps`.
- Oracles that are not the renderer: hand-computed pixels; a test-only ray caster for hit ids and
  visible fraction; closed-form vertex and normal checks; white furnace and analytic shadow
  footprint for `studio`.
- Invariance tests: 1 against N threads, tile 32 against 64, random seek against sequential,
  24/30/60 fps.
- Raw-pixel hashes and reports match on the three CI operating systems. A mismatch is a bug, not
  a reason to add tolerance. 2D overlay text keeps the existing golden tolerance until CI shows
  it is exact.
- ADR 0009 records the raster rules and the GPU tolerance. ADR 0010 records document
  versioning, the timeline and the expression grammar.
- Limits, as constants with typed errors: 10,000 nodes after `repeat`, 5 million triangles, 512
  segments per axis, 512-byte expressions, 120 fps, 600 s, 100 million expression evaluations per
  compile. Bounds of changing shapes are sampled at 60 Hz plus action boundaries; `sample(t)`
  returns an error for a non-finite frame. glTF ranges are checked, and the expression parser is
  fuzzed.

## 12. Crates, dependencies and semver

- No new crate. One new direct dependency, `libm` (MIT, already in `Cargo.lock`). One new
  internal edge, `rasterizer` to `rust-motion-animation`, which is already published earlier in
  the release order. SIMD or `unsafe` only after profiling.
- **M0, before the major release.** `#[non_exhaustive]` on an enum only allows new variants;
  adding a field to a struct variant still breaks. So mark both the enums and every struct
  variant that will grow (`ShapeSpec`, `LightSpec`, `PatchOp`, `Geometry3D`, `Material3D`,
  `Scene3DBackground`, `Light3DType`, `DocumentError`), and every public struct in `scene3d` and
  `scene3d::document` (including `Scene3D`, `Node3D`, `Transform3D`, the camera, light, material
  and instancing types, the document, report and resolved types). Add constructors.
  `ResolvedNode.mesh: Arc<Mesh3D>` becomes `geometry: Geometry3D`, so later mesh types do not
  break it.
- `non_exhaustive` does not allow changing a field's type, so M0 also makes `FrameSpec.view` and
  `NodeSpec.material` optional, with today's defaults applied at resolve time. An omitted view
  can then give way to azimuth and elevation (A1), and an omitted material on a glTF node can
  keep the file's materials (P3).
- `render_scene3d_software` returns `()`. M0 adds a fallible `try_render_scene3d_software` that
  the backends use; on invalid input the old function draws nothing and logs.
- `SceneNode` and `Mesh3D` fields do not change.
- Run `cargo semver-checks` with `--release-type minor` to list the breaks it detects, compare
  them with the declared list, and review by hand what it cannot detect (changed field and
  parameter types, for example). Releases 1.2.0 to 1.3.0 will still report a v2 document with
  new fields as `parse`.

## 13. Milestones

Recommended order: **M0, M1a, M1b, M2, A1, P1, P2a, A2, P2b, A3, A4, A5, P3, A6**. Each is
shippable on its own and runs L0 and L1. Each has its own committed fixtures; later features are
never needed to pass an earlier milestone.

| Id | Size | Delivers | Acceptance |
|---|---|---|---|
| **M0** Release window and input safety | S | Section 12 M0; version read before parse; validated face indices and glTF ranges | An out-of-range index panics on `main` and returns an error from the fallible entry point; malformed glTF built in code returns errors; a v2 document says `unsupported_version`; the semver list matches the declared list; no pixel change |
| **M1a** Correct visibility | M | `TriMesh`, clipping, depth, coverage, `Unlit` unlit, no outlines, unsupported geometry draws nothing and warns; `libm` tessellators; GPU painter path removed, 3D becomes a CPU island, with its conformance fixture, the backends doc and `CHANGELOG` updated | Fail on `main`, pass here: a 20 m floor crossing the near plane draws; a cup at the back of a table and a ball on a floor are visible; unlit red is (255,0,0); nothing outside the node rectangle; small triangles keep their normal; ray-caster agreement; before and after images approved |
| **M1b** Tiled reference renderer | M | MSAA, tiles, translucency, existing material and camera variants | Masked layer with 3D matches on CPU and GPU; thread and tile invariance; equal hashes on three OSes; wasm32 and 1.92 build; benchmarks at 720p to 8K before and after |
| **M2** Honest facts and eyes | M | Probe facts in `inspect`, floating-node and plane-crossing overlap facts, dropped glTF parts reported; CLI `check`, `preview`, `schema`; launchable MCP with preview; full CSS colour names | The probe's simple document becomes a PNG through CLI and MCP with no Rust; preview equals the reference frame; visible fraction within 0.03 of the ray caster; half-sunk ball reported; summary under 4 KB for the 688-node scene; schema rejects typo fixtures; baseline numbers committed |
| **A1** Shots and video | M | v2, shots, azimuth and elevation, orbit, `sample(t)`, document emitter, MP4 from CLI and MCP, strip preview; turntable rotates the scene, not each node | An orbit renders to MP4 with the built-in encoder; frame n alone equals frame n in sequence; same camera at 24/30/60 fps; targets stay in frame; bad output paths refused; v1 camera unchanged |
| **P1** GPU pass | M | The `plain` look on wgpu | 3D conformance fixture Native on lavapipe, WARP and Metal within the ADR tolerance; `--strict-gpu` renders 3D; render, readback and encode times at 1080p, 4K and 8K on a named adapter |
| **P2a** Studio shading, both backends | L | Linear light, GGX, environment, tone mapping, presets, edges | `metallic` and `roughness` change pixels; furnace bound; per-term CPU/GPU fixtures; maintainer approves a contact sheet of six scenes |
| **A2** Actions | M | `move` (to `{on}`, `{next_to}`, coordinates; `auto`, `straight`, `lift`), `turn`, `scale`, `fade`, `enter`, `exit`; timing; riders; anchors; `look_at` | Section 8.1 without `expect` renders; hand-computed poses per verb; the carry never overlaps the vase; a 0.1 s pass-through fixture is detected; a blocked-above fixture fails with `path_blocked`; cycle, unknown id, write conflict and overlong timeline give distinct errors |
| **P2b** Shadows, both backends | M | Key shadow, ground catcher, contact shadow | Sphere shadow matches the analytic footprint; decoded H.264 gradient checked for banding. If objects still look unattached, add analytic sphere and box occlusion |
| **A3** Math as input | M | Expressions, `params`, `height`, `surface`, `curve`, `arrow`, `axes`, `repeat`, `draw`, `param`, `parent`, `at`, `ground`, `move` to `{at}` and `along` | A committed variant of section 8.2 without `overlays` and `expect` renders; vertices and normals match closed forms; non-finite and over-limit inputs give typed errors; parser fuzzed; a tiled floor is one node |
| **A4** Labels and composition | M | Text and math overlays, Rhai `scene3d` | Seeded test: every label overlap or exit from the frame is either avoided or reported; one offset per shot; a missing glyph is an error; compile runs once for N frames |
| **A5** Verdicts | M | `expect`, the derived checks of section 8.3, diagnostic diffs | Sections 8.1 and 8.2 render with zero diagnostics; a defect corpus with one positive and one negative fixture per code; no false alarms on the clean set; equal reports on three OSes |
| **P3** Real assets | M | glTF node transforms, all primitives, factor materials, authored normals; no textures | A GLB built in code with a hierarchy and two materials renders with correct bounds; interleaved buffers read correctly |
| **A6** Verified fixes | S | The fix policy; built only if section 15 passes | Every fix clears its diagnostic, adds no error and touches no authored field; search order and cost cap fixed |

## 14. Risks

- #193 names #194 and #198 as the critical path; this spends effort on #249 and #200 first.
- Missing the major-release window freezes the 3D types until another major.
- Between M1a and P1, GPU renders draw 3D as a CPU island. That reverses, for a while, recent
  work that removed CPU fallbacks. The path removed draws wrong pictures and is unreleased.
- Pixels change for every `Scene3D` user in M1a.
- The CPU cost of 4x sampling and shadows at 4K and 8K is unknown.
- GPU parity at silhouettes and coplanar faces needs stated tolerances.
- An `ok` verdict covers only what was checked. Reports say so, and preview stays in the loop.
- Bounding-box overlap checks raise false alarms for rings, rotated and concave shapes;
  diagnostics say when they are bounds only.
- The expression grammar can creep toward a scripting language; ADR 0010 closes it.
- Visual quality has no independent reference; the gate is human judgement.
- The total is large. M0 to A1 already deliver correct pictures, honest facts and video.

## 15. Measurement plan

The agent benefit is a hypothesis (#249).

- At least 20 prompts, frozen before A1 starts: relational animation, camera, look and
  formulas, with a held-out set, some written by someone outside the implementation.
- Arms: A screen-space Rhai; B document plus previews; C plus pass/fail only; D plus
  diagnostics; E plus verified fixes; X what agents already write well (Manim CE for formula
  prompts, three.js for the rest), run outside the repository.
- At least 5 trials per prompt and arm, at most 4 revisions, pinned model ids.
- All arms are graded by a blind human against one written checklist. For document arms a
  separate script (per-frame transforms plus ray-cast visibility) is a second measure; it must
  catch injected defects and never uses the engine's checker.
- Report: pass at first try and within 4 revisions, revisions and tokens (images included) to
  pass, invalid-document rate, false `ok` and false alarm rates, blind visual preference kept
  separate from correctness, with confidence intervals.
- Gate, fixed before running, on arm D: keep investing in checks, and build A6, only if D beats
  both B and C by 15 points of pass rate, or cuts median tokens-to-pass by 30% with a pass rate
  no more than 5 points lower, and has a false `ok` rate under 5%. E is measured after A6. If X
  beats the document arms, publish that and reconsider the format.
- The evaluation is its own track: it gates A6 and any claim of an agent benefit, not the
  milestones. Prompts are frozen before A1 starts; baselines (A, B, X) run once M2 exists.
  M2 itself commits only performance, report-size and ray-caster baselines.

Performance: criterion benches and 3D scenes in `gpu_profile` from M1a; deterministic counters
(instructions, peak memory, CPU islands) gated by `scripts/ci/check_perf_budget.py`; A/B on one
machine with spread; frame-parallel video memory at 4K and 8K; GPU numbers from hardware adapters
only. Budgets are set from recorded baselines.

## 16. Postponed

Depth of field and motion blur (deterministic accumulation, after P2). Cube-map image-based
lighting, textures, UVs, normal maps, order-independent transparency, screen-space or
ray-traced occlusion. `align` and `distribute` (`repeat` covers regular layouts). Object-ID mask
output. Surface-to-surface morphing beyond animated params. Transitions other than cuts, audio
sync, springs and physics, rigging and IK. Lathe, extrusion and 3D text. A project-file 3D clip,
Python builders, USD, OTIO and glTF export.

## 17. Open decisions for the maintainer

Each has a default that the plan above assumes.

1. **What "math-heavy" means.** Default: spatial and camera math that agents should not compute,
   with formula visualisation second. If it mainly means mathematical visualisation, A3 and A4
   move ahead of A2 and the benchmark prompts change.
2. **Order against #193.** Default: this goes ahead of #194 and #198.
3. **What gates the next major release.** Default: M0 and M1a.
4. **How users get the MCP server.** Default: publish `rust-motion-mcp` (added to
   `.github/release-crates.txt` before the CLI) and add `rust-motion mcp`. The alternative is a
   binary built from source only.
5. **Budget for the LLM evaluation.** Default: not funded until you say so. Without it there is
   no go/no-go for A6 and no claim of an agent benefit; the other milestones do not depend on it.

## 18. Calls made without asking

- `plain` stays the default look; `studio` is opt-in, so no document changes pixels later.
- Version 2 grows additively and rejects unknown fields by name.
- World axes for directions; camera-relative facts in reports.
- A closed expression grammar instead of embedding Rhai.
- The legacy screen-space 3D functions are left alone.
- The GPU pass comes before the studio look, so shading is ported term by term.
