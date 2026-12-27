# Rust Motion 3D vocabulary and document rules

Status: **M1 slice implemented**, the rest **proposed**; the normative companion of
[the design](2026-12-25-agent-first-3d-design.md), called `design.md` below.
Date: 2026-12-25. Only the M1 words implemented by `crates/raytrace/src/document.rs` are live in
the engine; the jelly, glass, cluster and creature presets are fixed GPU ports, not document
words. Everything from M2 onward is not implemented.

Conventions, checked by `check_vocabulary.py`, which is kept with the design evidence outside the
repository:

- `M` is the milestone that first accepts a word. Before it, the word is `unknown_name`.
- **proto**: a constant read from a prototype. **(p)**: proposed, not taken from a prototype.
- A table after `<!-- words: group -->` defines words; a JSON block after `<!-- doc: name M# -->`
  is an acceptance document and may use only words of that milestone or earlier.
- Milestones are ordered M1, M2, M3, M4, M5, M6, M7, M8, M9a, M9b, M10, M11.

## 1. Document

<!-- words: key -->
| Word | M | Meaning |
|---|---|---|
| `version` | M1 | `2`. Read before the strict parse. Version 1 keeps its own fields |
| `viewport` | M1 | `width`, `height` |
| `seed` | M1 | default 1 |
| `look` | M1 | one look (section 7); default `plain` |
| `backdrop` | M1 | overrides the look's stage |
| `camera` | M1 | overrides the look |
| `nodes` | M1 | one 3D stage. `nodes` or `layers`, not both |
| `lights` | M4 | `rig`, `add` |
| `expect` | M4 | checks (section 10) |
| `timeline` | M6 | section 9 |
| `glints` | M7 | `{"on", "size": "hero"\|"large"\|"small", "count"}`, bound to a surface point and tracked |
| `layers` | M10 | layered 2.5D picture (section 8) |

<!-- words: node_key -->
| Word | M | Meaning |
|---|---|---|
| `id` | M1 | one namespace; `ground` is reserved; members are `group/child` |
| `shape` | M1 | exactly one of `shape`, `group`, `copy` |
| `material` | M1 | preset plus modifiers; a group's material is inherited |
| `arrange` | M1 | copies of the node or its members |
| `group` | M4 | members placed relative to each other, then handled as one object |
| `copy` | M4 | repeat another node or group |
| `extent` | M4 | overall size |
| `place` | M4 | at most one relation |
| `point` | M4 | `{feature: direction}` |
| `face` | M4 | turn about the vertical so the front looks at an id |
| `roll` | M4 | `{"clockwise_deg": n}` as the viewer sees it |
| `count` | M5 | copies of a group member |
| `ops` | M5 | section 4 |

## 2. Placement, pointing, size

With no `place` a node rests on the ground at the centre.

<!-- words: place -->
| Word | M | Form and fields |
|---|---|---|
| `on` | M4 | `{"on": id}`; `anchor` (`center`, `left`, `right`, `front`, `back`, `front_left`, `front_right`, `back_left`, `back_right`), `inset` (m), `seat`: `resting`, `ride`: `rigid` |
| `next_to` | M4 | `{"next_to": id, "side": left\|right\|front\|back, "gap": touching\|close\|apart\|far or m}` |
| `attach` | M4 | `{"attach": id, "side", "at": [u, v]}`; `at` is a fraction of the face, 0..1; `sink` (m), `align`: `upright`, `out` |
| `join` | M4 | `{"join": "id.feature", "my": feature}`: two named points coincide |
| `slot` | M4 | `{"slot": s, "depth": front\|mid\|back}`; `s` is `center` or `upper_`/`center_`/`lower_` + `left`/`center`/`right` |

`seat: nestled` (the support gets a dimple; needs a support built of signed distance fields) and
`ride: springy` start at M7. Elsewhere they are `invalid_value`.

- **Features:** `tip` (far or narrow end), `base`, `mouth` (open end), `face` (front), `top`,
  `top_back`, `top_front`, `bottom_back`, `center`.
- **Direction:** `up down front back left right` or a pair such as `down_front` (45 degrees), or
  `{"heading": front|back|left|right, "elevation_deg": -90..90}`, or `{"at": id}`.
- **Extent:** `tiny` 0.15, `small` 0.3, `medium` 0.5, `large` 0.7, `hero` 1.0 of the largest
  object, or `{"m": x}`, `{"frame_width": f}`, `{"frame_height": f}`. All shape dimensions are
  optional; defaults derive from `(seed, node id)`.
- Numbers an author may write are sizes, fractions, angles of direction, counts and seconds.
  There is no field that positions a shape at x, y, z.

## 3. Shapes

<!-- words: shape -->
| Word | M | Fields (values) and constants |
|---|---|---|
| `inflate` | M1 | `outline`, `puff`: `flat soft plump balloon`, `back`: `flat shallow full`. proto `balloon`/`shallow` = puff 0.98, back 0.62 on a 300-cell grid; cells derive from pixel size |
| `sphere` | M1 | |
| `box` | M1 | `size` [w, h, d] m, `edge`: `sharp soft round` |
| `cylinder` | M4 | `radius`, `height`, `edge`, `hollow`. Engine mesh of revolution |
| `cone` | M4 | `radius`, `top_radius`, `height`, `hollow` (wall = 4% of radius (p); `mouth` is the wide end). Engine mesh of revolution |
| `capsule` | M4 | `radius`, `length` |
| `rod` | M4 | `radius`, `length`, `from` (a feature) |
| `torus` | M4 | `radius`, `thickness` |
| `plane` | M4 | `size` |
| `lathe` | M5 | `profile`: `vase mug bowl bottle goblet`; `belly`, `neck`: `narrow medium wide`; `handle` bool |
| `quill` | M5 | `roll`: `tight open double ringed`. proto ribbon thickness 0.036, height 0.22..0.58 |
| `coil` | M5 | `turns` |
| `flower` | M5 | `petals`, `face` bool |
| `daisy` | M5 | `petals` |
| `rosette` | M5 | |
| `swirl_candy` | M5 | `stick` bool |
| `pill` | M5 | |
| `mould` | M7 | `flutes`, `twist`: `none gentle strong`, `foot`: `plain scalloped`. proto 14 flutes, twist 0.62 rad/unit, height 1.50, superellipse body, dimple radius 0.34 |
| `cherry` | M7 | `stem`: `curved straight` |
| `plate` | M7 | `rim`: `thin wide` |
| `gem` | M7 | `facets`: `few many` |
| `torus_knot` | M7 | `winds` [p, q] |
| `wavy_ring` | M7 | `waves` |
| `twisted_bar` | M7 | `twist` |
| `fluted_sphere` | M7 | `flutes`, `twist` |
| `extrude` | M8 | `outline`, `depth`: `shallow medium deep`, `edge` |
| `lift` | M8 | `svg`, `style`, `puff`, `depth`, `edge`, `stack`: `paint_order`, `parts` (section 6) |
| `string_lights` | M9a | `bulbs` |
| `character` | M9a | section 5 |

Outline = `{"name": ...}`, `{"text": "..."}` (built-in typeface) or `{"svg": "file.svg"}`.

<!-- words: outline -->
| Word | M | Fields |
|---|---|---|
| `heart` | M1 | filleted notch |
| `circle` `square` | M4 | |
| `star` | M4 | `points` |
| `flower` `scallop` `drop` `leaf` `moon` `cloud` `bolt` | M5 | `petals`, `lobes` |
| `text` `svg` | M8 | |

v1 `gltf` is rejected in version 2 (`asset_not_allowed`).

## 4. Operations, arrangements, materials

<!-- words: op -->
| Word | M | Fields |
|---|---|---|
| `blend` | M5 | `with`, `softness`: `crisp soft melted` (smooth-union k = 0.02, 0.08, 0.2 of the smaller extent (p)) |
| `carve` | M5 | `with`, `softness` |
| `paint` | M5 | `decal`: `blush belly spots stripes badge`; `where`: a feature |
| `twist` | M5 | `amount`: `gentle medium strong` |
| `mirror` | M5 | `across`, `axis`: `x y z` |

<!-- words: arrange -->
| Word | M | Fields and what the engine decides |
|---|---|---|
| `tile` | M1 | `pattern`: `brick`; `grid hex` (M5), `across`, `spacing`: `touching snug airy`, `jitter`: `none calm lively`, `bleed`. proto `snug` pitch 1.45 x 1.22 of the size; `lively` spin +-0.27 alternating +-0.11, tilt +-0.15, size 1.18 +-0.04 |
| `ring` | M5 | `around`, `on`, `count`, `sizes`: `even alternate`; radius from the host surface |
| `scatter` | M5 | `on`, `around`, `density`: `sparse medium dense`, `keep_clear`: directions |
| `cluster` | M5 | `heroes`, `mass`: `ball tall wide`, `density`, `loose`. proto golden-angle seeding, 400 relaxation steps, overlap 0.93, heroes in front |
| `pack` | M5 | `region`: `frame`, `sizes`: `mixed even`, `flows`: `[{"kind": swirl\|scroll, "slot", "arms"}]`; flows first, then largest gap first |
| `along` | M5 | `path` (`plate.rim`, a rod), `count` |
| `float` | M7 | `hero`, `spread`: `fill_frame compact`, `depth`: `flat layered`; no screen overlap, readable view per piece, honours `slot` |

<!-- words: assign -->
| Word | M | Colour order across copies |
|---|---|---|
| `neighbours_differ` | M1 | no two touching copies share a colour |
| `sequence` `random` `warm_cool` | M5 | |

Constants are roughness / f0 unless noted. There is no translucency or subsurface lobe; paper,
candy and plush are opaque.

<!-- words: material -->
| Word | M | Constants |
|---|---|---|
| `matte` | M1 | 0.7 / 0.03 (default material) |
| `candy` | M1 | proto 0.16 / 0.045 |
| `gloss` | M4 | 0.13 / 0.05 |
| `vinyl` | M4 | 0.34 / 0.045 |
| `satin` | M4 | 0.45 / 0.04 (p) |
| `metal` | M4 | metallic, roughness 0.35 (p) |
| `flat` | M4 | unlit colour (p) |
| `paper` | M5 | 0.60 wall, 0.48 cut edge / 0.03; fibre noise 0.20; per-piece shade 0.88..1.12 |
| `chrome` | M5 | 0.09 / 0.9, metallic |
| `pearl` | M5 | 0.16 / 0.08 with a view-dependent cosine-palette tint (declared stylisation) |
| `glass` | M5 | dielectric ior 1.50, smooth; `tint` |
| `jelly` | M5 | dielectric ior 1.36; absorption sigma = -ln(max(colour, 0.02)) x 1.5; `inner_glow` |
| `lamp` | M5 | emissive, strength 6 |
| `plush` `clay` `wood` | M9a | plush: relief 0.011*noise(46) + 0.005*noise(110); clay: 0.008*(noise(7)-0.3); wood: stripes |

<!-- words: material_modifier -->
| Word | M | Values and constants |
|---|---|---|
| `color` | M1 | CSS colour |
| `colors` | M1 | `{"palette", "assign"}`; `{"ramp", "along": "height"}` at M7; `"from_svg"` at M8 |
| `center_color` `inner_color` | M5 | CSS colour |
| `tint` | M5 | `clear ice lilac amber rose mint`. Absorption per unit (proto), in order: (0.03,0.025,0.015) (0.20,0.08,0.02) (0.10,0.20,0.03) (0.02,0.10,0.32) (0.02,0.24,0.10) (0.22,0.02,0.10) |
| `inner_glow` | M5 | `none soft bright`: emission inside a dielectric, 0, 0.35, 1.0 (p); shaped by density noise from M7 |
| `pattern` | M5 | object. `type`: `stripes dots swirl segments radial fade`, `scale`: `fine medium bold`, `color` |
| `iridescence` | M7 | `none subtle holographic`: weight 0, 0.16, 0.45 of an energy-conserving Airy film (film ior 1.9, thickness 130 + 260*noise nm; on jelly 120 + 220*noise + 90*height) |
| `dispersion` | M7 | `none subtle crystal prism`: Cauchy B = 0, 0.012 (p), 0.040, 0.052 |
| `particles` | M7 | `none glitter`: point reflectors inside the medium |
| `emission` | M7 | `none soft bright`: surface emission under the coat (the cherry), 0, 0.15, 0.5 (p) |

<!-- words: palette -->
| Word | M | Colours |
|---|---|---|
| `candy` | M1 | e9233f 1f8ff5 ffa514 7b3fe4 12b981 ff4f9a ffcc12 |
| `toy` | M5 | ff7416 ffb30f ffdc33 ff3d8f ff9fc0 e4142f 1f4fe0 46b4ff a982ff 4fdcae 35b53f fff0da |
| `pastel` | M5 | the `candy` colours mixed 50% with white (p) |
| `paper_bright` | M5 | f4543f ff8a1f f6bd16 f3e6cc 0f9d93 3aa0e3 1f4fc4 7a3a94 e8577f |
| `aurora` | M7 | ramp, linear RGB: (0.02,0.85,0.80) (0.10,0.30,1.00) (0.55,0.12,1.00) (1.00,0.16,0.50) (1.00,0.50,0.28); blend bands 0.08-0.36, 0.34-0.56, 0.56-0.80, 0.86-1.0 |
| `apricot` `raspberry` `custard` `pistachio` `spearmint` `cornflower` `lavender` `cocoa` `oat` | M9a | `characters/gen/src/palette.rs` (proto) |
| `teal_rose` `sandstone` `dusk` | M10 | colours in `collage_r4.rhai` (proto) |

## 5. Characters

`{"type": "character", "seed": 7}` is valid. Every field but `seed` is optional. Each field has
its own random stream; proportions are compiler constants. Fields marked "never seeded" default to
`none`, so adding them does not change what an existing seed draws.

<!-- words: character_field -->
| Word | M | Values |
|---|---|---|
| `personality` | M9a | `cheerful gentle curious brave mischievous sleepy shy grumpy` |
| `body_plan` | M9a | `bean buddy critter bird floater`; `robot cloud` (M9b) |
| `proportion` | M9a | `squat chibi toddler lanky` |
| `eyes` | M9a | `dot bead gloss sparkle half smile` |
| `mouth` | M9a | `none tiny smile open cat wavy fang beak` |
| `ears` | M9a | `none round pointed long floppy tuft fin`. A `fin` ear is a translucent jelly fin |
| `horns` | M9a | `none nub curl antenna single` |
| `accessories` | M9a | object. `head`: `none beanie cap flower sprout`; `helmet` (M9b). `face`: `none glasses`. `neck`: `none scarf bowtie`. `back`: `none backpack cape`. `torso`: `none armour` (M9b) |
| `display` | M9b | `skin screen`. `screen` draws the face on a screen (never seeded) |
| `holds` | M9a | `none swirl_candy`; `shield sword shield_and_sword` (M9b). Never seeded |
| `topper` | M9a | `none spring_bead` (never seeded) |
| `badge` | M9a | `none heart` (never seeded) |
| `material` | M9a | `vinyl plush clay wood` |
| `palette` | M9a | the nine character palettes |
| `pose` | M9a | `stand wave cheer sit peek hop think shy` |
| `seed` | M9a | integer |

The lookalike guard redraws only open fields and reports `lookalike_risk` when all were authored.
It is not a guarantee of originality.

## 6. SVG lift

<!-- words: lift_style -->
| Word | M | Result |
|---|---|---|
| `inflate` | M8 | balloon per visible filled region |
| `extrude` | M8 | slab with rounded or sharp edge |
| `paper` | M8 | cut sheets stacked by paint order |
| `tube` | M8 | strokes and outlines as round tubes |
| `quill` | M8 | paths as standing paper ribbons |

- usvg turns shapes, `use` and styles into filled and stroked paths; lifting works on those.
- The default stack clips each fill to its visible region; holes follow the fill rule; sharp
  concave corners are filleted. `parts` overrides style or material by element id (a group id
  covers its descendants). `colors: "from_svg"` keeps artwork colours.
- Paths resolve from the document's directory, which is the sandbox root; `..` out of it, absolute
  paths and external references are refused.
- Reported, never silent: `svg_text_ignored`, `svg_raster_rejected`, `svg_reference_blocked`,
  `svg_element_unsupported` (filters, masks, patterns), `thin_feature`.

## 7. Lights, camera, backdrop, looks

Rigs are scale independent. A directional softbox is a direction (x right, y up, z toward the
viewer), a half-size in tangent units and a radiance. An area softbox has its distance and size in
multiples of the stage radius R (bounding sphere of the framed targets) and a fixed radiance. So a
look's exposure is a constant; there is no metering.

<!-- words: rig -->
| Word | M | Softboxes (direction, half-size, radiance; "refl" = seen only in reflections) |
|---|---|---|
| `candy_studio` | M1 | proto: key (-0.55,0.62,0.56) 0.36x0.36 (5.4,5.0,4.5); strip (-0.30,0.42,0.86) 0.34x0.045 roll -0.55, 9, refl; catch (-0.80,0.16,0.58) 0.065, 30, refl; rim (0.72,-0.60,0.35) 0.55x0.10 roll 0.6 (4.0,4.8,6.2); sky (0.44,0.44,0.50), ground (0.34,0.28,0.27) |
| `studio` | M4 | (p): key (-0.5,0.7,0.5) 0.35x0.35, 4.5; fill (0.8,0.2,0.55) 0.5x0.5, 1.0; rim (0.3,0.5,-0.8) 0.4x0.08, 3.0; sky 0.5, ground 0.3 |
| `low_sun` | M5 | proto: sun (-0.62,0.55,0.52) 0.14 (27,23,18); fill (0.70,0.10,0.70) 0.55 (0.9,1.1,1.5); edge (0.35,0.85,0.30) 0.50x0.10 (3.0,2.2,2.6); sky (0.46,0.50,0.62), ground (0.24,0.22,0.27) |
| `toy_soft` | M5 | proto, `toys/src/cluster.rs`: area boxes (around, above deg, distance, size) (-36,54,12,6x6) fff2e4 5.0; (68,12,11,2.6x7) e4ecff 1.5; (155,42,9,6x2.5) ffd9ec 2.6 |
| `neon_stage` | M7 | proto, `jelly.wgsl` `env`: seven strips; key (-0.62,0.55,0.56) 0.16x0.34 at 7, cyan (0.93,0.22,-0.28) 6, magenta (-0.92,0.18,-0.36) 5, four fills 0.35..3 |
| `prism_strips` | M7 | proto, `jelly-glass/src/glass.wgsl`: thirteen softboxes and strips |
| `toy_dusk` | M9a | proto: (-40,36,9,4.2x4.2) ffe9d4 5.8; (62,14,8,1.6x5) cfe0ff 1.9; (145,30,7,2.2x3) ff8fc0 11; (-138,26,7,1.6x3) 8fd8ff 9 |

`lights.add` (M4): `{"from": heading, "height": low|level|high|top, "color", "size":
small|large|strip, "strength": fill|key|accent, "only": "reflections"}`.

<!-- words: camera -->
| Word | M | Values |
|---|---|---|
| `view` | M1 | `flat_lay`; `front three_quarter left right back top hero` (M4) |
| `lens` | M1 | `long normal`; `wide` (M4). Vertical angle: long 21 (proto), normal 35 (p), wide 60 (p) degrees |
| `tilt` | M1 | `none slight strong` = 0, 5.7, 24 degrees (proto) |
| `frame` | M4 | `{"targets": [ids], "margin": 0..0.5}`; default frames every node, or fills the frame for `bleed` and `pack` |
| `depth_of_field` | M4 | `none gentle shallow` |
| `focus` | M4 | a node id, optionally with a feature (id.feature) |
| `parallax` | M10 | `none gentle deep` |

<!-- words: backdrop -->
| Word | M | Geometry, shadows, alpha |
|---|---|---|
| `flat` | M1 | matte ground plane (roughness 0.33, f0 0.03) facing the camera in `flat_lay`, floor otherwise; receives shadows; colour gradient on the plane; sky from the rig; alpha 1 |
| `sweep` | M4 | floor, cove and wall; receives shadows; alpha 1 |
| `none` | M4 | no geometry; alpha is coverage; rig lights still light objects; `shadow_catcher: true` adds an invisible ground whose alpha is the blocked light fraction |
| `paper` | M5 | ground plane with fibre pattern; shadows; alpha 1 |
| `night` | M7 | camera-only gradient, no ground; alpha 1 |
| `black_mirror` | M7 | glossy floor that reflects objects but **not the lights** (declared stylisation), near-black camera sky; optional `halo` colour, a camera-only radial glow (declared) |

`colors` (one or two) and `blend` (`diagonal` M1; `vertical radial` M4).

<!-- words: look -->
| Word | M | Backdrop, rig, exposure, bloom, vignette |
|---|---|---|
| `plain` | M1 | `flat` grey, `candy_studio` without refl cards, 1.0, 0, 0 (p) |
| `candy_pop` | M1 | `flat`, `candy_studio`, 1.38, 0.35, 0.10, saturation 1.06 (proto) |
| `studio` | M4 | `sweep` grey, `studio`, 1.0, 0, 0.15 (p) |
| `paper_craft` | M5 | `paper` navy 1b2a4d/2e2048, `low_sun`, 1.55, 0.2, 0.20 |
| `toy_pastel` | M5 | `sweep` fbe9e4/f8e4ec, `toy_soft`, 1.12, 0.025, 0.32 |
| `jelly_night` | M7 | `black_mirror` with halo, `neon_stage`, 0.96, 0.62 (threshold 0.50), 0.10 |
| `crystal_night` | M7 | `night`, `prism_strips`, 1.15, 0.35, 0.14 |
| `toy_dusk` | M9a | `sweep` e8aeb2/8e74ab, `toy_dusk`, 1.08, 0.06, 0.32 |
| `vintage_print` | M10 | paper grade: lifted blue blacks, warm whites, grain, halftone, ragged margin |

Exposure and bloom values are proto and were tuned with each scene's own vignette formula; one
formula is used, `1 - v*r^2`, so vignette numbers are re-fitted at the milestone's look approval.
A look sets backdrop, lights, camera defaults and grade, never geometry or an authored material.

## 8. Layers and art (M10)

A layer has these keys; `art` or `nodes`, not both. A layer with `nodes` is a path-traced stage
over the layers behind it. Parallax factors of `depth`, back to front: 0, 0.25, 0.5, 0.8, 1.0 (p).

<!-- words: layer_key -->
| Word | M | Values |
|---|---|---|
| `id` `art` `nodes` `extent` `place` | M10 | |
| `depth` | M10 | `backdrop far mid near front` |
| `horizon` | M10 | `lower_third middle` |
| `cut` | M10 | `none clean torn` |
| `shadow` | M10 | `none soft` |

<!-- words: art -->
| Word | M | Fields (values); prototype constants |
|---|---|---|
| `rays` | M10 | `petals`, `rings`: `sparse medium dense`, `twist`: `none gentle strong`, `converge_on` (layer id), `colors`. proto 24 petals, 6.4 rings, spiral 0.30 |
| `landform` | M10 | `form`: `ridge arch mesa spires`, `surface`: `strata facets smooth`, `colors`, `window` (art seen through an arch). proto arch outline 41 points, opening 13 |
| `dusk` | M10 | `moon`: `none crescent full`, `ridges`, `stars` |
| `meadow` | M10 | `flowers` weights over `daisy poppy cornflower lupine cosmos coneflower paintbrush`, `density`, `drifts`: `none patches`, `stalks`. proto 19 depth rows |
| `eye` | M10 | `iris` colour, `rings`, `lashes`, `lid`: `open half`. **no prototype** |
| `motes` | M10 | `kind`: `seeds sparks petals dust`, `count` |
| `gradient` | M10 | `colors`, `blend` |
| `lift` | M10 | a flat SVG layer |
| `character` | M10 | a character layer (fields of section 5) |

## 9. Timeline (M6)

`timeline`: `fps`, `duration_s` or sequential `shots`, `loop`, `actions`. An action is
`{"id", "node", "verb", ...}` with at most one of `at_s`, `after` (action id), `with` (action id),
plus `delay_s`, `duration_s` (default 0.6), `ease` (`linear in out in_out`, default `in_out`
cubic), `stagger` `{"each_s", "order": left_to_right|from_center|random}`. Start and end round up
to whole frames; an action ending past the end of its shot is an error. Two writers of one
property at one time are an error. A node placed on a support rides it (moves rigidly with it).
Framing and visibility use swept bounds over the shot. `move.path`: `auto` (straight, or lift when
the straight path intersects something), `straight`, `lift` (clears by 2 cm); a blocked path is
`path_blocked`. In a loop, repeating verbs take whole `cycles` and frame N equals frame 0;
`move` and `enter` need `and_back`, else `not_loopable`.

Kinds: **transform** changes only the object's rigid or uniform-scale transform (motion blur
applies); **warp** applies the IR warp (no motion blur); **rebuild** regenerates primitives each
frame (no motion blur); **grade** changes intensity or a 2D kernel.

<!-- words: verb -->
| Word | M | Kind, fields and formula (t in s, T = duration, c = cycles) |
|---|---|---|
| `move` | M6 | transform. `to`: a placement; `path` |
| `turn` | M6 | transform. `spin` with `turns`, `front_moves`: `left right`; or `hinge`, `free_edge`, `degrees` |
| `scale` | M6 | transform. `to` |
| `fade` | M6 | grade. `to` |
| `enter` `exit` | M6 | `style`: `grow` (scale 0..1), `fade`, `drop` (from 1 extent above) |
| `bounce` | M6 | transform. height = a*abs(sin(pi c t/T)); `amount` = 0.1, 0.2, 0.35 of extent (p) |
| `bob` | M6 | transform. height = a*sin(2 pi c t/T), a = 0.03, 0.06, 0.1 of extent (p) |
| `sway` | M6 | transform. tilt about the base = a*sin(2 pi c t/T), a = 4, 8, 14 degrees (p) |
| `pulse` | M6 | transform. scale = 1 + a*sin(2 pi c t/T), a = 0.03, 0.07, 0.12 (p) |
| `look_at` | M6 | transform. turn the front toward `to` |
| `focus` | M6 | camera. `to`: `id.feature` |
| `wobble` | M7 | warp. shear x = A*H*sin(2 pi c t/T), shear z = 0.5*A*H*sin(2 pi c t/T + 1.9), squash y = 1 + s*sin(2 pi c t/T + 1.2); gentle A = 0.077, s = 0.045 (proto), medium x1.6, strong x2.4 (p) |
| `twinkle` | M7 | grade. glint and particle intensity |
| `pose` `wave` `blink` `hop` | M9a | rebuild. `to` (pose); `cycles`; `blink` closes for 0.12 s |
| `flow` `wind` `drift` | M10 | grade on art layers. `direction`, `amount`, `cycles` |

`blink` applies to the `eye` art from M10. `ride: springy` (M7): the rider follows the point of
its support that it rests on, 0.15 s late, with horizontal gain 1.15 (proto); it is a transform.
`shots[].camera`: `{"move": orbit|push_in|pull_out|pan_left|pan_right|drift, "amount":
slight|medium|strong, "and_back": bool}` (M6).

## 10. Facts, diagnostics, checks, patches

Three queries, all from the same prepared geometry, camera and intersection code as the picture:

| Query | What it runs | Gives | Cost bound |
|---|---|---|---|
| probe | one primary ray per pixel centre, long side 480 | ids, coverage, depth, per-node visible and in-frame fraction | no light transport |
| contact | 4096 deterministic surface samples per object against the other's BVH closest point or signed distance | gap, penetration depth | no rays |
| measure | fixed render: long side 160, 32 spp, CPU, fixed seed, not denoised, developed | per-id luminance and clipping | skipped by `--facts-only`, then its codes and checks are `unknown` |

Visible fraction = pixels the node owns / pixels it would cover alone and unclipped; below 16
probe pixels it is `unknown`; surfaces with alpha below 0.5 do not occlude. `contact` is tested
against an all-pairs brute force: |difference| <= max(0.5 mm, 1% of the smaller extent) on
fixtures.

A diagnostic is `{code, severity, source, nodes, measured, limit, t_s, authored, options}`. The
engine never changes an authored value. A suggested fix touches only unset or `auto` values and
is rechecked before it is offered (fixes are not scheduled in any milestone below).

<!-- words: diagnostic -->
| Word | M | Severity, query, threshold (p unless noted) |
|---|---|---|
| `unknown_name` `unsupported_version` `invalid_value` `limit_exceeded` | M1 | error, parse or resolve; `unknown_name` lists the nearest valid names |
| `conflicting_relations` `relation_cycle` | M4 | error, resolve |
| `floating` | M4 | warning, contact: gap > 1 mm and no arrangement allows it |
| `interpenetration` | M4 | error, contact: depth > 2% of the smaller extent outside `blend`, `seat`, `sink`, `cluster` |
| `hidden` | M4 | error, probe: a frame target or focus visible < 0.25 |
| `out_of_frame` | M4 | warning, probe: a target of a non-bleed frame has in-frame fraction < 1 |
| `low_separation` | M4 | warning, measure: median lightness difference across the silhouette < 8 L* |
| `clipped_highlights` | M4 | warning, measure: > 2% of subject pixels with a channel >= 254 |
| `crushed_shadows` | M4 | warning, measure: > 10% of subject pixels with every channel <= 2 |
| `focus_missed` | M4 | warning, probe and lens: blur circle at the focus feature > 1.5 px at final size |
| `arrange_incomplete` | M5 | error, resolve: fewer copies placed than asked |
| `not_loopable` `loop_seam` | M6 | error, resolve: frame N scene differs from frame 0 |
| `path_blocked` | M6 | error, contact along the path |
| `fast_motion` | M6 | warning, probe: screen speed > 3 frame widths per second |
| `moving_overlap` | M6 | warning, contact every 0.25 s |
| `over_budget` | M6 | warning: estimate above `--budget` seconds |
| `svg_text_ignored` `svg_raster_rejected` `svg_reference_blocked` `svg_element_unsupported` | M8 | warning, lift |
| `thin_feature` | M8 | warning, lift: a part narrower than one inflation cell or 2 px |
| `asset_not_allowed` | M8 | error, parse: `gltf` in version 2 (before M8 it is `unknown_name`) |
| `face_hidden` | M9a | error, probe: face features visible < 0.95 at sampled times |
| `accessory_conflict` | M9a | error, contact: penetration > 1% of character height outside a declared seat |
| `lookalike_risk` | M9a | warning, generator |

<!-- words: check -->
| Word | M | Pass rule; `ok`, `fail` or `unknown` (not a pass) |
|---|---|---|
| `visible` | M4 | probe: `min_fraction`, default 0.75 |
| `in_frame` | M4 | probe: fraction 1.0 |
| `on` | M4 | contact: gap <= 1 mm over `target` |
| `clear` | M4 | contact: `min_gap`, default 0 |
| `screen` | M4 | probe centroids: `relation` `left_of right_of above below in_front_of`, `target` |
| `focused` | M4 | as `focus_missed` |
| `separated` | M4 | as `low_separation` |

<!-- words: patch_op -->
| Word | M | Change |
|---|---|---|
| `add` `remove` `set` `place` `next_to` `frame_camera` | M4 | the existing ops in their version 2 forms (no `offset`, `position` or `set_camera`) |
| `add_expect` `set_look` | M4 | |
| `pin` | M5 | write a choice made from `sheet` |
| `add_action` `add_shot` | M6 | |
| `add_layer` | M10 | |

Other enumerated fields:

<!-- values -->
| Field | Values |
|---|---|
| `amount` of a verb or `twist` op | `gentle medium strong` |
| `camera.move` | `orbit push_in pull_out pan_left pan_right drift` |
| `camera.amount` (shot) | `slight medium strong` |
| `enter.style` | `grow fade drop` |
| `ease` | `linear in out in_out` |
| `stagger.order` | `left_to_right from_center random` |
| `direction` | `up down left right outward inward` |
| `gap` | `touching close apart far` |

## 11. CLI and MCP

`check --summary` prints counts, bounds and the ten most severe diagnostics as JSON of at most
4096 bytes. Exit codes reuse the CLI's: 0 success, 1 general failure, 2 bad arguments, 3 missing
dependency (`--backend gpu` or `--strict-gpu` with no usable adapter), 4 invalid document or
diagnostics at or above `--deny`, 5 timeout or cancelled. Version 1 documents are refused by
these commands with `unsupported_version` naming the version 1 route until M11.

<!-- words: command -->
| Word | M | Behaviour |
|---|---|---|
| `check` | M1 | `[--deny error\|warning] [--facts-only] [--summary]`; parse and resolve at M1, facts from M4; no `--deny`: exit 0 when the document is valid |
| `render` | M1 | `[-o PATH] [--backend native\|gpu] [--spp N] [--scale S] [--frame N]`; default path `<stem>.png` in the current directory; a timeline document renders frame 0 to `.png`, or the video to `.mp4` from M6. `gpu` arrives at M3; from then the default is a hardware GPU when one exists, else `native`, printed |
| `preview` | M3 | 0.5 scale, 32 spp, denoised; `--crop ID` (M4), `--strip N` (M6) |
| `sketch` `explain` `catalog` `schema` | M4 | flat-colour primary rays; resolved values with sources; vocabulary; JSON schema |
| `sheet` | M5 | `--vary id.field --count N`, a labelled contact sheet |
| `--estimate` `--resume` `--budget` | M6 | on `render`; `--estimate` times one band and exits |
| `svg` | M8 | part ids, colours, ignored items, thin features |
| `scene3d_catalog` `scene3d_check` `scene3d_explain` `scene3d_preview` `scene3d_svg` | M11 | MCP; `scene3d_preview` returns images; no MCP render, it returns the CLI command |
| `scene3d_create` `scene3d_apply` | M11 | accept version 2 documents |
| `scene3d_inspect` | M11 | kept, version 1 only |

## 12. Acceptance documents

<!-- doc: hearts M1 -->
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

<!-- doc: grouping M4 -->
```json
{ "version": 2, "viewport": { "width": 1920, "height": 1080 }, "look": "studio",
  "nodes": [
    { "id": "table", "shape": { "type": "box", "size": [1.6, 0.75, 0.9] }, "place": { "on": "ground" } },
    { "id": "chair",
      "group": [
        { "id": "seat", "shape": { "type": "box", "size": [0.45, 0.45, 0.45] } },
        { "id": "backrest", "shape": { "type": "box", "size": [0.45, 0.48, 0.04] },
          "place": { "join": "chair/seat.top_back", "my": "bottom_back" } } ],
      "place": { "next_to": "table", "side": "front", "gap": "close" }, "face": "table" },
    { "id": "chair2", "copy": "chair",
      "place": { "next_to": "table", "side": "back", "gap": "close" }, "face": "table" },
    { "id": "lamp", "shape": { "type": "cone", "hollow": true }, "place": { "on": "table" },
      "point": { "mouth": "down_front" } } ],
  "expect": [ { "id": "lamp_on_table", "check": "on", "node": "lamp", "target": "table" } ] }
```

The desk lamp that exposed the old "lean" ambiguity. Pass: rod tips within 1 mm of the joined
points, and the shade's mouth axis within 1 degree of (heading front, elevation -50).

<!-- doc: desk_lamp M4 -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "studio",
  "nodes": [
    { "id": "base", "shape": { "type": "cylinder", "radius": 0.11, "height": 0.03 },
      "place": { "on": "ground" } },
    { "id": "lower", "shape": { "type": "rod", "radius": 0.012, "length": 0.35, "from": "base.top" },
      "point": { "tip": { "heading": "back", "elevation_deg": 70 } } },
    { "id": "upper", "shape": { "type": "rod", "radius": 0.012, "length": 0.32, "from": "lower.tip" },
      "point": { "tip": { "heading": "front", "elevation_deg": 35 } } },
    { "id": "elbow", "shape": { "type": "sphere" }, "extent": { "m": 0.056 },
      "place": { "join": "lower.tip", "my": "center" } },
    { "id": "shade",
      "shape": { "type": "cone", "radius": 0.1, "top_radius": 0.035, "height": 0.14, "hollow": true },
      "place": { "join": "upper.tip", "my": "tip" },
      "point": { "mouth": { "heading": "front", "elevation_deg": -50 } } } ] }
```

<!-- doc: quilling M5 -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "paper_craft",
  "camera": { "view": "flat_lay", "tilt": "strong", "lens": "long", "depth_of_field": "shallow" },
  "nodes": [
    { "id": "art", "shape": { "type": "quill" },
      "material": { "preset": "paper", "colors": { "palette": "paper_bright", "assign": "warm_cool" } },
      "arrange": { "type": "pack", "region": "frame", "sizes": "mixed", "flows": [
        { "kind": "swirl", "slot": "center", "arms": 2 },
        { "kind": "scroll", "slot": "upper_right" },
        { "kind": "scroll", "slot": "lower_left" } ] } } ] }
```

<!-- doc: cluster M5 -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "toy_pastel",
  "camera": { "view": "front", "lens": "long", "depth_of_field": "gentle", "focus": "bouquet/sunflower",
              "frame": { "targets": ["bouquet"], "margin": 0.08 } },
  "nodes": [
    { "id": "bouquet",
      "material": { "preset": "gloss" },
      "arrange": { "type": "cluster", "mass": "tall", "density": "dense", "loose": 5,
                   "heroes": ["bouquet/sunflower", "bouquet/rosette", "bouquet/bloom", "bouquet/daisy"] },
      "group": [
        { "id": "sunflower", "shape": { "type": "flower", "petals": 5, "face": true }, "extent": "hero",
          "material": { "color": "#ffb30f", "center_color": "#ff7416" } },
        { "id": "rosette", "shape": { "type": "rosette" }, "extent": "hero",
          "material": { "color": "#1f4fe0", "inner_color": "#46b4ff", "center_color": "#ffdc33" } },
        { "id": "bloom", "shape": { "type": "flower", "petals": 6 }, "extent": "hero",
          "material": { "color": "#ff3d8f", "center_color": "#ffdc33" } },
        { "id": "daisy", "shape": { "type": "daisy", "petals": 12 }, "extent": "large",
          "material": { "color": "#35b53f", "center_color": "#ffb30f" } },
        { "id": "jellies", "shape": { "type": "box", "edge": "round" }, "count": 3,
          "material": { "preset": "jelly", "colors": { "palette": "toy", "assign": "sequence" },
                        "inner_glow": "soft" } },
        { "id": "dice", "shape": { "type": "box", "edge": "round" }, "count": 4,
          "material": { "colors": { "palette": "toy", "assign": "sequence" },
                        "pattern": { "type": "dots", "scale": "medium", "color": "#fff0da" } } },
        { "id": "hearts", "shape": { "type": "inflate", "outline": { "name": "heart" }, "puff": "plump" },
          "count": 3, "material": { "colors": { "palette": "toy", "assign": "sequence" } } },
        { "id": "stars", "shape": { "type": "inflate", "outline": { "name": "star", "points": 5 }, "puff": "plump" },
          "count": 2, "material": { "color": "#ffdc33" } },
        { "id": "springs", "shape": { "type": "coil", "turns": 5 }, "count": 2,
          "material": { "preset": "chrome", "color": "#9fd4ff" } },
        { "id": "candies", "shape": { "type": "swirl_candy" }, "count": 2,
          "material": { "color": "#ff3d8f" } },
        { "id": "rings", "shape": { "type": "torus" }, "count": 2,
          "material": { "colors": { "palette": "toy", "assign": "sequence" } } },
        { "id": "marbles", "shape": { "type": "sphere" }, "extent": "small", "count": 10,
          "material": { "colors": { "palette": "toy", "assign": "random" } } } ] } ] }
```

<!-- doc: jelly M7 -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "jelly_night",
  "camera": { "view": "hero", "depth_of_field": "gentle", "focus": "cherry",
              "frame": { "targets": ["plate", "cherry"], "margin": 0.07 } },
  "nodes": [
    { "id": "plate", "shape": { "type": "plate", "rim": "thin" },
      "material": { "preset": "chrome", "iridescence": "subtle" }, "place": { "on": "ground" } },
    { "id": "jelly", "shape": { "type": "mould", "flutes": 14, "twist": "gentle", "foot": "scalloped" },
      "material": { "preset": "jelly", "colors": { "ramp": "aurora", "along": "height" },
                    "iridescence": "holographic", "inner_glow": "soft", "particles": "glitter" },
      "place": { "on": "plate" } },
    { "id": "cherry", "shape": { "type": "cherry", "stem": "curved" },
      "material": { "preset": "candy", "color": "#c4122f", "emission": "soft" },
      "place": { "on": "jelly", "seat": "nestled", "ride": "springy" } },
    { "id": "pearls", "shape": { "type": "sphere" }, "extent": "tiny", "material": { "preset": "pearl" },
      "arrange": { "type": "ring", "around": "cherry", "on": "jelly", "count": 9, "sizes": "alternate" } } ],
  "glints": [ { "on": "cherry", "size": "hero" }, { "on": "plate", "size": "small", "count": 2 } ],
  "timeline": { "fps": 30, "duration_s": 2, "loop": true, "actions": [
    { "id": "shake", "node": "jelly", "verb": "wobble", "amount": "gentle", "cycles": 2 },
    { "id": "sparkle", "node": "jelly", "verb": "twinkle", "cycles": 1 } ] } }
```

<!-- doc: glass M7 -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "crystal_night",
  "camera": { "view": "front", "lens": "long", "depth_of_field": "gentle", "focus": "set/knot" },
  "nodes": [
    { "id": "set",
      "material": { "preset": "glass", "tint": "clear", "dispersion": "crystal" },
      "arrange": { "type": "float", "hero": "set/knot", "spread": "fill_frame", "depth": "layered" },
      "group": [
        { "id": "knot", "shape": { "type": "torus_knot", "winds": [2, 3] }, "extent": "hero",
          "material": { "iridescence": "subtle" } },
        { "id": "orb", "shape": { "type": "sphere" }, "extent": "large", "place": { "slot": "upper_left" } },
        { "id": "cube", "shape": { "type": "box", "edge": "soft" }, "extent": "large",
          "material": { "tint": "ice" }, "place": { "slot": "upper_right" } },
        { "id": "coil", "shape": { "type": "coil", "turns": 2 },
          "material": { "tint": "lilac", "iridescence": "holographic" }, "place": { "slot": "upper_center" } },
        { "id": "capsule", "shape": { "type": "capsule" }, "material": { "tint": "rose" } },
        { "id": "gem", "shape": { "type": "gem", "facets": "few" }, "material": { "dispersion": "prism" } },
        { "id": "fluted", "shape": { "type": "fluted_sphere", "flutes": 10, "twist": "gentle" },
          "material": { "tint": "amber" } },
        { "id": "bar", "shape": { "type": "twisted_bar", "twist": "strong" },
          "material": { "iridescence": "holographic" } },
        { "id": "wave", "shape": { "type": "wavy_ring", "waves": 5 }, "material": { "tint": "mint" } },
        { "id": "ring", "shape": { "type": "torus" }, "material": { "iridescence": "holographic" } },
        { "id": "drops", "shape": { "type": "sphere" }, "extent": "tiny", "count": 4,
          "material": { "tint": "ice" } },
        { "id": "chips", "shape": { "type": "box", "edge": "soft" }, "extent": "small", "count": 2 } ] } ],
  "glints": [ { "on": "set", "size": "small", "count": 4 } ] }
```

The SVG fixture is `fixtures/logo-lockup.svg` in the design evidence, to be committed as
`examples/3d/assets/logo-lockup.svg` at M8; it has the ids `wordmark` and `ring`. The repository's
`assets/logo.svg` has neither.

<!-- doc: logo M8 -->
```json
{ "version": 2, "viewport": { "width": 1920, "height": 1080 }, "look": "candy_pop",
  "backdrop": { "type": "sweep", "colors": ["#fbe9e4", "#f8e4ec"] },
  "camera": { "view": "three_quarter", "frame": { "targets": ["logo"], "margin": 0.12 } },
  "nodes": [
    { "id": "logo",
      "shape": { "type": "lift", "svg": "assets/logo-lockup.svg", "style": "inflate", "puff": "soft",
                 "stack": "paint_order",
                 "parts": { "#wordmark": { "style": "extrude", "depth": "shallow", "edge": "round" },
                            "#ring": { "style": "tube" } } },
      "material": { "preset": "gloss", "colors": "from_svg" },
      "extent": { "frame_width": 0.6 }, "place": { "on": "ground" }, "point": { "face": "front" } } ],
  "timeline": { "fps": 30,
    "shots": [ { "id": "reveal", "duration_s": 4, "camera": { "move": "orbit", "amount": "slight" } } ],
    "actions": [ { "id": "pop", "node": "logo", "verb": "enter", "style": "grow", "duration_s": 0.6,
                   "stagger": { "each_s": 0.08, "order": "left_to_right" } } ] } }
```

<!-- doc: character M9a -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "toy_dusk",
  "camera": { "view": "front", "lens": "long", "depth_of_field": "shallow", "focus": "pim.face",
              "frame": { "targets": ["pim"], "margin": 0.18 } },
  "nodes": [
    { "id": "pim",
      "shape": { "type": "character", "seed": 7, "personality": "cheerful", "body_plan": "bean",
                 "proportion": "chibi", "eyes": "gloss", "mouth": "smile", "ears": "fin",
                 "topper": "spring_bead", "badge": "heart", "holds": "swirl_candy",
                 "palette": "spearmint", "material": "vinyl", "pose": "wave" },
      "place": { "on": "ground" } },
    { "id": "toys",
      "arrange": { "type": "scatter", "around": "pim", "on": "ground", "density": "sparse",
                   "keep_clear": ["front"] },
      "group": [
        { "id": "block", "shape": { "type": "box", "edge": "round" },
          "material": { "preset": "gloss", "color": "#ffb52e" } },
        { "id": "balls", "shape": { "type": "sphere" }, "extent": "small", "count": 3,
          "material": { "preset": "gloss", "colors": { "palette": "toy", "assign": "sequence" } } },
        { "id": "ring", "shape": { "type": "torus" }, "material": { "preset": "gloss", "color": "#ff5f9e" } } ] },
    { "id": "lights", "shape": { "type": "string_lights", "bulbs": 26 },
      "place": { "next_to": "pim", "side": "back", "gap": "far" } } ],
  "timeline": { "fps": 24, "duration_s": 2, "loop": true, "actions": [
    { "id": "bounce", "node": "pim", "verb": "bounce", "amount": "gentle", "cycles": 2 },
    { "id": "hello", "node": "pim", "verb": "wave", "cycles": 2 },
    { "id": "blink", "node": "pim", "verb": "blink", "at_s": 1.45 } ] },
  "expect": [ { "id": "face_seen", "check": "visible", "node": "pim.face", "min_fraction": 0.95 } ] }
```

The five character requests, one document each:

<!-- doc: kitten M9a -->
```json
{ "version": 2, "viewport": { "width": 1024, "height": 1024 }, "look": "toy_dusk",
  "nodes": [ { "id": "c", "shape": { "type": "character", "seed": 101, "personality": "shy",
    "body_plan": "critter", "palette": "spearmint", "material": "plush", "mouth": "cat",
    "pose": "shy", "horns": "antenna" } } ] }
```

<!-- doc: monster M9a -->
```json
{ "version": 2, "viewport": { "width": 1024, "height": 1024 }, "look": "toy_dusk",
  "nodes": [ { "id": "c", "shape": { "type": "character", "seed": 203, "personality": "grumpy",
    "palette": "lavender", "horns": "curl", "mouth": "fang", "pose": "stand", "ears": "none" } } ] }
```

<!-- doc: robot M9b -->
```json
{ "version": 2, "viewport": { "width": 1024, "height": 1024 }, "look": "toy_dusk",
  "nodes": [ { "id": "c", "shape": { "type": "character", "seed": 311, "personality": "cheerful",
    "body_plan": "robot", "display": "screen", "material": "vinyl", "palette": "cornflower",
    "accessories": { "back": "backpack" }, "horns": "antenna", "ears": "none", "pose": "wave" } } ] }
```

<!-- doc: cloud M9b -->
```json
{ "version": 2, "viewport": { "width": 1024, "height": 1024 }, "look": "toy_dusk",
  "nodes": [ { "id": "c", "shape": { "type": "character", "seed": 401, "personality": "sleepy",
    "body_plan": "cloud", "palette": "oat", "material": "plush", "eyes": "smile", "mouth": "tiny",
    "ears": "none", "pose": "sit" } } ] }
```

<!-- doc: fox_knight M9b -->
```json
{ "version": 2, "viewport": { "width": 1024, "height": 1024 }, "look": "toy_dusk",
  "nodes": [ { "id": "c", "shape": { "type": "character", "seed": 501, "personality": "brave",
    "body_plan": "buddy", "proportion": "chibi", "palette": "apricot", "ears": "pointed",
    "accessories": { "head": "helmet", "torso": "armour", "back": "cape" },
    "holds": "shield_and_sword", "pose": "stand" } } ] }
```

<!-- doc: collage M10 -->
```json
{ "version": 2, "viewport": { "width": 1080, "height": 1350 }, "look": "vintage_print",
  "camera": { "view": "front", "parallax": "gentle" },
  "layers": [
    { "id": "sky", "depth": "backdrop",
      "art": { "type": "rays", "petals": 24, "rings": "dense", "twist": "gentle",
               "converge_on": "eye", "colors": "teal_rose" } },
    { "id": "eye", "depth": "far", "art": { "type": "eye", "iris": "#d8702a", "rings": 2, "lashes": true },
      "extent": { "frame_width": 0.34 }, "place": { "slot": "upper_center" }, "cut": "torn" },
    { "id": "gate", "depth": "mid",
      "art": { "type": "landform", "form": "arch", "surface": "strata", "colors": "sandstone",
               "window": { "type": "dusk", "moon": "crescent", "ridges": 2, "stars": true } },
      "horizon": "lower_third", "cut": "torn" },
    { "id": "meadow", "depth": "near",
      "art": { "type": "meadow", "density": "dense", "drifts": "patches", "stalks": true,
               "flowers": { "daisy": 2, "poppy": 3, "cornflower": 2, "lupine": 2,
                            "cosmos": 1, "coneflower": 1 } },
      "horizon": "lower_third" },
    { "id": "seeds", "depth": "front", "art": { "type": "motes", "kind": "seeds", "count": 34 } } ],
  "timeline": { "fps": 30, "loop": true,
    "shots": [ { "id": "main", "duration_s": 4,
                 "camera": { "move": "push_in", "amount": "slight", "and_back": true } } ],
    "actions": [
      { "id": "flow", "node": "sky", "verb": "flow", "direction": "outward", "cycles": 1 },
      { "id": "wink", "node": "eye", "verb": "blink", "at_s": 2.6 },
      { "id": "breeze", "node": "meadow", "verb": "wind", "amount": "gentle", "cycles": 2 },
      { "id": "rise", "node": "seeds", "verb": "drift", "direction": "up", "cycles": 1 } ] } }
```

## 13. Words by milestone

Generated by `check_vocabulary.py --matrix` from the `M` columns; the checker fails if this table
disagrees with them.

<!-- matrix -->
| M | Words first accepted (group: words) |
|---|---|
| M1 | key: version viewport seed look backdrop camera nodes; node_key: id shape material arrange; shape: inflate sphere box; outline: heart; arrange: tile; assign: neighbours_differ; material: matte candy; material_modifier: color colors; palette: candy; rig: candy_studio; camera: view lens tilt; backdrop: flat; look: plain candy_pop; diagnostic: unknown_name unsupported_version invalid_value limit_exceeded; command: check render |
| M2 | (no new words) |
| M3 | command: preview |
| M4 | key: lights expect; node_key: group copy extent place point face roll; place: on next_to attach join slot; shape: cylinder cone capsule rod torus plane; outline: circle square star; material: gloss vinyl satin metal flat; rig: studio; camera: frame depth_of_field focus view=front view=three_quarter view=left view=right view=back view=top view=hero lens=wide; backdrop: sweep none; look: studio; diagnostic: conflicting_relations relation_cycle floating interpenetration hidden out_of_frame low_separation clipped_highlights crushed_shadows focus_missed; check: visible in_frame on clear screen focused separated; patch_op: add remove set place next_to frame_camera add_expect set_look; command: sketch explain catalog schema |
| M5 | node_key: count ops; shape: lathe quill coil flower daisy rosette swirl_candy pill; outline: flower scallop drop leaf moon cloud bolt; op: blend carve paint twist mirror; arrange: ring scatter cluster pack along pattern=grid pattern=hex; assign: sequence random warm_cool; material: paper chrome pearl glass jelly lamp; material_modifier: center_color inner_color tint inner_glow pattern; palette: toy pastel paper_bright; rig: low_sun toy_soft; backdrop: paper; look: paper_craft toy_pastel; diagnostic: arrange_incomplete; patch_op: pin; command: sheet |
| M6 | key: timeline; verb: move turn scale fade enter exit bounce bob sway pulse look_at focus; diagnostic: not_loopable loop_seam path_blocked fast_motion moving_overlap over_budget; patch_op: add_action add_shot; command: --estimate --resume --budget |
| M7 | key: glints; shape: mould cherry plate gem torus_knot wavy_ring twisted_bar fluted_sphere; arrange: float; material_modifier: iridescence dispersion particles emission; palette: aurora; rig: neon_stage prism_strips; backdrop: night black_mirror; look: jelly_night crystal_night; verb: wobble twinkle |
| M8 | shape: extrude lift; outline: text svg; lift_style: inflate extrude paper tube quill; diagnostic: svg_text_ignored svg_raster_rejected svg_reference_blocked svg_element_unsupported thin_feature asset_not_allowed; command: svg |
| M9a | shape: string_lights character; material: plush clay wood; palette: apricot raspberry custard pistachio spearmint cornflower lavender cocoa oat; character_field: personality body_plan proportion eyes mouth ears horns accessories holds topper badge material palette pose seed; rig: toy_dusk; look: toy_dusk; verb: pose wave blink hop; diagnostic: face_hidden accessory_conflict lookalike_risk |
| M9b | character_field: display body_plan=robot body_plan=cloud head=helmet torso=none torso=armour holds=shield holds=sword holds=shield_and_sword |
| M10 | key: layers; palette: teal_rose sandstone dusk; camera: parallax; look: vintage_print; layer_key: id art nodes extent place depth horizon cut shadow; art: rays landform dusk meadow eye motes gradient lift character; verb: flow wind drift; patch_op: add_layer |
| M11 | command: scene3d_catalog scene3d_check scene3d_explain scene3d_preview scene3d_svg scene3d_create scene3d_apply scene3d_inspect |
<!-- /matrix -->
