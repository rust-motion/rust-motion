//! Version 2 scene documents: the M1 slice of the agent-first 3D vocabulary.
//!
//! A document says what is in the picture and how the parts relate. Positions, spacing jitter,
//! lenses and light rigs are resolved by the engine. Unknown names are typed errors that suggest
//! the nearest known word.
//!
//! Implemented words (milestone M1 of the design note):
//!
//! - document: `version` (2), `viewport`, `seed`, `look`, `backdrop`, `camera`, `nodes`
//! - look: `candy_pop`, `plain`
//! - backdrop: `flat` with one or two CSS hex colors and `blend: "diagonal"`
//! - camera: `view: "flat_lay"`, `lens: "long" | "normal"`, `tilt: "none" | "slight" | "strong"`
//! - node: `id`, `shape: {type: "inflate", outline: {name: "heart"}, puff, back}`,
//!   `material: {preset: "candy" | "matte", color | colors: {palette: "candy", assign}}`,
//!   `arrange: {type: "tile", pattern: "brick", across, spacing, jitter, bleed}`

use crate::art::Artwork;
use crate::math::{hex, v3, Affine, V3};
use crate::post::Grade;
use crate::render::Camera;
use crate::rng::unit;
use crate::scene::{Environment, Ground, Material, MeshData, SceneBuilder, Softbox};
use serde_json::{Map, Value};
use std::fmt::Write as _;
use thiserror::Error;

/// Largest document accepted, in bytes.
pub const MAX_DOCUMENT_BYTES: usize = 1 << 20;
/// Largest viewport side accepted, in pixels.
pub const MAX_VIEWPORT_SIDE: usize = 8192;
/// Palette names and colours of the `candy` palette.
const CANDY: [u32; 7] = [
    0xe9233f, 0x1f8ff5, 0xffa514, 0x7b3fe4, 0x12b981, 0xff4f9a, 0xffcc12,
];
/// Largest number of placed copies accepted in one document (all nodes together).
pub const MAX_INSTANCES: usize = 4096;

/// Document viewport in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport {
    pub width: usize,
    pub height: usize,
}

impl Default for Viewport {
    fn default() -> Self {
        Viewport {
            width: 1080,
            height: 1350,
        }
    }
}

/// A typed scene-document error. Requests never fall back to a default on an unknown name.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DocumentError {
    #[error("document is not valid JSON: {0}")]
    Json(String),
    #[error("document is too large: {bytes} bytes exceeds the {limit} byte limit")]
    TooLarge { bytes: usize, limit: usize },
    #[error("unsupported document version {found}; this engine reads version 2")]
    UnsupportedVersion { found: i64 },
    #[error("{path}: unknown name `{name}`{suggestion}")]
    UnknownName {
        path: String,
        name: String,
        suggestion: String,
    },
    #[error("{path}: missing required field `{field}`")]
    MissingField { path: String, field: String },
    #[error("{path}.{field}: expected {expected}, found {found}")]
    InvalidType {
        path: String,
        field: String,
        expected: String,
        found: String,
    },
    #[error("{path}.{field}: {message}")]
    InvalidValue {
        path: String,
        field: String,
        message: String,
    },
    #[error("{path}: duplicate node id `{id}`")]
    DuplicateId { path: String, id: String },
    #[error("{path}.{field}: invalid color `{value}`; expected #rgb or #rrggbb")]
    InvalidColor {
        path: String,
        field: String,
        value: String,
    },
}

/// A parsed v2 document. Resolution to an [`Artwork`] happens in [`Document::resolve`].
#[derive(Debug, Clone)]
pub struct Document {
    viewport: Viewport,
    seed: u32,
    look: Look,
    backdrop: BackdropSpec,
    camera: CameraSpec,
    nodes: Vec<Node>,
    timeline: Option<crate::timeline::Timeline>,
}

/// Either a CPU path-traced v2 document or an extended GPU SDF v2 document.
#[derive(Debug, Clone)]
pub enum ParsedDocument {
    Cpu(Document),
    Gpu(Box<crate::document_ext::ExtDocument>),
}

impl ParsedDocument {
    pub fn viewport(&self) -> Viewport {
        match self {
            ParsedDocument::Cpu(d) => d.viewport(),
            ParsedDocument::Gpu(d) => d.viewport,
        }
    }

    pub fn seed(&self) -> u32 {
        match self {
            ParsedDocument::Cpu(d) => d.seed(),
            ParsedDocument::Gpu(d) => d.seed,
        }
    }

    pub fn node_count(&self) -> usize {
        match self {
            ParsedDocument::Cpu(d) => d.node_count(),
            ParsedDocument::Gpu(d) => d.node_count(),
        }
    }

    pub fn family_name(&self) -> &'static str {
        match self {
            ParsedDocument::Cpu(_) => "cpu",
            ParsedDocument::Gpu(d) => d.family.name(),
        }
    }

    pub fn timeline(&self) -> Option<&crate::timeline::Timeline> {
        match self {
            ParsedDocument::Cpu(d) => d.timeline(),
            ParsedDocument::Gpu(d) => d.timeline.as_ref(),
        }
    }

    pub fn explain(&self) -> String {
        match self {
            ParsedDocument::Cpu(d) => d.explain(),
            ParsedDocument::Gpu(d) => d.explain(),
        }
    }
}

/// Resolved output: the path-tracer scene, camera, grade and viewport.
pub struct ResolvedDocument {
    pub artwork: Artwork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Look {
    CandyPop,
    Plain,
}

impl Look {
    fn name(self) -> &'static str {
        match self {
            Look::CandyPop => "candy_pop",
            Look::Plain => "plain",
        }
    }
    fn default_camera(self) -> CameraSpec {
        match self {
            Look::CandyPop => CameraSpec {
                lens: Lens::Long,
                tilt: Tilt::Slight,
            },
            Look::Plain => CameraSpec {
                lens: Lens::Normal,
                tilt: Tilt::None,
            },
        }
    }
    fn default_backdrop(self) -> BackdropSpec {
        match self {
            Look::CandyPop => BackdropSpec {
                colors: vec![hex(0xf9d4c2), hex(0xd6c6f4)],
                css: vec!["#f9d4c2".to_string(), "#d6c6f4".to_string()],
            },
            Look::Plain => BackdropSpec {
                colors: vec![hex(0xb9b9b9)],
                css: vec!["#b9b9b9".to_string()],
            },
        }
    }
    fn grade(self) -> Grade {
        match self {
            Look::CandyPop => Grade {
                exposure: 1.38,
                bloom: 0.35,
                vignette: 0.10,
                saturation: 1.06,
                tonemap: crate::post::ToneMap::Neutral,
            },
            Look::Plain => Grade {
                exposure: 1.0,
                bloom: 0.0,
                vignette: 0.0,
                saturation: 1.0,
                tonemap: crate::post::ToneMap::Neutral,
            },
        }
    }
    fn rig_name(self) -> &'static str {
        match self {
            Look::CandyPop => "candy_studio",
            Look::Plain => "candy_studio without reflection cards",
        }
    }
}

#[derive(Debug, Clone)]
struct BackdropSpec {
    colors: Vec<V3>,
    css: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lens {
    Long,
    Normal,
}

impl Lens {
    fn name(self) -> &'static str {
        match self {
            Lens::Long => "long",
            Lens::Normal => "normal",
        }
    }
    fn distance(self) -> f32 {
        match self {
            Lens::Long => 15.0,
            Lens::Normal => 2.78 / libm::tanf(35.0_f32.to_radians() * 0.5),
        }
    }
    fn fov_deg(self) -> f32 {
        let dist = self.distance();
        2.0 * libm::atanf(2.78 / dist) * 180.0 / std::f32::consts::PI
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tilt {
    None,
    Slight,
    Strong,
}

impl Tilt {
    fn name(self) -> &'static str {
        match self {
            Tilt::None => "none",
            Tilt::Slight => "slight",
            Tilt::Strong => "strong",
        }
    }
    /// Eye y as a fraction of camera distance (`flat_lay` camera).
    fn slope(self) -> f32 {
        match self {
            Tilt::None => 0.0,
            Tilt::Slight => 0.10,
            Tilt::Strong => libm::tanf(24.0_f32.to_radians()),
        }
    }
    fn degrees(self) -> f32 {
        libm::atanf(self.slope()) * 180.0 / std::f32::consts::PI
    }
}

#[derive(Debug, Clone, Copy)]
struct CameraSpec {
    lens: Lens,
    tilt: Tilt,
}

impl CameraSpec {
    fn to_camera(self) -> Camera {
        let dist = self.lens.distance();
        let target = v3(0.0, 0.0, 0.0);
        let eye = v3(0.0, -dist * self.tilt.slope(), dist);
        Camera {
            eye,
            target,
            up: v3(0.0, 1.0, 0.0),
            fov: self.lens.fov_deg(),
            aperture: 0.0,
            focus: dist,
        }
    }
}

#[derive(Debug, Clone)]
struct Node {
    id: String,
    puff: Puff,
    back: Back,
    material: MaterialSpec,
    arrange: Option<Tile>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Puff {
    Flat,
    Soft,
    Plump,
    Balloon,
}

impl Puff {
    fn name(self) -> &'static str {
        match self {
            Puff::Flat => "flat",
            Puff::Soft => "soft",
            Puff::Plump => "plump",
            Puff::Balloon => "balloon",
        }
    }
    fn factor(self) -> f32 {
        match self {
            Puff::Flat => 0.35,
            Puff::Soft => 0.65,
            Puff::Plump => 0.85,
            Puff::Balloon => 0.98,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Back {
    Flat,
    Shallow,
    Full,
}

impl Back {
    fn name(self) -> &'static str {
        match self {
            Back::Flat => "flat",
            Back::Shallow => "shallow",
            Back::Full => "full",
        }
    }
    fn factor(self) -> f32 {
        match self {
            Back::Flat => 0.30,
            Back::Shallow => 0.62,
            Back::Full => 0.85,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Preset {
    Matte,
    Candy,
}

impl Preset {
    fn name(self) -> &'static str {
        match self {
            Preset::Matte => "matte",
            Preset::Candy => "candy",
        }
    }
    /// (roughness, f0, rim glow)
    fn values(self) -> (f32, f32, f32) {
        match self {
            Preset::Matte => (0.7, 0.03, 0.0),
            Preset::Candy => (0.16, 0.045, 0.025),
        }
    }
}

#[derive(Debug, Clone)]
enum Colors {
    Single(V3, String),
    Palette(Vec<V3>),
}

#[derive(Debug, Clone)]
struct MaterialSpec {
    preset: Preset,
    colors: Colors,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Spacing {
    Touching,
    Snug,
    Airy,
}

impl Spacing {
    fn name(self) -> &'static str {
        match self {
            Spacing::Touching => "touching",
            Spacing::Snug => "snug",
            Spacing::Airy => "airy",
        }
    }
    fn pitch(self) -> (f32, f32) {
        match self {
            Spacing::Touching => (1.0, 0.95),
            Spacing::Snug => (1.45, 1.22),
            Spacing::Airy => (1.75, 1.50),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Jitter {
    None,
    Calm,
    Lively,
}

impl Jitter {
    fn name(self) -> &'static str {
        match self {
            Jitter::None => "none",
            Jitter::Calm => "calm",
            Jitter::Lively => "lively",
        }
    }
    fn factor(self) -> f32 {
        match self {
            Jitter::None => 0.0,
            Jitter::Calm => 0.5,
            Jitter::Lively => 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct Tile {
    across: usize,
    spacing: Spacing,
    jitter: Jitter,
    bleed: bool,
}

/// The heart path used by the M1 `heart` outline.
const HEART_PATH: &str = crate::art::HEART;

impl Document {
    /// The document viewport in pixels.
    pub fn viewport(&self) -> Viewport {
        self.viewport
    }

    /// The document content seed.
    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Number of top-level stage nodes in the document.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Optional animation timeline attached to this document.
    pub fn timeline(&self) -> Option<&crate::timeline::Timeline> {
        self.timeline.as_ref()
    }

    /// Resolves the document into a path-tracer scene, camera and grade.
    pub fn resolve(&self) -> ResolvedDocument {
        let mut b = SceneBuilder::new();
        for node in &self.nodes {
            let heart = b.mesh(inflate_heart(node.puff, node.back));
            let (roughness, f0, glow) = node.material.preset.values();
            let material = |base: V3| Material {
                base,
                roughness,
                f0,
                glow,
                grain: 0.0,
                sheen: 0.0,
                sss: 0.0,
                sss_radius: 0.0,
                ..Material::default()
            };
            match &node.arrange {
                Some(tile) => {
                    let plan = tile_plan(tile, self.viewport);
                    let (pitch_x, pitch_y) = tile.spacing.pitch();
                    let amp = tile.jitter.factor();
                    let palette: Vec<V3> = match &node.material.colors {
                        Colors::Single(c, _) => vec![*c],
                        Colors::Palette(list) => list.clone(),
                    };
                    let row_start = -(plan.rows as i32 / 2);
                    let col_start = -(plan.cols as i32 / 2);
                    for r in 0..plan.rows {
                        let row = row_start + r as i32;
                        for c in 0..plan.cols {
                            let col = col_start + c as i32;
                            let odd = row.rem_euclid(2) == 1;
                            let x = col as f32 * pitch_x + if odd { pitch_x * 0.5 } else { 0.0 };
                            let y = row as f32 * pitch_y + 0.05;
                            let id = ((row + 8).rem_euclid(65_536) * 16 + (col + 8).rem_euclid(16))
                                as u32;
                            let half = col * 2 + i32::from(odd);
                            let n = palette.len() as i32;
                            let pick = if n <= 1 {
                                0
                            } else {
                                (half + row * 3 + n - 3).rem_euclid(n) as usize
                            };
                            let spin = if amp == 0.0 {
                                0.0
                            } else {
                                ((if odd { -0.27 } else { 0.27 }) + (unit(3, id) - 0.5) * 0.22)
                                    * amp
                            };
                            let tx = (unit(4, id) - 0.5) * 0.30 * amp;
                            let ty = (unit(5, id) - 0.5) * 0.30 * amp;
                            let size = 1.18 + (unit(6, id) - 0.5) * 0.08 * amp;
                            b.instance_named(
                                format!("{}_{}", node.id, r * plan.cols + c),
                                heart,
                                Affine::srt(size, tx, ty, spin, v3(x, y, 0.17)),
                                vec![material(palette[pick])],
                            );
                        }
                    }
                }
                None => {
                    let base = match &node.material.colors {
                        Colors::Single(c, _) => *c,
                        Colors::Palette(list) => list[0],
                    };
                    b.instance_named(
                        node.id.clone(),
                        heart,
                        Affine::srt(1.18, 0.0, 0.0, 0.0, v3(0.0, 0.05, 0.17)),
                        vec![material(base)],
                    );
                }
            }
        }

        let (base, other, gradient) = match self.backdrop.colors.as_slice() {
            [one] => (*one, *one, V3::ZERO),
            [one, two, ..] => (*one, *two, v3(0.09, -0.13, 0.0)),
            _ => unreachable!("backdrop always has one or two colors"),
        };
        let ground = Ground {
            z: 0.0,
            material: Material {
                base,
                roughness: 0.33,
                f0: 0.03,
                glow: 0.0,
                grain: 0.0,
                sheen: 0.0,
                sss: 0.0,
                sss_radius: 0.0,
                ..Material::default()
            },
            other,
            gradient,
        };
        let (zenith, horizon, boxes) = look_rig(self.look);
        let env = Environment::new(zenith, horizon, boxes);
        let scene = b.finish(ground, env);
        ResolvedDocument {
            artwork: Artwork {
                scene,
                camera: self.camera.to_camera(),
                grade: self.look.grade(),
                width: self.viewport.width,
                height: self.viewport.height,
                seed: self.seed,
            },
        }
    }

    /// Human-readable resolution of every authored and derived value.
    pub fn explain(&self) -> String {
        let mut out = String::new();
        let vp = self.viewport;
        let _ = writeln!(out, "scene3d document v2");
        let _ = writeln!(
            out,
            "viewport: {}x{} (seed {})",
            vp.width, vp.height, self.seed
        );
        let _ = writeln!(out, "look: {}", self.look.name());
        let _ = writeln!(
            out,
            "backdrop: flat {} blend diagonal",
            self.backdrop
                .css
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>()
                .join(" -> ")
        );
        let camera = self.camera.to_camera();
        let _ = writeln!(
            out,
            "camera: view flat_lay, lens {} (fov {:.2} deg, distance {:.2}), tilt {} ({:.2} deg, slope {:.2}), aperture {}",
            self.camera.lens.name(),
            camera.fov,
            self.camera.lens.distance(),
            self.camera.tilt.name(),
            self.camera.tilt.degrees(),
            self.camera.tilt.slope(),
            camera.aperture
        );
        let (_, _, boxes) = look_rig(self.look);
        let _ = writeln!(
            out,
            "lights: {} ({} softboxes)",
            self.look.rig_name(),
            boxes.len()
        );
        let grade = self.look.grade();
        let _ = writeln!(
            out,
            "grade: exposure {:.2}, bloom {:.2}, vignette {:.2}, saturation {:.2}",
            grade.exposure, grade.bloom, grade.vignette, grade.saturation
        );
        for node in &self.nodes {
            let (roughness, f0, glow) = node.material.preset.values();
            let colors = match &node.material.colors {
                Colors::Single(_, css) => format!("color {css}"),
                Colors::Palette(list) => {
                    format!("palette candy x{} assign neighbours_differ", list.len())
                }
            };
            let _ = write!(
                out,
                "node {}: inflate heart (puff {} = {:.2}, back {} = {:.2}), material {} (roughness {:.3}, f0 {:.3}, glow {:.3}, {}), ",
                node.id,
                node.puff.name(),
                node.puff.factor(),
                node.back.name(),
                node.back.factor(),
                node.material.preset.name(),
                roughness, f0, glow, colors
            );
            match &node.arrange {
                Some(tile) => {
                    let plan = tile_plan(tile, vp);
                    let (px, py) = tile.spacing.pitch();
                    let _ = writeln!(
                        out,
                        "arrange tile brick {}x{} ({} copies), spacing {} (pitch {:.2}x{:.2}), jitter {}, bleed {}",
                        plan.cols,
                        plan.rows,
                        plan.cols * plan.rows,
                        tile.spacing.name(),
                        px,
                        py,
                        tile.jitter.name(),
                        tile.bleed
                    );
                }
                None => {
                    let _ = writeln!(out, "no arrange (1 copy)");
                }
            }
        }
        if let Some(tl) = &self.timeline {
            crate::document_ext::write_timeline_explain(&mut out, tl);
        }
        out
    }
}

struct TilePlan {
    cols: usize,
    rows: usize,
}

fn tile_plan(tile: &Tile, viewport: Viewport) -> TilePlan {
    let cols = if tile.bleed {
        tile.across.saturating_mul(2).saturating_sub(1)
    } else {
        tile.across
    }
    .max(1);
    let aspect = viewport.height as f32 / viewport.width.max(1) as f32;
    let rows = if tile.bleed {
        let min_rows = (cols as f32 * aspect).ceil() as usize;
        let odd = if min_rows.is_multiple_of(2) {
            min_rows + 1
        } else {
            min_rows
        };
        odd.max(1)
    } else {
        ((cols as f32 * aspect).round() as usize).max(1)
    };
    TilePlan { cols, rows }
}

fn inflate_heart(puff: Puff, back: Back) -> MeshData {
    crate::inflate::inflate(HEART_PATH, 300, puff.factor(), back.factor())
}

fn look_rig(look: Look) -> (V3, V3, Vec<Softbox>) {
    let zenith = v3(0.44, 0.44, 0.50);
    let horizon = v3(0.34, 0.28, 0.27);
    let mut boxes = vec![
        // Key.
        Softbox::new(v3(-0.55, 0.62, 0.56), 0.36, 0.36, 0.0, v3(5.4, 5.0, 4.5)),
        // Long strip that draws the curved streaks.
        Softbox::new(v3(-0.30, 0.42, 0.86), 0.34, 0.045, -0.55, v3(9.0, 9.0, 9.0))
            .reflection_only(),
        // Small side catch-light.
        Softbox::new(
            v3(-0.80, 0.16, 0.58),
            0.065,
            0.065,
            0.0,
            v3(30.0, 30.0, 30.0),
        )
        .reflection_only(),
        // Cool rim from below right.
        Softbox::new(v3(0.72, -0.60, 0.35), 0.55, 0.10, 0.6, v3(4.0, 4.8, 6.2)),
    ];
    if look == Look::Plain {
        boxes.retain(|b| !b.reflect_only);
    }
    (zenith, horizon, boxes)
}

/// Parses and strictly validates any version 2 scene document (CPU or GPU SDF family).
pub fn parse_any_document(json: &str) -> Result<ParsedDocument, DocumentError> {
    if json.len() > MAX_DOCUMENT_BYTES {
        return Err(DocumentError::TooLarge {
            bytes: json.len(),
            limit: MAX_DOCUMENT_BYTES,
        });
    }
    let value: Value =
        serde_json::from_str(json).map_err(|e| DocumentError::Json(e.to_string()))?;
    let root = expect_object(&value, "$")?;

    // Read the version before any strict parse, so a future document reports its version.
    match root.get("version") {
        Some(Value::Number(n)) => match n.as_i64() {
            Some(2) => {}
            Some(found) => return Err(DocumentError::UnsupportedVersion { found }),
            None => {
                return Err(DocumentError::InvalidValue {
                    path: "$".into(),
                    field: "version".into(),
                    message: "must be the integer 2".into(),
                })
            }
        },
        Some(other) => {
            return Err(DocumentError::InvalidType {
                path: "$".into(),
                field: "version".into(),
                expected: "integer 2".into(),
                found: found(other),
            })
        }
        None => {
            return Err(DocumentError::MissingField {
                path: "$".into(),
                field: "version".into(),
            })
        }
    }

    if crate::document_ext::is_extended_document(root) {
        return crate::document_ext::parse_extended_document(root)
            .map(|doc| ParsedDocument::Gpu(Box::new(doc)));
    }
    parse_cpu_document_root(root).map(ParsedDocument::Cpu)
}

/// Parses and strictly validates a CPU version 2 scene document.
pub fn parse_document(json: &str) -> Result<Document, DocumentError> {
    match parse_any_document(json)? {
        ParsedDocument::Cpu(doc) => Ok(doc),
        ParsedDocument::Gpu(ext) => Err(DocumentError::InvalidValue {
            path: "$".into(),
            field: "nodes".into(),
            message: format!(
                "document targets GPU family `{}`; use parse_any_document or `scene3d render`",
                ext.family.name()
            ),
        }),
    }
}

fn parse_cpu_document_root(root: &Map<String, Value>) -> Result<Document, DocumentError> {
    check_unknown(
        root,
        "$",
        &[
            "version", "viewport", "seed", "look", "backdrop", "camera", "nodes", "timeline",
        ],
    )?;

    let viewport = match root.get("viewport") {
        Some(v) => parse_viewport(v, "$.viewport")?,
        None => Viewport::default(),
    };
    let seed = match root.get("seed") {
        Some(v) => parse_u32(v, "$", "seed")?,
        None => 1,
    };
    let look = match root.get("look") {
        Some(v) => match expect_str(v, "$", "look")? {
            "candy_pop" => Look::CandyPop,
            "plain" => Look::Plain,
            other => {
                return Err(invalid_choice("$", "look", other, &["candy_pop", "plain"]));
            }
        },
        None => Look::Plain,
    };
    let backdrop = match root.get("backdrop") {
        Some(v) => parse_backdrop(v, "$.backdrop", look.default_backdrop())?,
        None => look.default_backdrop(),
    };
    let camera = match root.get("camera") {
        Some(v) => parse_camera(v, "$.camera", look.default_camera())?,
        None => look.default_camera(),
    };
    let nodes_value = root
        .get("nodes")
        .ok_or_else(|| DocumentError::MissingField {
            path: "$".into(),
            field: "nodes".into(),
        })?;
    let nodes_array = nodes_value
        .as_array()
        .ok_or_else(|| DocumentError::InvalidType {
            path: "$".into(),
            field: "nodes".into(),
            expected: "array".into(),
            found: found(nodes_value),
        })?;
    if nodes_array.is_empty() {
        return Err(DocumentError::InvalidValue {
            path: "$".into(),
            field: "nodes".into(),
            message: "must contain at least one node".into(),
        });
    }
    if nodes_array.len() > 64 {
        return Err(DocumentError::InvalidValue {
            path: "$".into(),
            field: "nodes".into(),
            message: "at most 64 nodes are accepted".into(),
        });
    }
    let mut nodes = Vec::with_capacity(nodes_array.len());
    let mut ids = Vec::new();
    let mut total_instances = 0usize;
    for (i, value) in nodes_array.iter().enumerate() {
        let path = format!("$.nodes[{i}]");
        let node = parse_node(value, &path)?;
        if node.id == "ground" {
            return Err(DocumentError::InvalidValue {
                path: path.clone(),
                field: "id".into(),
                message: "`ground` is reserved for the backdrop".into(),
            });
        }
        if ids.contains(&node.id) {
            return Err(DocumentError::DuplicateId { path, id: node.id });
        }
        let copies = match &node.arrange {
            Some(tile) => {
                let plan = tile_plan(tile, viewport);
                plan.cols.saturating_mul(plan.rows)
            }
            None => 1,
        };
        total_instances = total_instances.saturating_add(copies);
        if total_instances > MAX_INSTANCES {
            return Err(DocumentError::InvalidValue {
                path: format!("{path}.arrange"),
                field: "across".into(),
                message: format!(
                    "document would place more than {MAX_INSTANCES} copies; reduce across or viewport size"
                ),
            });
        }
        ids.push(node.id.clone());
        nodes.push(node);
    }

    let timeline = match root.get("timeline") {
        Some(tv) => Some(crate::document_ext::parse_timeline(tv, "$.timeline", &ids)?),
        None => None,
    };

    Ok(Document {
        viewport,
        seed,
        look,
        backdrop,
        camera,
        nodes,
        timeline,
    })
}

pub(crate) fn parse_viewport(v: &Value, path: &str) -> Result<Viewport, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["width", "height"])?;
    let width = match obj.get("width") {
        Some(v) => parse_usize(v, path, "width")?,
        None => 1080,
    };
    let height = match obj.get("height") {
        Some(v) => parse_usize(v, path, "height")?,
        None => 1350,
    };
    for (field, side) in [("width", width), ("height", height)] {
        if side == 0 || side > MAX_VIEWPORT_SIDE {
            return Err(DocumentError::InvalidValue {
                path: path.into(),
                field: field.into(),
                message: format!("must be between 1 and {MAX_VIEWPORT_SIDE}"),
            });
        }
    }
    Ok(Viewport { width, height })
}

fn parse_backdrop(
    v: &Value,
    path: &str,
    default: BackdropSpec,
) -> Result<BackdropSpec, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["type", "colors", "blend"])?;
    let kind = match obj.get("type") {
        Some(v) => expect_str(v, path, "type")?,
        None => {
            return Err(DocumentError::MissingField {
                path: path.into(),
                field: "type".into(),
            })
        }
    };
    if kind != "flat" {
        return Err(invalid_choice(path, "type", kind, &["flat"]));
    }
    if let Some(blend) = obj.get("blend") {
        let value = expect_str(blend, path, "blend")?;
        if value != "diagonal" {
            return Err(invalid_choice(path, "blend", value, &["diagonal"]));
        }
    }
    match obj.get("colors") {
        None => Ok(default),
        Some(colors) => {
            let list = colors
                .as_array()
                .ok_or_else(|| DocumentError::InvalidType {
                    path: path.into(),
                    field: "colors".into(),
                    expected: "array of 1 or 2 colors".into(),
                    found: found(colors),
                })?;
            if !(1..=2).contains(&list.len()) {
                return Err(DocumentError::InvalidValue {
                    path: path.into(),
                    field: "colors".into(),
                    message: "expected 1 or 2 colors".into(),
                });
            }
            let mut rgb = Vec::with_capacity(list.len());
            let mut css = Vec::with_capacity(list.len());
            let item_path = format!("{path}.colors");
            for item in list {
                let text = expect_str(item, &item_path, "color")?;
                let parsed = parse_css_color(text).ok_or_else(|| DocumentError::InvalidColor {
                    path: path.into(),
                    field: "colors".into(),
                    value: text.into(),
                })?;
                rgb.push(parsed);
                css.push(text.to_ascii_lowercase());
            }
            Ok(BackdropSpec { colors: rgb, css })
        }
    }
}

fn parse_camera(v: &Value, path: &str, default: CameraSpec) -> Result<CameraSpec, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["view", "lens", "tilt"])?;
    if let Some(view) = obj.get("view") {
        let value = expect_str(view, path, "view")?;
        if value != "flat_lay" {
            return Err(invalid_choice(path, "view", value, &["flat_lay"]));
        }
    }
    let lens = match obj.get("lens") {
        Some(v) => match expect_str(v, path, "lens")? {
            "long" => Lens::Long,
            "normal" => Lens::Normal,
            other => return Err(invalid_choice(path, "lens", other, &["long", "normal"])),
        },
        None => default.lens,
    };
    let tilt = match obj.get("tilt") {
        Some(v) => match expect_str(v, path, "tilt")? {
            "none" => Tilt::None,
            "slight" => Tilt::Slight,
            "strong" => Tilt::Strong,
            other => {
                return Err(invalid_choice(
                    path,
                    "tilt",
                    other,
                    &["none", "slight", "strong"],
                ))
            }
        },
        None => default.tilt,
    };
    Ok(CameraSpec { lens, tilt })
}

fn parse_node(v: &Value, path: &str) -> Result<Node, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["id", "shape", "material", "arrange"])?;
    let id = match obj.get("id") {
        Some(v) => expect_str(v, path, "id")?.to_string(),
        None => {
            return Err(DocumentError::MissingField {
                path: path.into(),
                field: "id".into(),
            })
        }
    };
    if id.is_empty() {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: "id".into(),
            message: "must not be empty".into(),
        });
    }
    let shape_path = format!("{path}.shape");
    let shape = obj
        .get("shape")
        .ok_or_else(|| DocumentError::MissingField {
            path: path.into(),
            field: "shape".into(),
        })?;
    let (puff, back) = parse_shape(shape, &shape_path)?;
    let material = match obj.get("material") {
        Some(v) => parse_material(v, &format!("{path}.material"))?,
        None => MaterialSpec {
            preset: Preset::Matte,
            colors: Colors::Single(hex(0xd9d9d9), "#d9d9d9".into()),
        },
    };
    let arrange = match obj.get("arrange") {
        Some(v) => Some(parse_arrange(v, &format!("{path}.arrange"))?),
        None => None,
    };
    Ok(Node {
        id,
        puff,
        back,
        material,
        arrange,
    })
}

fn parse_shape(v: &Value, path: &str) -> Result<(Puff, Back), DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["type", "outline", "puff", "back"])?;
    let kind = match obj.get("type") {
        Some(v) => expect_str(v, path, "type")?,
        None => {
            return Err(DocumentError::MissingField {
                path: path.into(),
                field: "type".into(),
            })
        }
    };
    if kind != "inflate" {
        return Err(invalid_choice(path, "type", kind, &["inflate"]));
    }
    let outline_path = format!("{path}.outline");
    let outline = obj
        .get("outline")
        .ok_or_else(|| DocumentError::MissingField {
            path: path.into(),
            field: "outline".into(),
        })?;
    let outline_obj = expect_object(outline, &outline_path)?;
    check_unknown(outline_obj, &outline_path, &["name"])?;
    let name = match outline_obj.get("name") {
        Some(v) => expect_str(v, &outline_path, "name")?,
        None => {
            return Err(DocumentError::MissingField {
                path: outline_path,
                field: "name".into(),
            })
        }
    };
    if name != "heart" {
        return Err(invalid_choice(&outline_path, "name", name, &["heart"]));
    }
    let puff = match obj.get("puff") {
        Some(v) => match expect_str(v, path, "puff")? {
            "flat" => Puff::Flat,
            "soft" => Puff::Soft,
            "plump" => Puff::Plump,
            "balloon" => Puff::Balloon,
            other => {
                return Err(invalid_choice(
                    path,
                    "puff",
                    other,
                    &["flat", "soft", "plump", "balloon"],
                ))
            }
        },
        None => Puff::Balloon,
    };
    let back = match obj.get("back") {
        Some(v) => match expect_str(v, path, "back")? {
            "flat" => Back::Flat,
            "shallow" => Back::Shallow,
            "full" => Back::Full,
            other => {
                return Err(invalid_choice(
                    path,
                    "back",
                    other,
                    &["flat", "shallow", "full"],
                ))
            }
        },
        None => Back::Shallow,
    };
    Ok((puff, back))
}

fn parse_material(v: &Value, path: &str) -> Result<MaterialSpec, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["preset", "color", "colors"])?;
    let preset = match obj.get("preset") {
        Some(v) => match expect_str(v, path, "preset")? {
            "matte" => Preset::Matte,
            "candy" => Preset::Candy,
            other => return Err(invalid_choice(path, "preset", other, &["matte", "candy"])),
        },
        None => Preset::Matte,
    };
    if obj.contains_key("color") && obj.contains_key("colors") {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: "colors".into(),
            message: "`color` and `colors` cannot be used together".into(),
        });
    }
    let colors = if let Some(color) = obj.get("color") {
        let text = expect_str(color, path, "color")?;
        let parsed = parse_css_color(text).ok_or_else(|| DocumentError::InvalidColor {
            path: path.into(),
            field: "color".into(),
            value: text.into(),
        })?;
        Colors::Single(parsed, text.to_ascii_lowercase())
    } else if let Some(colors) = obj.get("colors") {
        let colors_path = format!("{path}.colors");
        let colors_obj = expect_object(colors, &colors_path)?;
        check_unknown(colors_obj, &colors_path, &["palette", "assign"])?;
        let palette = match colors_obj.get("palette") {
            Some(v) => expect_str(v, &colors_path, "palette")?,
            None => "candy",
        };
        if palette != "candy" {
            return Err(invalid_choice(&colors_path, "palette", palette, &["candy"]));
        }
        let assign = match colors_obj.get("assign") {
            Some(v) => expect_str(v, &colors_path, "assign")?,
            None => "neighbours_differ",
        };
        if assign != "neighbours_differ" {
            return Err(invalid_choice(
                &colors_path,
                "assign",
                assign,
                &["neighbours_differ"],
            ));
        }
        Colors::Palette(CANDY.iter().map(|&c| hex(c)).collect())
    } else {
        match preset {
            Preset::Candy => Colors::Palette(CANDY.iter().map(|&c| hex(c)).collect()),
            Preset::Matte => Colors::Single(hex(0xd9d9d9), "#d9d9d9".into()),
        }
    };
    Ok(MaterialSpec { preset, colors })
}

fn parse_arrange(v: &Value, path: &str) -> Result<Tile, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(
        obj,
        path,
        &["type", "pattern", "across", "spacing", "jitter", "bleed"],
    )?;
    let kind = match obj.get("type") {
        Some(v) => expect_str(v, path, "type")?,
        None => {
            return Err(DocumentError::MissingField {
                path: path.into(),
                field: "type".into(),
            })
        }
    };
    if kind != "tile" {
        return Err(invalid_choice(path, "type", kind, &["tile"]));
    }
    let pattern = match obj.get("pattern") {
        Some(v) => expect_str(v, path, "pattern")?,
        None => "brick",
    };
    if pattern != "brick" {
        return Err(invalid_choice(path, "pattern", pattern, &["brick"]));
    }
    let across = match obj.get("across") {
        Some(v) => parse_usize(v, path, "across")?,
        None => 3,
    };
    if !(1..=8).contains(&across) {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: "across".into(),
            message: "must be between 1 and 8".into(),
        });
    }
    let spacing = match obj.get("spacing") {
        Some(v) => match expect_str(v, path, "spacing")? {
            "touching" => Spacing::Touching,
            "snug" => Spacing::Snug,
            "airy" => Spacing::Airy,
            other => {
                return Err(invalid_choice(
                    path,
                    "spacing",
                    other,
                    &["touching", "snug", "airy"],
                ))
            }
        },
        None => Spacing::Snug,
    };
    let jitter = match obj.get("jitter") {
        Some(v) => match expect_str(v, path, "jitter")? {
            "none" => Jitter::None,
            "calm" => Jitter::Calm,
            "lively" => Jitter::Lively,
            other => {
                return Err(invalid_choice(
                    path,
                    "jitter",
                    other,
                    &["none", "calm", "lively"],
                ))
            }
        },
        None => Jitter::Lively,
    };
    let bleed = match obj.get("bleed") {
        Some(v) => v.as_bool().ok_or_else(|| DocumentError::InvalidType {
            path: path.into(),
            field: "bleed".into(),
            expected: "boolean".into(),
            found: found(v),
        })?,
        None => true,
    };
    Ok(Tile {
        across,
        spacing,
        jitter,
        bleed,
    })
}

pub(crate) fn parse_u32(v: &Value, path: &str, field: &str) -> Result<u32, DocumentError> {
    let n = v.as_u64().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: field.into(),
        expected: "non-negative integer".into(),
        found: found(v),
    })?;
    u32::try_from(n).map_err(|_| DocumentError::InvalidValue {
        path: path.into(),
        field: field.into(),
        message: "must fit in 32 bits".into(),
    })
}

pub(crate) fn parse_usize(v: &Value, path: &str, field: &str) -> Result<usize, DocumentError> {
    let n = v.as_u64().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: field.into(),
        expected: "non-negative integer".into(),
        found: found(v),
    })?;
    usize::try_from(n).map_err(|_| DocumentError::InvalidValue {
        path: path.into(),
        field: field.into(),
        message: "must fit in a size".into(),
    })
}

pub(crate) fn expect_object<'a>(
    v: &'a Value,
    path: &str,
) -> Result<&'a Map<String, Value>, DocumentError> {
    v.as_object().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: "value".into(),
        expected: "object".into(),
        found: found(v),
    })
}

pub(crate) fn expect_str<'a>(
    v: &'a Value,
    path: &str,
    field: &str,
) -> Result<&'a str, DocumentError> {
    v.as_str().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: field.into(),
        expected: "string".into(),
        found: found(v),
    })
}

pub(crate) fn found(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => format!("boolean {b}"),
        Value::Number(n) => format!("number {n}"),
        Value::String(s) => format!("string {s:?}"),
        Value::Array(_) => "array".into(),
        Value::Object(_) => "object".into(),
    }
}

pub(crate) fn invalid_choice(
    path: &str,
    field: &str,
    value: &str,
    choices: &[&str],
) -> DocumentError {
    let suggestion = nearest(value, choices)
        .map(|s| format!("; did you mean `{s}`?"))
        .unwrap_or_default();
    DocumentError::InvalidValue {
        path: path.into(),
        field: field.into(),
        message: format!(
            "unknown value `{value}`; expected one of {}{suggestion}",
            choices
                .iter()
                .map(|c| format!("`{c}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

pub(crate) fn check_unknown(
    obj: &Map<String, Value>,
    path: &str,
    allowed: &[&str],
) -> Result<(), DocumentError> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            let suggestion = nearest(key, allowed)
                .map(|s| format!("; did you mean `{s}`?"))
                .unwrap_or_default();
            return Err(DocumentError::UnknownName {
                path: path.into(),
                name: key.clone(),
                suggestion,
            });
        }
    }
    Ok(())
}

fn nearest<'a>(name: &str, choices: &[&'a str]) -> Option<&'a str> {
    let mut best: Option<(usize, &str)> = None;
    for &choice in choices {
        let d = levenshtein(name, choice);
        let limit = if name.len() <= 3 { 1 } else { 2 };
        if d <= limit && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, choice));
        }
    }
    best.map(|(_, choice)| choice)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn parse_css_color(text: &str) -> Option<V3> {
    let digits = text.strip_prefix('#')?;
    let bytes = digits.as_bytes();
    let nibble = |b: u8| -> Option<u32> {
        Some(match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return None,
        })
    };
    match bytes.len() {
        3 => {
            let mut value = 0u32;
            for &b in bytes {
                let n = nibble(b)?;
                value = (value << 8) | (n << 4) | n;
            }
            Some(hex(value))
        }
        6 => {
            let mut value = 0u32;
            for &b in bytes {
                value = (value << 4) | nibble(b)?;
            }
            Some(hex(value))
        }
        _ => None,
    }
}
