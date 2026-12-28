//! Extended version 2 scene documents: timeline plus editable jelly, glass, toy-cluster and
//! creature scenes.
//!
//! All words are parsed strictly without requiring the `gpu` feature, so `scene3d check` and
//! `scene3d explain` work on every build. Rendering the GPU families (`Jelly`, `Glass`, `Toys`)
//! happens in `crate::gpu`.

use crate::document::{
    check_unknown, expect_object, expect_str, found, invalid_choice, parse_u32, parse_usize,
    parse_viewport, DocumentError, Viewport,
};
use crate::timeline::{
    Action, ActionVerb, CameraMotion, CameraMove, Shot, Timeline, DEFAULT_FPS, MAX_DURATION_SECS,
    MAX_FPS,
};
use serde_json::{Map, Value};
use std::fmt::Write as _;

/// Which rendering family a parsed v2 document targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentFamily {
    Cpu,
    Jelly,
    Glass,
    Toys,
    Megacity,
    Cyberdeck,
}

impl DocumentFamily {
    pub fn name(self) -> &'static str {
        match self {
            DocumentFamily::Cpu => "cpu",
            DocumentFamily::Jelly => "gpu_jelly",
            DocumentFamily::Glass => "gpu_glass",
            DocumentFamily::Toys => "gpu_toys",
            DocumentFamily::Megacity => "gpu_megacity",
            DocumentFamily::Cyberdeck => "gpu_cyberdeck",
        }
    }
}

/// Extended look words for GPU SDF and procedural world scenes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtLook {
    JellyNeon,
    GlassPrism,
    ToyStudio,
    TwilightBokeh,
    MegacityDay,
    DioramaNight,
    CrtRetro,
}

impl ExtLook {
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "jelly_neon" => Some(ExtLook::JellyNeon),
            "glass_prism" => Some(ExtLook::GlassPrism),
            "toy_studio" => Some(ExtLook::ToyStudio),
            "twilight_bokeh" => Some(ExtLook::TwilightBokeh),
            "megacity_day" => Some(ExtLook::MegacityDay),
            "diorama_night" => Some(ExtLook::DioramaNight),
            "crt_retro" => Some(ExtLook::CrtRetro),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ExtLook::JellyNeon => "jelly_neon",
            ExtLook::GlassPrism => "glass_prism",
            ExtLook::ToyStudio => "toy_studio",
            ExtLook::TwilightBokeh => "twilight_bokeh",
            ExtLook::MegacityDay => "megacity_day",
            ExtLook::DioramaNight => "diorama_night",
            ExtLook::CrtRetro => "crt_retro",
        }
    }
    pub fn default_exposure(self) -> f32 {
        match self {
            ExtLook::JellyNeon => 0.96,
            ExtLook::GlassPrism => 1.15,
            ExtLook::ToyStudio => 1.12,
            ExtLook::TwilightBokeh => 1.08,
            ExtLook::MegacityDay => 1.05,
            ExtLook::DioramaNight => 1.25,
            ExtLook::CrtRetro => 1.15,
        }
    }
}

/// Camera configuration shared by the extended GPU scenes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtCamera {
    pub around_deg: f32,
    pub above_deg: f32,
    pub distance_scale: f32,
    pub fov_y_deg: Option<f32>,
    pub aperture_scale: Option<f32>,
    pub lens_name: &'static str,
    pub aperture_name: &'static str,
}

impl Default for ExtCamera {
    fn default() -> Self {
        Self {
            around_deg: 0.0,
            above_deg: 0.0,
            distance_scale: 1.0,
            fov_y_deg: None,
            aperture_scale: None,
            lens_name: "default",
            aperture_name: "default",
        }
    }
}

/// Editable backdrop for GPU scenes.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtBackdrop {
    pub kind: &'static str,
    pub colors: Vec<u32>,
}

/// Jelly dome shape options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JellyNode {
    pub height: f32,
    pub flutes: u32,
    pub twist: f32,
    pub twist_word: &'static str,
    pub ior: f32,
    pub show_cherry: bool,
    pub show_rim: bool,
    pub pearls: u32,
    pub pearl_size: f32,
    pub base_color: Option<u32>,
    pub top_color: Option<u32>,
    pub cherry_color: Option<u32>,
}

impl Default for JellyNode {
    fn default() -> Self {
        Self {
            height: 1.50,
            flutes: 14,
            twist: 0.62,
            twist_word: "swirl",
            ior: 1.36,
            show_cherry: true,
            show_rim: true,
            pearls: 9,
            pearl_size: 1.0,
            base_color: None,
            top_color: None,
            cherry_color: None,
        }
    }
}

/// Glass form kinds matching `glass.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlassFormKind {
    Orb,
    Torus,
    Cube,
    Gem,
    Capsule,
    TwistBar,
    Coil,
    Knot,
    WavyRing,
    FlutedOrb,
}

impl GlassFormKind {
    pub const KNOWN: &'static [&'static str] = &[
        "orb",
        "torus",
        "cube",
        "gem",
        "capsule",
        "twist_bar",
        "coil",
        "knot",
        "wavy_ring",
        "fluted_orb",
    ];
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "orb" | "sphere" => Some(Self::Orb),
            "torus" | "ring" => Some(Self::Torus),
            "cube" | "box" => Some(Self::Cube),
            "gem" | "crystal" => Some(Self::Gem),
            "capsule" | "pill" => Some(Self::Capsule),
            "twist_bar" => Some(Self::TwistBar),
            "coil" | "spring" => Some(Self::Coil),
            "knot" => Some(Self::Knot),
            "wavy_ring" => Some(Self::WavyRing),
            "fluted_orb" => Some(Self::FlutedOrb),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Orb => "orb",
            Self::Torus => "torus",
            Self::Cube => "cube",
            Self::Gem => "gem",
            Self::Capsule => "capsule",
            Self::TwistBar => "twist_bar",
            Self::Coil => "coil",
            Self::Knot => "knot",
            Self::WavyRing => "wavy_ring",
            Self::FlutedOrb => "fluted_orb",
        }
    }
}

/// Glass shape node.
#[derive(Debug, Clone, PartialEq)]
pub struct GlassNode {
    pub id: String,
    pub form: GlassFormKind,
    pub size: f32,
    pub absorb: [f32; 3],
    pub tint_name: String,
    pub dispersion: f32,
    pub coating: f32,
    pub count: usize,
    pub spread: f32,
    pub depth_spread: f32,
    pub palette: Option<Vec<[f32; 3]>>,
}

/// Toy finish presets matching `toys/scene.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToyFinish {
    Gloss,
    Vinyl,
    Chrome,
    Pearl,
    Jelly,
    Lamp,
}

impl ToyFinish {
    pub const KNOWN: &'static [&'static str] =
        &["gloss", "vinyl", "chrome", "pearl", "jelly", "lamp"];
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "gloss" | "candy" => Some(Self::Gloss),
            "vinyl" | "matte" => Some(Self::Vinyl),
            "chrome" => Some(Self::Chrome),
            "pearl" => Some(Self::Pearl),
            "jelly" => Some(Self::Jelly),
            "lamp" => Some(Self::Lamp),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Gloss => "gloss",
            Self::Vinyl => "vinyl",
            Self::Chrome => "chrome",
            Self::Pearl => "pearl",
            Self::Jelly => "jelly",
            Self::Lamp => "lamp",
        }
    }
}

/// Toy pattern presets matching `toys/scene.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ToyPattern {
    Plain,
    Stripes { color: u32, scale: f32 },
    Dots { color: u32, scale: f32 },
    Swirl { color: u32, scale: f32 },
    Segments { color: u32, scale: f32 },
}

/// Toy shape kinds matching `toys/props.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToyKind {
    Flower,
    Rosette,
    Daisy,
    Block,
    Heart,
    Star,
    Ring,
    Swirl,
    Spring,
    Ball,
    Pill,
    JellyDrop,
    JellyBlock,
}

impl ToyKind {
    pub const KNOWN: &'static [&'static str] = &[
        "flower",
        "rosette",
        "daisy",
        "block",
        "heart",
        "star",
        "ring",
        "swirl",
        "spring",
        "ball",
        "pill",
        "jelly_drop",
        "jelly_block",
    ];
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "flower" => Some(Self::Flower),
            "rosette" => Some(Self::Rosette),
            "daisy" => Some(Self::Daisy),
            "block" => Some(Self::Block),
            "heart" => Some(Self::Heart),
            "star" => Some(Self::Star),
            "ring" => Some(Self::Ring),
            "swirl" => Some(Self::Swirl),
            "spring" => Some(Self::Spring),
            "ball" => Some(Self::Ball),
            "pill" => Some(Self::Pill),
            "jelly_drop" => Some(Self::JellyDrop),
            "jelly_block" => Some(Self::JellyBlock),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Flower => "flower",
            Self::Rosette => "rosette",
            Self::Daisy => "daisy",
            Self::Block => "block",
            Self::Heart => "heart",
            Self::Star => "star",
            Self::Ring => "ring",
            Self::Swirl => "swirl",
            Self::Spring => "spring",
            Self::Ball => "ball",
            Self::Pill => "pill",
            Self::JellyDrop => "jelly_drop",
            Self::JellyBlock => "jelly_block",
        }
    }
}

/// Editable toy shape node.
#[derive(Debug, Clone, PartialEq)]
pub struct ToyNode {
    pub id: String,
    pub kind: ToyKind,
    pub petals: u32,
    pub size: f32,
    pub smile: bool,
    pub finish: ToyFinish,
    pub color: Option<u32>,
    pub color2: Option<u32>,
    pub palette: Vec<u32>,
    pub pattern: ToyPattern,
    pub count: usize,
    pub spread: f32,
    pub loose: usize,
}

/// Editable creature node ("Pim").
#[derive(Debug, Clone, PartialEq)]
pub struct CreatureNode {
    pub id: String,
    pub skin: u32,
    pub skin_deep: u32,
    pub belly: u32,
    pub blush: u32,
    pub ear: u32,
    pub bead: u32,
    pub prop_lollipop: bool,
    pub lollipop_a: u32,
    pub lollipop_b: u32,
    pub heart_badge: bool,
    pub badge_color: u32,
    pub bokeh_count: usize,
}

impl Default for CreatureNode {
    fn default() -> Self {
        Self {
            id: "pim".to_string(),
            skin: 0x5fd3c0,
            skin_deep: 0x2fa9a0,
            belly: 0xfff0d6,
            blush: 0xff6f91,
            ear: 0xff5f57,
            bead: 0xffa326,
            prop_lollipop: true,
            lollipop_a: 0xff4f8f,
            lollipop_b: 0xfff0e4,
            heart_badge: true,
            badge_color: 0xff7a6b,
            bokeh_count: 26,
        }
    }
}

/// Procedural megacity / diorama world node.
#[derive(Debug, Clone, PartialEq)]
pub struct MegacityNode {
    pub id: String,
    pub night_diorama: bool,
    pub density: f32,
    pub height_scale: f32,
    pub bridge_level: f32,
    pub waterfall: bool,
    pub mist: f32,
    pub greenery: f32,
    pub traffic: f32,
    pub signage: Vec<String>,
    pub accent_color: u32,
    pub fog_color: u32,
}

impl Default for MegacityNode {
    fn default() -> Self {
        Self {
            id: "city".to_string(),
            night_diorama: false,
            density: 0.78,
            height_scale: 1.0,
            bridge_level: 1.0,
            waterfall: false,
            mist: 0.4,
            greenery: 0.75,
            traffic: 1.0,
            signage: vec![
                "MEGA CORP".to_string(),
                "FUTURE".to_string(),
                "미래도시".to_string(),
                "85".to_string(),
            ],
            accent_color: 0x24e5d8,
            fog_color: 0x3b6f76,
        }
    }
}

/// Procedural retro CRT command deck & cyberspace tunnel node.
#[derive(Debug, Clone, PartialEq)]
pub struct CyberdeckNode {
    pub id: String,
    pub cloud_density: f32,
    pub grid_glow: f32,
    pub scanlines: f32,
    pub grid_color: u32,
    pub console_color: u32,
}

impl Default for CyberdeckNode {
    fn default() -> Self {
        Self {
            id: "deck".to_string(),
            cloud_density: 1.0,
            grid_glow: 1.0,
            scanlines: 0.75,
            grid_color: 0xdff6ff,
            console_color: 0xff8826,
        }
    }
}

/// Parsed extended GPU scene document.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtDocument {
    pub family: DocumentFamily,
    pub viewport: Viewport,
    pub seed: u32,
    pub look: ExtLook,
    pub backdrop: ExtBackdrop,
    pub camera: ExtCamera,
    pub timeline: Option<Timeline>,
    pub jelly: Option<(String, JellyNode)>,
    pub glass_nodes: Vec<GlassNode>,
    pub toy_nodes: Vec<ToyNode>,
    pub creature: Option<CreatureNode>,
    pub megacity: Option<MegacityNode>,
    pub cyberdeck: Option<CyberdeckNode>,
}

impl ExtDocument {
    pub fn node_count(&self) -> usize {
        usize::from(self.jelly.is_some())
            + self.glass_nodes.len()
            + self.toy_nodes.len()
            + usize::from(self.creature.is_some())
            + usize::from(self.megacity.is_some())
            + usize::from(self.cyberdeck.is_some())
    }

    pub fn explain(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "scene3d document v2");
        let _ = writeln!(out, "  family: {}", self.family.name());
        let _ = writeln!(
            out,
            "  viewport: {}x{}",
            self.viewport.width, self.viewport.height
        );
        let _ = writeln!(out, "  seed: {}", self.seed);
        let _ = writeln!(out, "  look: {}", self.look.name());
        let _ = writeln!(
            out,
            "  backdrop: {} ({})",
            self.backdrop.kind,
            self.backdrop
                .colors
                .iter()
                .map(|c| format!("#{c:06x}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let _ = writeln!(
            out,
            "  camera: lens={} aperture={} around={:.1}° above={:.1}° distance_scale={:.2}",
            self.camera.lens_name,
            self.camera.aperture_name,
            self.camera.around_deg,
            self.camera.above_deg,
            self.camera.distance_scale
        );
        if let Some((id, j)) = &self.jelly {
            let _ = writeln!(
                out,
                "  node {id}: jelly_dome height={:.2} flutes={} twist={}({:.2}) ior={:.2} cherry={} pearls={} rim={}",
                j.height,
                j.flutes,
                j.twist_word,
                j.twist,
                j.ior,
                j.show_cherry,
                j.pearls,
                j.show_rim
            );
        }
        for g in &self.glass_nodes {
            let _ = writeln!(
                out,
                "  node {}: glass_form {} count={} size={:.2} tint={} dispersion={:.2} coating={:.2}",
                g.id,
                g.form.name(),
                g.count,
                g.size,
                g.tint_name,
                g.dispersion,
                g.coating
            );
        }
        for t in &self.toy_nodes {
            let _ = writeln!(
                out,
                "  node {}: toy {} count={} size={:.2} petals={} finish={} smile={} loose={}",
                t.id,
                t.kind.name(),
                t.count,
                t.size,
                t.petals,
                t.finish.name(),
                t.smile,
                t.loose
            );
        }
        if let Some(c) = &self.creature {
            let _ = writeln!(
                out,
                "  node {}: creature pim skin=#{:06x} belly=#{:06x} lollipop={} badge={} bokeh={}",
                c.id, c.skin, c.belly, c.prop_lollipop, c.heart_badge, c.bokeh_count
            );
        }
        if let Some(m) = &self.megacity {
            let _ = writeln!(
                out,
                "  node {}: megacity night={} density={:.2} height={:.2} waterfall={} greenery={:.2} traffic={:.2} signage={:?}",
                m.id, m.night_diorama, m.density, m.height_scale, m.waterfall, m.greenery, m.traffic, m.signage
            );
        }
        if let Some(d) = &self.cyberdeck {
            let _ = writeln!(
                out,
                "  node {}: cyberdeck clouds={:.2} grid_glow={:.2} scanlines={:.2}",
                d.id, d.cloud_density, d.grid_glow, d.scanlines
            );
        }
        if let Some(tl) = &self.timeline {
            write_timeline_explain(&mut out, tl);
        }
        out
    }
}

pub(crate) fn write_timeline_explain(out: &mut String, tl: &Timeline) {
    let _ = writeln!(
        out,
        "  timeline: duration={:.2}s fps={:.2} frames={} loop={}",
        tl.duration,
        tl.fps,
        tl.frame_count(),
        tl.loop_seamless
    );
    for (i, shot) in tl.shots.iter().enumerate() {
        let cam = shot
            .camera
            .map(|c| format!("{}({:.2})", c.kind.name(), c.amount))
            .unwrap_or_else(|| "static".to_string());
        let acts = if shot.actions.is_empty() {
            "none".to_string()
        } else {
            shot.actions
                .iter()
                .map(|a| {
                    format!(
                        "{}:{}({:.2}x{})",
                        a.target,
                        a.verb.name(),
                        a.amount,
                        a.cycles
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(
            out,
            "    shot[{i}]: {:.2}s..{:.2}s camera={cam} actions=[{acts}]",
            shot.from, shot.to
        );
    }
}

/// Returns `true` if this root JSON object uses extended (GPU) looks or shape types.
pub(crate) fn is_extended_document(root: &Map<String, Value>) -> bool {
    if let Some(look) = root.get("look").and_then(Value::as_str) {
        if ExtLook::parse(look).is_some() {
            return true;
        }
    }
    if let Some(nodes) = root.get("nodes").and_then(Value::as_array) {
        for node in nodes {
            if let Some(ty) = node
                .get("shape")
                .and_then(|s| s.get("type"))
                .and_then(Value::as_str)
            {
                if matches!(
                    ty,
                    "jelly_dome" | "glass_form" | "toy" | "creature" | "megacity" | "cyberdeck"
                ) {
                    return true;
                }
            }
        }
    }
    false
}

/// Named colour palettes available to extended documents.
pub(crate) fn palette_hex(name: &str) -> Option<Vec<u32>> {
    match name {
        "candy" => Some(vec![
            0xff7416, 0xffb30f, 0xffdc33, 0xff3d8f, 0x1f4fe0, 0x46b4ff, 0xa982ff, 0x4fdcae,
            0x35b53f, 0xe4142f,
        ]),
        "pastel" => Some(vec![
            0xff9fc0, 0xffe4b5, 0xc8e6ff, 0xd8c8ff, 0xb8f0d8, 0xfff0da, 0xffb6a3,
        ]),
        "neon" => Some(vec![
            0x05f2db, 0x227dff, 0xa13dff, 0xff2e88, 0xff9929, 0xfff042,
        ]),
        _ => None,
    }
}

pub(crate) fn glass_absorb_preset(name: &str) -> Option<[f32; 3]> {
    match name {
        "clear" => Some([0.03, 0.025, 0.015]),
        "ice" => Some([0.20, 0.08, 0.02]),
        "lilac" => Some([0.10, 0.20, 0.03]),
        "amber" => Some([0.02, 0.10, 0.32]),
        "rose" => Some([0.02, 0.24, 0.10]),
        "mint" => Some([0.22, 0.02, 0.10]),
        _ => None,
    }
}

fn glass_absorb_from_hex(rgb: u32) -> [f32; 3] {
    let r = ((rgb >> 16) & 0xff) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xff) as f32 / 255.0;
    let b = (rgb & 0xff) as f32 / 255.0;
    [
        (1.0 - r).max(0.01) * 0.34,
        (1.0 - g).max(0.01) * 0.34,
        (1.0 - b).max(0.01) * 0.34,
    ]
}

pub(crate) fn parse_hex_u32(text: &str) -> Option<u32> {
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
            let mut val = 0u32;
            for &b in bytes {
                let n = nibble(b)?;
                val = (val << 8) | (n << 4) | n;
            }
            Some(val)
        }
        6 => {
            let mut val = 0u32;
            for &b in bytes {
                val = (val << 4) | nibble(b)?;
            }
            Some(val)
        }
        _ => None,
    }
}

fn parse_color_field(v: &Value, path: &str, field: &str) -> Result<u32, DocumentError> {
    let text = expect_str(v, path, field)?;
    parse_hex_u32(text).ok_or_else(|| DocumentError::InvalidColor {
        path: path.into(),
        field: field.into(),
        value: text.into(),
    })
}

fn parse_f32(v: &Value, path: &str, field: &str) -> Result<f32, DocumentError> {
    let n = v.as_f64().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: field.into(),
        expected: "number".into(),
        found: found(v),
    })?;
    if !n.is_finite() {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: field.into(),
            message: "must be finite".into(),
        });
    }
    Ok(n as f32)
}

fn parse_f64(v: &Value, path: &str, field: &str) -> Result<f64, DocumentError> {
    let n = v.as_f64().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: field.into(),
        expected: "number".into(),
        found: found(v),
    })?;
    if !n.is_finite() {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: field.into(),
            message: "must be finite".into(),
        });
    }
    Ok(n)
}

fn parse_bool(v: &Value, path: &str, field: &str) -> Result<bool, DocumentError> {
    v.as_bool().ok_or_else(|| DocumentError::InvalidType {
        path: path.into(),
        field: field.into(),
        expected: "boolean".into(),
        found: found(v),
    })
}

/// Parses the optional `timeline` section for any v2 document (CPU or GPU).
pub(crate) fn parse_timeline(
    v: &Value,
    path: &str,
    valid_ids: &[String],
) -> Result<Timeline, DocumentError> {
    let obj = expect_object(v, path)?;
    check_unknown(obj, path, &["duration", "fps", "loop", "shots"])?;
    let duration = match obj.get("duration") {
        Some(v) => parse_f64(v, path, "duration")?,
        None => {
            return Err(DocumentError::MissingField {
                path: path.into(),
                field: "duration".into(),
            })
        }
    };
    if duration <= 0.0 || duration > MAX_DURATION_SECS {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: "duration".into(),
            message: format!("must be in (0, {MAX_DURATION_SECS}] seconds"),
        });
    }
    let fps = match obj.get("fps") {
        Some(v) => parse_f64(v, path, "fps")?,
        None => DEFAULT_FPS,
    };
    if fps <= 0.0 || fps > MAX_FPS {
        return Err(DocumentError::InvalidValue {
            path: path.into(),
            field: "fps".into(),
            message: format!("must be in (0, {MAX_FPS}]"),
        });
    }
    let loop_seamless = match obj.get("loop") {
        Some(v) => parse_bool(v, path, "loop")?,
        None => true,
    };
    let shots = match obj.get("shots") {
        None => Vec::new(),
        Some(sv) => {
            let arr = sv.as_array().ok_or_else(|| DocumentError::InvalidType {
                path: path.into(),
                field: "shots".into(),
                expected: "array".into(),
                found: found(sv),
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let sp = format!("{path}.shots[{i}]");
                let so = expect_object(item, &sp)?;
                check_unknown(so, &sp, &["from", "to", "camera", "actions"])?;
                let from = match so.get("from") {
                    Some(v) => parse_f64(v, &sp, "from")?,
                    None => 0.0,
                };
                let to = match so.get("to") {
                    Some(v) => parse_f64(v, &sp, "to")?,
                    None => duration,
                };
                if from < 0.0 || to <= from || to > duration + 1e-6 {
                    return Err(DocumentError::InvalidValue {
                        path: sp,
                        field: "to".into(),
                        message: format!("shot interval must satisfy 0 <= from < to <= {duration}"),
                    });
                }
                let camera = match so.get("camera") {
                    None => None,
                    Some(cv) => {
                        let cp = format!("{sp}.camera");
                        let co = expect_object(cv, &cp)?;
                        check_unknown(co, &cp, &["move", "amount"])?;
                        let mv_str = match co.get("move") {
                            Some(v) => expect_str(v, &cp, "move")?,
                            None => "static",
                        };
                        let kind = CameraMove::parse(mv_str).ok_or_else(|| {
                            invalid_choice(&cp, "move", mv_str, CameraMove::KNOWN)
                        })?;
                        let amount = match co.get("amount") {
                            Some(v) => parse_f32(v, &cp, "amount")?,
                            None => kind.default_amount(),
                        };
                        Some(CameraMotion { kind, amount })
                    }
                };
                let actions = match so.get("actions") {
                    None => Vec::new(),
                    Some(av) => {
                        let aarr = av.as_array().ok_or_else(|| DocumentError::InvalidType {
                            path: sp.clone(),
                            field: "actions".into(),
                            expected: "array".into(),
                            found: found(av),
                        })?;
                        let mut acts = Vec::with_capacity(aarr.len());
                        for (j, act_v) in aarr.iter().enumerate() {
                            let ap = format!("{sp}.actions[{j}]");
                            let ao = expect_object(act_v, &ap)?;
                            check_unknown(ao, &ap, &["target", "verb", "amount", "cycles"])?;
                            let target = match ao.get("target") {
                                Some(v) => expect_str(v, &ap, "target")?.to_string(),
                                None => "all".to_string(),
                            };
                            if target != "all" && !valid_ids.contains(&target) {
                                return Err(DocumentError::InvalidValue {
                                    path: ap,
                                    field: "target".into(),
                                    message: format!(
                                        "unknown node id `{target}`; expected `all` or one of {}",
                                        valid_ids.join(", ")
                                    ),
                                });
                            }
                            let verb_s = match ao.get("verb") {
                                Some(v) => expect_str(v, &ap, "verb")?,
                                None => {
                                    return Err(DocumentError::MissingField {
                                        path: ap,
                                        field: "verb".into(),
                                    })
                                }
                            };
                            let verb = ActionVerb::parse(verb_s).ok_or_else(|| {
                                invalid_choice(&ap, "verb", verb_s, ActionVerb::KNOWN)
                            })?;
                            let amount = match ao.get("amount") {
                                Some(v) => parse_f32(v, &ap, "amount")?,
                                None => verb.default_amount(),
                            };
                            let cycles = match ao.get("cycles") {
                                Some(v) => parse_u32(v, &ap, "cycles")?.clamp(1, 64),
                                None => 1,
                            };
                            acts.push(Action {
                                target,
                                verb,
                                amount,
                                cycles,
                            });
                        }
                        acts
                    }
                };
                out.push(Shot {
                    from,
                    to,
                    camera,
                    actions,
                });
            }
            out
        }
    };
    Ok(Timeline {
        duration,
        fps,
        loop_seamless,
        shots,
    })
}

pub(crate) fn parse_extended_document(
    root: &Map<String, Value>,
) -> Result<ExtDocument, DocumentError> {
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

    let mut jelly = None;
    let mut glass_nodes = Vec::new();
    let mut toy_nodes = Vec::new();
    let mut creature = None;
    let mut megacity = None;
    let mut cyberdeck = None;
    let mut ids = Vec::new();

    for (i, nv) in nodes_array.iter().enumerate() {
        let path = format!("$.nodes[{i}]");
        let no = expect_object(nv, &path)?;
        check_unknown(no, &path, &["id", "shape", "material", "arrange"])?;
        let id = match no.get("id") {
            Some(v) => expect_str(v, &path, "id")?.to_string(),
            None => {
                return Err(DocumentError::MissingField {
                    path,
                    field: "id".into(),
                })
            }
        };
        if id.is_empty() {
            return Err(DocumentError::InvalidValue {
                path,
                field: "id".into(),
                message: "must not be empty".into(),
            });
        }
        if id == "ground" {
            return Err(DocumentError::InvalidValue {
                path,
                field: "id".into(),
                message: "`ground` is reserved for the backdrop".into(),
            });
        }
        if ids.contains(&id) {
            return Err(DocumentError::DuplicateId { path, id });
        }
        let shape_v = no.get("shape").ok_or_else(|| DocumentError::MissingField {
            path: path.clone(),
            field: "shape".into(),
        })?;
        let shape_path = format!("{path}.shape");
        let so = expect_object(shape_v, &shape_path)?;
        let stype = match so.get("type") {
            Some(v) => expect_str(v, &shape_path, "type")?,
            None => {
                return Err(DocumentError::MissingField {
                    path: shape_path,
                    field: "type".into(),
                })
            }
        };
        match stype {
            "jelly_dome" => {
                if jelly.is_some() {
                    return Err(DocumentError::InvalidValue {
                        path,
                        field: "shape".into(),
                        message: "a jelly scene supports one jelly_dome hero node".into(),
                    });
                }
                let node = parse_jelly_node(so, no, &shape_path, &path)?;
                jelly = Some((id.clone(), node));
            }
            "glass_form" => {
                let node = parse_glass_node(id.clone(), so, no, &shape_path, &path)?;
                glass_nodes.push(node);
            }
            "toy" => {
                let node = parse_toy_node(id.clone(), so, no, &shape_path, &path)?;
                toy_nodes.push(node);
            }
            "creature" => {
                if creature.is_some() {
                    return Err(DocumentError::InvalidValue {
                        path,
                        field: "shape".into(),
                        message: "a creature scene supports one creature hero node".into(),
                    });
                }
                let node = parse_creature_node(id.clone(), so, no, &shape_path, &path)?;
                creature = Some(node);
            }
            "megacity" => {
                if megacity.is_some() {
                    return Err(DocumentError::InvalidValue {
                        path,
                        field: "shape".into(),
                        message: "a world scene supports one megacity node".into(),
                    });
                }
                megacity = Some(parse_megacity_node(id.clone(), so, no, &shape_path, &path)?);
            }
            "cyberdeck" => {
                if cyberdeck.is_some() {
                    return Err(DocumentError::InvalidValue {
                        path,
                        field: "shape".into(),
                        message: "a world scene supports one cyberdeck node".into(),
                    });
                }
                cyberdeck = Some(parse_cyberdeck_node(
                    id.clone(),
                    so,
                    no,
                    &shape_path,
                    &path,
                )?);
            }
            other => {
                return Err(invalid_choice(
                    &shape_path,
                    "type",
                    other,
                    &[
                        "inflate",
                        "jelly_dome",
                        "glass_form",
                        "toy",
                        "creature",
                        "megacity",
                        "cyberdeck",
                    ],
                ));
            }
        }
        ids.push(id);
    }

    let has_jelly = jelly.is_some();
    let has_glass = !glass_nodes.is_empty();
    let has_toys = !toy_nodes.is_empty() || creature.is_some();
    let has_city = megacity.is_some();
    let has_deck = cyberdeck.is_some();
    let families = usize::from(has_jelly)
        + usize::from(has_glass)
        + usize::from(has_toys)
        + usize::from(has_city)
        + usize::from(has_deck);
    if families > 1 {
        return Err(DocumentError::InvalidValue {
            path: "$".into(),
            field: "nodes".into(),
            message: "cannot mix incompatible scene families in one document".into(),
        });
    }
    let family = if has_jelly {
        DocumentFamily::Jelly
    } else if has_glass {
        DocumentFamily::Glass
    } else if has_city {
        DocumentFamily::Megacity
    } else if has_deck {
        DocumentFamily::Cyberdeck
    } else {
        DocumentFamily::Toys
    };

    let look = match root.get("look") {
        Some(v) => {
            let w = expect_str(v, "$", "look")?;
            ExtLook::parse(w).ok_or_else(|| {
                invalid_choice(
                    "$",
                    "look",
                    w,
                    &[
                        "candy_pop",
                        "plain",
                        "jelly_neon",
                        "glass_prism",
                        "toy_studio",
                        "twilight_bokeh",
                        "megacity_day",
                        "diorama_night",
                        "crt_retro",
                    ],
                )
            })?
        }
        None => match family {
            DocumentFamily::Jelly => ExtLook::JellyNeon,
            DocumentFamily::Glass => ExtLook::GlassPrism,
            DocumentFamily::Megacity => ExtLook::MegacityDay,
            DocumentFamily::Cyberdeck => ExtLook::CrtRetro,
            DocumentFamily::Toys if creature.is_some() => ExtLook::TwilightBokeh,
            _ => ExtLook::ToyStudio,
        },
    };
    if let Some(m) = &mut megacity {
        if look == ExtLook::DioramaNight {
            m.night_diorama = true;
            if m.fog_color == 0x3b6f76 {
                m.fog_color = 0x1e2530;
            }
        }
    }

    let backdrop = parse_ext_backdrop(root.get("backdrop"), look)?;
    let camera = parse_ext_camera(root.get("camera"))?;
    let timeline = match root.get("timeline") {
        Some(tv) => Some(parse_timeline(tv, "$.timeline", &ids)?),
        None => None,
    };

    Ok(ExtDocument {
        family,
        viewport,
        seed,
        look,
        backdrop,
        camera,
        timeline,
        jelly,
        glass_nodes,
        toy_nodes,
        creature,
        megacity,
        cyberdeck,
    })
}

fn parse_ext_backdrop(v: Option<&Value>, look: ExtLook) -> Result<ExtBackdrop, DocumentError> {
    let default = match look {
        ExtLook::JellyNeon => ExtBackdrop {
            kind: "dark",
            colors: vec![0x06040a],
        },
        ExtLook::GlassPrism => ExtBackdrop {
            kind: "dark",
            colors: vec![0x0c0c10],
        },
        ExtLook::ToyStudio => ExtBackdrop {
            kind: "sweep",
            colors: vec![0xfbe9e4, 0xf8e4ec],
        },
        ExtLook::TwilightBokeh => ExtBackdrop {
            kind: "sweep",
            colors: vec![0xe8aeb2, 0x8e74ab],
        },
        ExtLook::MegacityDay => ExtBackdrop {
            kind: "flat",
            colors: vec![0x3b6f76],
        },
        ExtLook::DioramaNight => ExtBackdrop {
            kind: "dark",
            colors: vec![0x1e2530],
        },
        ExtLook::CrtRetro => ExtBackdrop {
            kind: "dark",
            colors: vec![0x050404],
        },
    };
    let Some(v) = v else {
        return Ok(default);
    };
    let obj = expect_object(v, "$.backdrop")?;
    check_unknown(obj, "$.backdrop", &["type", "colors", "blend"])?;
    let kind = match obj.get("type") {
        Some(v) => match expect_str(v, "$.backdrop", "type")? {
            "flat" => "flat",
            "sweep" => "sweep",
            "dark" => "dark",
            other => {
                return Err(invalid_choice(
                    "$.backdrop",
                    "type",
                    other,
                    &["flat", "sweep", "dark"],
                ))
            }
        },
        None => default.kind,
    };
    let colors = match obj.get("colors") {
        None => default.colors,
        Some(cv) => {
            let list = cv.as_array().ok_or_else(|| DocumentError::InvalidType {
                path: "$.backdrop".into(),
                field: "colors".into(),
                expected: "array of 1 or 2 colors".into(),
                found: found(cv),
            })?;
            if !(1..=2).contains(&list.len()) {
                return Err(DocumentError::InvalidValue {
                    path: "$.backdrop".into(),
                    field: "colors".into(),
                    message: "expected 1 or 2 colors".into(),
                });
            }
            let mut out = Vec::with_capacity(list.len());
            for item in list {
                out.push(parse_color_field(item, "$.backdrop", "colors")?);
            }
            out
        }
    };
    Ok(ExtBackdrop { kind, colors })
}

fn parse_ext_camera(v: Option<&Value>) -> Result<ExtCamera, DocumentError> {
    let Some(v) = v else {
        return Ok(ExtCamera::default());
    };
    let obj = expect_object(v, "$.camera")?;
    check_unknown(
        obj,
        "$.camera",
        &[
            "view", "lens", "tilt", "around", "above", "distance", "aperture",
        ],
    )?;
    if let Some(view) = obj.get("view") {
        let w = expect_str(view, "$.camera", "view")?;
        if !matches!(w, "orbit" | "flat_lay" | "hero") {
            return Err(invalid_choice(
                "$.camera",
                "view",
                w,
                &["orbit", "flat_lay", "hero"],
            ));
        }
    }
    let (lens_name, fov_y_deg) = match obj.get("lens") {
        None => ("default", None),
        Some(lv) => match expect_str(lv, "$.camera", "lens")? {
            "long" => ("long", Some(18.0)),
            "normal" => ("normal", Some(26.0)),
            "wide" => ("wide", Some(38.0)),
            other => {
                return Err(invalid_choice(
                    "$.camera",
                    "lens",
                    other,
                    &["long", "normal", "wide"],
                ))
            }
        },
    };
    let mut above_deg = match obj.get("tilt") {
        None => 0.0,
        Some(tv) => match expect_str(tv, "$.camera", "tilt")? {
            "none" => 0.0,
            "slight" => 6.0,
            "strong" => 18.0,
            other => {
                return Err(invalid_choice(
                    "$.camera",
                    "tilt",
                    other,
                    &["none", "slight", "strong"],
                ))
            }
        },
    };
    let around_deg = match obj.get("around") {
        Some(v) => parse_f32(v, "$.camera", "around")?.clamp(-360.0, 360.0),
        None => 0.0,
    };
    if let Some(v) = obj.get("above") {
        above_deg = parse_f32(v, "$.camera", "above")?.clamp(-75.0, 75.0);
    }
    let distance_scale = match obj.get("distance") {
        Some(v) => {
            let d = parse_f32(v, "$.camera", "distance")?;
            if !(0.25..=5.0).contains(&d) {
                return Err(DocumentError::InvalidValue {
                    path: "$.camera".into(),
                    field: "distance".into(),
                    message: "must be between 0.25 and 5.0 (multiplier on default distance)".into(),
                });
            }
            d
        }
        None => 1.0,
    };
    let (aperture_name, aperture_scale) = match obj.get("aperture") {
        None => ("default", None),
        Some(av) => match expect_str(av, "$.camera", "aperture")? {
            "none" => ("none", Some(0.0)),
            "soft" => ("soft", Some(0.6)),
            "medium" => ("medium", Some(1.0)),
            "strong" => ("strong", Some(2.0)),
            other => {
                return Err(invalid_choice(
                    "$.camera",
                    "aperture",
                    other,
                    &["none", "soft", "medium", "strong"],
                ))
            }
        },
    };
    Ok(ExtCamera {
        around_deg,
        above_deg,
        distance_scale,
        fov_y_deg,
        aperture_scale,
        lens_name,
        aperture_name,
    })
}

fn parse_jelly_node(
    so: &Map<String, Value>,
    no: &Map<String, Value>,
    shape_path: &str,
    node_path: &str,
) -> Result<JellyNode, DocumentError> {
    check_unknown(
        so,
        shape_path,
        &[
            "type",
            "flutes",
            "twist",
            "height",
            "cherry",
            "pearls",
            "rim",
            "pearl_size",
        ],
    )?;
    let mut node = JellyNode::default();
    if let Some(v) = so.get("flutes") {
        let f = parse_u32(v, shape_path, "flutes")?;
        if !(4..=32).contains(&f) {
            return Err(DocumentError::InvalidValue {
                path: shape_path.into(),
                field: "flutes".into(),
                message: "must be between 4 and 32".into(),
            });
        }
        node.flutes = f;
    }
    if let Some(v) = so.get("twist") {
        if let Some(word) = v.as_str() {
            let (tw, label) = match word {
                "none" => (0.0, "none"),
                "gentle" => (0.30, "gentle"),
                "swirl" => (0.62, "swirl"),
                "spiral" => (1.10, "spiral"),
                other => {
                    return Err(invalid_choice(
                        shape_path,
                        "twist",
                        other,
                        &["none", "gentle", "swirl", "spiral"],
                    ))
                }
            };
            node.twist = tw;
            node.twist_word = label;
        } else {
            node.twist = parse_f32(v, shape_path, "twist")?.clamp(-2.5, 2.5);
            node.twist_word = "custom";
        }
    }
    if let Some(v) = so.get("height") {
        node.height = parse_f32(v, shape_path, "height")?.clamp(0.7, 2.2);
    }
    if let Some(v) = so.get("cherry") {
        node.show_cherry = parse_bool(v, shape_path, "cherry")?;
    }
    if let Some(v) = so.get("rim") {
        node.show_rim = parse_bool(v, shape_path, "rim")?;
    }
    if let Some(v) = so.get("pearls") {
        node.pearls = parse_u32(v, shape_path, "pearls")?.min(24);
    }
    if let Some(v) = so.get("pearl_size") {
        node.pearl_size = parse_f32(v, shape_path, "pearl_size")?.clamp(0.4, 2.2);
    }
    if let Some(mv) = no.get("material") {
        let mp = format!("{node_path}.material");
        let mo = expect_object(mv, &mp)?;
        check_unknown(
            mo,
            &mp,
            &["preset", "color", "color2", "cherry_color", "ior"],
        )?;
        if let Some(pv) = mo.get("preset") {
            let w = expect_str(pv, &mp, "preset")?;
            if !matches!(w, "iridescent" | "jelly") {
                return Err(invalid_choice(&mp, "preset", w, &["iridescent", "jelly"]));
            }
        }
        if let Some(v) = mo.get("color") {
            node.base_color = Some(parse_color_field(v, &mp, "color")?);
        }
        if let Some(v) = mo.get("color2") {
            node.top_color = Some(parse_color_field(v, &mp, "color2")?);
        }
        if let Some(v) = mo.get("cherry_color") {
            node.cherry_color = Some(parse_color_field(v, &mp, "cherry_color")?);
        }
        if let Some(v) = mo.get("ior") {
            node.ior = parse_f32(v, &mp, "ior")?.clamp(1.10, 2.20);
        }
    }
    if let Some(av) = no.get("arrange") {
        let ap = format!("{node_path}.arrange");
        let ao = expect_object(av, &ap)?;
        check_unknown(ao, &ap, &["type"])?;
        if let Some(tv) = ao.get("type") {
            let w = expect_str(tv, &ap, "type")?;
            if w != "center" {
                return Err(invalid_choice(&ap, "type", w, &["center"]));
            }
        }
    }
    Ok(node)
}

fn parse_megacity_node(
    id: String,
    so: &Map<String, Value>,
    no: &Map<String, Value>,
    shape_path: &str,
    node_path: &str,
) -> Result<MegacityNode, DocumentError> {
    check_unknown(
        so,
        shape_path,
        &[
            "type",
            "density",
            "height",
            "skybridges",
            "waterfall",
            "mist",
            "greenery",
            "traffic",
            "signage",
        ],
    )?;
    let mut node = MegacityNode {
        id,
        ..MegacityNode::default()
    };
    if let Some(v) = so.get("density") {
        node.density = if let Some(w) = v.as_str() {
            match w {
                "sparse" => 0.35,
                "normal" => 0.62,
                "dense" => 0.88,
                other => {
                    return Err(invalid_choice(
                        shape_path,
                        "density",
                        other,
                        &["sparse", "normal", "dense"],
                    ))
                }
            }
        } else {
            parse_f32(v, shape_path, "density")?.clamp(0.1, 1.0)
        };
    }
    if let Some(v) = so.get("height") {
        node.height_scale = if let Some(w) = v.as_str() {
            match w {
                "low" => 0.65,
                "mid" => 1.0,
                "towering" => 1.25,
                other => {
                    return Err(invalid_choice(
                        shape_path,
                        "height",
                        other,
                        &["low", "mid", "towering"],
                    ))
                }
            }
        } else {
            parse_f32(v, shape_path, "height")?.clamp(0.4, 2.0)
        };
    }
    if let Some(v) = so.get("skybridges") {
        node.bridge_level = if let Some(b) = v.as_bool() {
            if b {
                1.0
            } else {
                0.0
            }
        } else {
            parse_f32(v, shape_path, "skybridges")?.clamp(0.0, 1.5)
        };
    }
    if let Some(v) = so.get("waterfall") {
        node.waterfall = parse_bool(v, shape_path, "waterfall")?;
    }
    if let Some(v) = so.get("mist") {
        node.mist = parse_f32(v, shape_path, "mist")?.clamp(0.0, 2.0);
    }
    if let Some(v) = so.get("greenery") {
        node.greenery = if let Some(b) = v.as_bool() {
            if b {
                0.85
            } else {
                0.0
            }
        } else {
            parse_f32(v, shape_path, "greenery")?.clamp(0.0, 1.5)
        };
    }
    if let Some(v) = so.get("traffic") {
        node.traffic = if let Some(w) = v.as_str() {
            match w {
                "none" => 0.0,
                "calm" => 0.5,
                "busy" => 1.0,
                other => {
                    return Err(invalid_choice(
                        shape_path,
                        "traffic",
                        other,
                        &["none", "calm", "busy"],
                    ))
                }
            }
        } else {
            parse_f32(v, shape_path, "traffic")?.clamp(0.0, 2.0)
        };
    }
    if let Some(v) = so.get("signage") {
        let arr = v.as_array().ok_or_else(|| DocumentError::InvalidType {
            path: shape_path.into(),
            field: "signage".into(),
            expected: "array of strings".into(),
            found: found(v),
        })?;
        let mut labels = Vec::with_capacity(arr.len());
        for item in arr {
            labels.push(expect_str(item, shape_path, "signage")?.to_string());
        }
        node.signage = labels;
    }
    if let Some(mv) = no.get("material") {
        let mp = format!("{node_path}.material");
        let mo = expect_object(mv, &mp)?;
        check_unknown(mo, &mp, &["preset", "accent", "fog", "signage"])?;
        if let Some(v) = mo.get("accent") {
            node.accent_color = parse_color_field(v, &mp, "accent")?;
        }
        if let Some(v) = mo.get("fog") {
            node.fog_color = parse_color_field(v, &mp, "fog")?;
        }
        if let Some(v) = mo.get("signage") {
            let arr = v.as_array().ok_or_else(|| DocumentError::InvalidType {
                path: mp.clone(),
                field: "signage".into(),
                expected: "array of strings".into(),
                found: found(v),
            })?;
            let mut labels = Vec::with_capacity(arr.len());
            for item in arr {
                labels.push(expect_str(item, &mp, "signage")?.to_string());
            }
            node.signage = labels;
        }
    }
    Ok(node)
}

fn parse_cyberdeck_node(
    id: String,
    so: &Map<String, Value>,
    no: &Map<String, Value>,
    shape_path: &str,
    node_path: &str,
) -> Result<CyberdeckNode, DocumentError> {
    check_unknown(
        so,
        shape_path,
        &["type", "clouds", "grid_glow", "scanlines"],
    )?;
    let mut node = CyberdeckNode {
        id,
        ..CyberdeckNode::default()
    };
    if let Some(v) = so.get("clouds") {
        node.cloud_density = if let Some(b) = v.as_bool() {
            if b {
                1.0
            } else {
                0.0
            }
        } else {
            parse_f32(v, shape_path, "clouds")?.clamp(0.0, 2.5)
        };
    }
    if let Some(v) = so.get("grid_glow") {
        node.grid_glow = parse_f32(v, shape_path, "grid_glow")?.clamp(0.0, 2.5);
    }
    if let Some(v) = so.get("scanlines") {
        node.scanlines = parse_f32(v, shape_path, "scanlines")?.clamp(0.0, 1.0);
    }
    if let Some(mv) = no.get("material") {
        let mp = format!("{node_path}.material");
        let mo = expect_object(mv, &mp)?;
        check_unknown(mo, &mp, &["preset", "grid", "console"])?;
        if let Some(v) = mo.get("grid") {
            node.grid_color = parse_color_field(v, &mp, "grid")?;
        }
        if let Some(v) = mo.get("console") {
            node.console_color = parse_color_field(v, &mp, "console")?;
        }
    }
    Ok(node)
}

fn parse_glass_node(
    id: String,
    so: &Map<String, Value>,
    no: &Map<String, Value>,
    shape_path: &str,
    node_path: &str,
) -> Result<GlassNode, DocumentError> {
    check_unknown(so, shape_path, &["type", "form", "size"])?;
    let form_s = match so.get("form") {
        Some(v) => expect_str(v, shape_path, "form")?,
        None => "orb",
    };
    let form = GlassFormKind::parse(form_s)
        .ok_or_else(|| invalid_choice(shape_path, "form", form_s, GlassFormKind::KNOWN))?;
    let size = match so.get("size") {
        Some(v) => parse_f32(v, shape_path, "size")?.clamp(0.25, 2.5),
        None => 1.0,
    };
    let mut absorb = [0.03, 0.025, 0.015];
    let mut tint_name = "clear".to_string();
    let mut dispersion = 1.0;
    let mut coating = 0.0;
    let mut palette = None;

    if let Some(mv) = no.get("material") {
        let mp = format!("{node_path}.material");
        let mo = expect_object(mv, &mp)?;
        check_unknown(
            mo,
            &mp,
            &["preset", "tint", "color", "colors", "dispersion", "coating"],
        )?;
        if let Some(pv) = mo.get("preset") {
            let w = expect_str(pv, &mp, "preset")?;
            if !matches!(w, "glass" | "iridescent" | "crystal") {
                return Err(invalid_choice(
                    &mp,
                    "preset",
                    w,
                    &["glass", "iridescent", "crystal"],
                ));
            }
            if w == "iridescent" {
                coating = 0.35;
            } else if w == "crystal" {
                dispersion = 1.35;
            }
        }
        if let Some(tv) = mo.get("tint") {
            let w = expect_str(tv, &mp, "tint")?;
            if let Some(p) = glass_absorb_preset(w) {
                absorb = p;
                tint_name = w.to_string();
            } else if let Some(rgb) = parse_hex_u32(w) {
                absorb = glass_absorb_from_hex(rgb);
                tint_name = w.to_ascii_lowercase();
            } else {
                return Err(invalid_choice(
                    &mp,
                    "tint",
                    w,
                    &["clear", "ice", "lilac", "amber", "rose", "mint"],
                ));
            }
        }
        if let Some(cv) = mo.get("color") {
            let rgb = parse_color_field(cv, &mp, "color")?;
            absorb = glass_absorb_from_hex(rgb);
            tint_name = format!("#{rgb:06x}");
        }
        if let Some(cv) = mo.get("colors") {
            let cp = format!("{mp}.colors");
            let co = expect_object(cv, &cp)?;
            check_unknown(co, &cp, &["palette", "assign"])?;
            let pname = match co.get("palette") {
                Some(v) => expect_str(v, &cp, "palette")?,
                None => "glass_tints",
            };
            palette = match pname {
                "glass_tints" => Some(vec![
                    [0.03, 0.025, 0.015],
                    [0.20, 0.08, 0.02],
                    [0.10, 0.20, 0.03],
                    [0.02, 0.10, 0.32],
                    [0.02, 0.24, 0.10],
                    [0.22, 0.02, 0.10],
                ]),
                other => palette_hex(other)
                    .map(|hexes| hexes.into_iter().map(glass_absorb_from_hex).collect()),
            };
            if palette.is_none() {
                return Err(invalid_choice(
                    &cp,
                    "palette",
                    pname,
                    &["glass_tints", "candy", "pastel", "neon"],
                ));
            }
            tint_name = format!("palette:{pname}");
        }
        if let Some(v) = mo.get("dispersion") {
            dispersion = parse_f32(v, &mp, "dispersion")?.clamp(0.0, 3.0);
        }
        if let Some(v) = mo.get("coating") {
            coating = parse_f32(v, &mp, "coating")?.clamp(0.0, 1.0);
        }
    }

    let mut count = 1usize;
    let mut spread = 0.78f32;
    let mut depth_spread = 1.1f32;
    if let Some(av) = no.get("arrange") {
        let ap = format!("{node_path}.arrange");
        let ao = expect_object(av, &ap)?;
        check_unknown(ao, &ap, &["type", "count", "spread", "depth"])?;
        let atype = match ao.get("type") {
            Some(v) => expect_str(v, &ap, "type")?,
            None => "float",
        };
        if !matches!(atype, "float" | "center") {
            return Err(invalid_choice(&ap, "type", atype, &["float", "center"]));
        }
        if let Some(v) = ao.get("count") {
            count = parse_usize(v, &ap, "count")?.clamp(1, 48);
        }
        if let Some(v) = ao.get("spread") {
            spread = match expect_str(v, &ap, "spread")? {
                "tight" => 0.55,
                "normal" => 0.78,
                "wide" => 0.92,
                other => {
                    return Err(invalid_choice(
                        &ap,
                        "spread",
                        other,
                        &["tight", "normal", "wide"],
                    ))
                }
            };
        }
        if let Some(v) = ao.get("depth") {
            depth_spread = match expect_str(v, &ap, "depth")? {
                "flat" => 0.4,
                "normal" => 1.1,
                "deep" => 2.0,
                other => {
                    return Err(invalid_choice(
                        &ap,
                        "depth",
                        other,
                        &["flat", "normal", "deep"],
                    ))
                }
            };
        }
    }

    Ok(GlassNode {
        id,
        form,
        size,
        absorb,
        tint_name,
        dispersion,
        coating,
        count,
        spread,
        depth_spread,
        palette,
    })
}

fn parse_toy_node(
    id: String,
    so: &Map<String, Value>,
    no: &Map<String, Value>,
    shape_path: &str,
    node_path: &str,
) -> Result<ToyNode, DocumentError> {
    check_unknown(so, shape_path, &["type", "kind", "petals", "size", "smile"])?;
    let kind_s = match so.get("kind") {
        Some(v) => expect_str(v, shape_path, "kind")?,
        None => "flower",
    };
    let kind = ToyKind::parse(kind_s)
        .ok_or_else(|| invalid_choice(shape_path, "kind", kind_s, ToyKind::KNOWN))?;
    let petals = match so.get("petals") {
        Some(v) => parse_u32(v, shape_path, "petals")?.clamp(3, 24),
        None => match kind {
            ToyKind::Daisy => 12,
            _ => 5,
        },
    };
    let size = match so.get("size") {
        Some(v) => parse_f32(v, shape_path, "size")?.clamp(0.2, 2.2),
        None => 0.72,
    };
    let smile = match so.get("smile") {
        Some(v) => parse_bool(v, shape_path, "smile")?,
        None => false,
    };

    let mut finish = if matches!(kind, ToyKind::JellyDrop | ToyKind::JellyBlock) {
        ToyFinish::Jelly
    } else {
        ToyFinish::Gloss
    };
    let mut color = None;
    let mut color2 = None;
    let mut palette = palette_hex("candy").unwrap_or_default();
    let mut pattern = ToyPattern::Plain;

    if let Some(mv) = no.get("material") {
        let mp = format!("{node_path}.material");
        let mo = expect_object(mv, &mp)?;
        check_unknown(mo, &mp, &["preset", "color", "color2", "colors", "pattern"])?;
        if let Some(pv) = mo.get("preset") {
            let w = expect_str(pv, &mp, "preset")?;
            finish = ToyFinish::parse(w)
                .ok_or_else(|| invalid_choice(&mp, "preset", w, ToyFinish::KNOWN))?;
        }
        if let Some(v) = mo.get("color") {
            color = Some(parse_color_field(v, &mp, "color")?);
        }
        if let Some(v) = mo.get("color2") {
            color2 = Some(parse_color_field(v, &mp, "color2")?);
        }
        if let Some(cv) = mo.get("colors") {
            let cp = format!("{mp}.colors");
            let co = expect_object(cv, &cp)?;
            check_unknown(co, &cp, &["palette", "assign"])?;
            let pname = match co.get("palette") {
                Some(v) => expect_str(v, &cp, "palette")?,
                None => "candy",
            };
            palette = palette_hex(pname).ok_or_else(|| {
                invalid_choice(&cp, "palette", pname, &["candy", "pastel", "neon"])
            })?;
        }
        if let Some(pv) = mo.get("pattern") {
            let pp = format!("{mp}.pattern");
            let po = expect_object(pv, &pp)?;
            check_unknown(po, &pp, &["type", "color", "scale"])?;
            let ptype = match po.get("type") {
                Some(v) => expect_str(v, &pp, "type")?,
                None => "plain",
            };
            let pcol = match po.get("color") {
                Some(v) => parse_color_field(v, &pp, "color")?,
                None => 0xfff0da,
            };
            let pscale = match po.get("scale") {
                Some(v) => parse_f32(v, &pp, "scale")?.clamp(0.5, 16.0),
                None => 3.0,
            };
            pattern = match ptype {
                "plain" => ToyPattern::Plain,
                "stripes" => ToyPattern::Stripes {
                    color: pcol,
                    scale: pscale,
                },
                "dots" => ToyPattern::Dots {
                    color: pcol,
                    scale: pscale,
                },
                "swirl" => ToyPattern::Swirl {
                    color: pcol,
                    scale: pscale,
                },
                "segments" => ToyPattern::Segments {
                    color: pcol,
                    scale: pscale,
                },
                other => {
                    return Err(invalid_choice(
                        &pp,
                        "type",
                        other,
                        &["plain", "stripes", "dots", "swirl", "segments"],
                    ))
                }
            };
        }
    }

    let mut count = 1usize;
    let mut spread = 1.0f32;
    let mut loose = 0usize;
    if let Some(av) = no.get("arrange") {
        let ap = format!("{node_path}.arrange");
        let ao = expect_object(av, &ap)?;
        check_unknown(ao, &ap, &["type", "count", "spread", "loose"])?;
        let atype = match ao.get("type") {
            Some(v) => expect_str(v, &ap, "type")?,
            None => "bouquet",
        };
        if !matches!(atype, "bouquet" | "center" | "float") {
            return Err(invalid_choice(
                &ap,
                "type",
                atype,
                &["bouquet", "center", "float"],
            ));
        }
        if let Some(v) = ao.get("count") {
            count = parse_usize(v, &ap, "count")?.clamp(1, 80);
        }
        if let Some(v) = ao.get("spread") {
            spread = match expect_str(v, &ap, "spread")? {
                "tight" => 0.75,
                "normal" => 1.0,
                "wide" => 1.25,
                other => {
                    return Err(invalid_choice(
                        &ap,
                        "spread",
                        other,
                        &["tight", "normal", "wide"],
                    ))
                }
            };
        }
        if let Some(v) = ao.get("loose") {
            loose = parse_usize(v, &ap, "loose")?.min(16);
        }
    }

    Ok(ToyNode {
        id,
        kind,
        petals,
        size,
        smile,
        finish,
        color,
        color2,
        palette,
        pattern,
        count,
        spread,
        loose,
    })
}

fn parse_creature_node(
    id: String,
    so: &Map<String, Value>,
    no: &Map<String, Value>,
    shape_path: &str,
    node_path: &str,
) -> Result<CreatureNode, DocumentError> {
    check_unknown(
        so,
        shape_path,
        &["type", "species", "prop", "heart_badge", "bokeh"],
    )?;
    let mut node = CreatureNode {
        id,
        ..CreatureNode::default()
    };
    if let Some(v) = so.get("species") {
        let s = expect_str(v, shape_path, "species")?;
        if s != "pim" {
            return Err(invalid_choice(shape_path, "species", s, &["pim"]));
        }
    }
    if let Some(v) = so.get("prop") {
        let p = expect_str(v, shape_path, "prop")?;
        node.prop_lollipop = match p {
            "lollipop" => true,
            "none" => false,
            other => {
                return Err(invalid_choice(
                    shape_path,
                    "prop",
                    other,
                    &["lollipop", "none"],
                ))
            }
        };
    }
    if let Some(v) = so.get("heart_badge") {
        node.heart_badge = parse_bool(v, shape_path, "heart_badge")?;
    }
    if let Some(v) = so.get("bokeh") {
        node.bokeh_count = parse_usize(v, shape_path, "bokeh")?.min(64);
    }
    if let Some(mv) = no.get("material") {
        let mp = format!("{node_path}.material");
        let mo = expect_object(mv, &mp)?;
        check_unknown(
            mo,
            &mp,
            &[
                "preset",
                "color",
                "skin",
                "skin_deep",
                "belly",
                "blush",
                "ear",
                "bead",
                "lollipop_color",
                "lollipop_color2",
                "badge_color",
            ],
        )?;
        if let Some(v) = mo.get("color").or_else(|| mo.get("skin")) {
            node.skin = parse_color_field(v, &mp, "skin")?;
        }
        if let Some(v) = mo.get("skin_deep") {
            node.skin_deep = parse_color_field(v, &mp, "skin_deep")?;
        }
        if let Some(v) = mo.get("belly") {
            node.belly = parse_color_field(v, &mp, "belly")?;
        }
        if let Some(v) = mo.get("blush") {
            node.blush = parse_color_field(v, &mp, "blush")?;
        }
        if let Some(v) = mo.get("ear") {
            node.ear = parse_color_field(v, &mp, "ear")?;
        }
        if let Some(v) = mo.get("bead") {
            node.bead = parse_color_field(v, &mp, "bead")?;
        }
        if let Some(v) = mo.get("lollipop_color") {
            node.lollipop_a = parse_color_field(v, &mp, "lollipop_color")?;
        }
        if let Some(v) = mo.get("lollipop_color2") {
            node.lollipop_b = parse_color_field(v, &mp, "lollipop_color2")?;
        }
        if let Some(v) = mo.get("badge_color") {
            node.badge_color = parse_color_field(v, &mp, "badge_color")?;
        }
    }
    if let Some(av) = no.get("arrange") {
        let ap = format!("{node_path}.arrange");
        let ao = expect_object(av, &ap)?;
        check_unknown(ao, &ap, &["type"])?;
        if let Some(tv) = ao.get("type") {
            let w = expect_str(tv, &ap, "type")?;
            if w != "center" {
                return Err(invalid_choice(&ap, "type", w, &["center"]));
            }
        }
    }
    Ok(node)
}
