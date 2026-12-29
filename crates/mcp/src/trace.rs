//! Path tracing the session's 3D scene: a picture for the agent to look at, or a PNG or an MP4
//! turntable in the media root.

use crate::session::McpSession;
use rust_motion_rasterizer::render::{HwAccel, NativeMp4Writer};
use rust_motion_rasterizer::security::MediaRootError;
use rust_motion_raytrace::scene_document::{artwork, from_timeline_camera, to_timeline_camera};
use rust_motion_raytrace::{
    compile_timeline_frame, develop, render, Artwork, CameraMotion, CameraMove, Settings, Shot,
    Timeline,
};
use std::io::{Cursor, Write as _};
use std::path::{Path, PathBuf};

/// Samples per pixel when the call does not say.
pub const DEFAULT_SPP: u32 = 64;
const MAX_SPP: u32 = 4096;
/// Bounces of light.
const DEPTH: u32 = 6;
/// Longest side of an exported picture when the call does not say.
pub const DEFAULT_EXPORT_SIDE: u32 = 1280;
const MAX_SECONDS: f64 = 60.0;
const MAX_VIDEO_FPS: f64 = 60.0;
const MAX_FRAMES: u32 = 1800;
/// H.264 quality of an exported video.
const CRF: u32 = 18;

/// Where the path tracer runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    #[default]
    Cpu,
    GpuBvh,
    MetalRt,
}

impl Backend {
    /// The backend an argument names.
    ///
    /// # Errors
    ///
    /// The name is not a backend.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "cpu" => Ok(Self::Cpu),
            "gpu-bvh" => Ok(Self::GpuBvh),
            "metal-rt" => Ok(Self::MetalRt),
            other => Err(format!(
                "invalid 'backend': '{other}' is not cpu, gpu-bvh or metal-rt"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::GpuBvh => "gpu-bvh",
            Self::MetalRt => "metal-rt",
        }
    }
}

/// A backend that is ready to render, kept for every frame of a video.
enum Tracer {
    Cpu,
    #[cfg(feature = "gpu")]
    GpuBvh(Box<rust_motion_raytrace::gpu::GpuBvhSession>),
    #[cfg(all(target_os = "macos", feature = "metal"))]
    MetalRt(Box<rust_motion_raytrace::gpu::MetalRtSession>),
}

impl Tracer {
    fn new(backend: Backend) -> Result<Self, String> {
        match backend {
            Backend::Cpu => Ok(Self::Cpu),
            #[cfg(feature = "gpu")]
            Backend::GpuBvh => {
                use rust_motion_raytrace::gpu::{AccelBackend, GpuBvhSession};
                GpuBvhSession::new(AccelBackend::GpuBvh)
                    .map(|session| Self::GpuBvh(Box::new(session)))
                    .map_err(|error| format!("[gpu] {error}"))
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Backend::MetalRt => rust_motion_raytrace::gpu::MetalRtSession::new()
                .map(|session| Self::MetalRt(Box::new(session)))
                .map_err(|error| format!("[gpu] {error}")),
            #[cfg(not(feature = "gpu"))]
            Backend::GpuBvh => Err("invalid 'backend': gpu-bvh needs a server built with \
                 --features gpu"
                .to_string()),
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            Backend::MetalRt => Err(
                "invalid 'backend': metal-rt needs macOS and a server built \
                 with --features metal"
                    .to_string(),
            ),
        }
    }

    /// The developed 8-bit RGB picture.
    fn render(&mut self, art: &Artwork, settings: &Settings) -> Result<Vec<u8>, String> {
        match self {
            Self::Cpu => {
                let (linear, _) = render(&art.scene, &art.camera, settings);
                Ok(develop(
                    &linear,
                    settings.width,
                    settings.height,
                    &art.grade,
                ))
            }
            #[cfg(feature = "gpu")]
            Self::GpuBvh(session) => session
                .try_render_scene(&art.scene, &art.camera, settings, &art.grade, false)
                .map(|picture| picture.rgb)
                .map_err(|error| format!("[gpu] {error}")),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::MetalRt(session) => session
                .try_render_scene_cached(&art.scene, &art.camera, settings, &art.grade, false)
                .map(|picture| picture.rgb)
                .map_err(|error| format!("[gpu] {error}")),
        }
    }
}

/// A path-traced picture.
#[derive(Debug, Clone)]
pub struct Traced {
    pub width: u32,
    pub height: u32,
    pub png: Vec<u8>,
}

/// How to write a file.
#[derive(Debug, Clone, Copy)]
pub struct ExportOptions {
    pub backend: Backend,
    pub spp: u32,
    pub max_side: u32,
    /// Length of a video in seconds.
    pub duration: f64,
    pub fps: f64,
    /// How far the camera circles the scene over a video, in degrees.
    pub orbit_deg: f32,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            backend: Backend::default(),
            spp: DEFAULT_SPP,
            max_side: DEFAULT_EXPORT_SIDE,
            duration: 4.0,
            fps: 30.0,
            orbit_deg: 360.0,
        }
    }
}

/// A file that was written.
#[derive(Debug, Clone)]
pub struct Exported {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Frames of a video; 1 for a picture.
    pub frames: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Png,
    Mp4,
}

fn settings(art: &Artwork, spp: u32, max_side: u32, even: bool) -> Result<Settings, String> {
    if !(1..=MAX_SPP).contains(&spp) {
        return Err(format!(
            "invalid 'spp': {spp} is not between 1 and {MAX_SPP}"
        ));
    }
    if !(64..=4096).contains(&max_side) {
        return Err(format!(
            "invalid 'max_side': {max_side} is not between 64 and 4096"
        ));
    }
    let longer = art.width.max(art.height);
    let scale = (f64::from(max_side) / longer as f64).min(1.0);
    let side = |pixels: usize| {
        let pixels = ((pixels as f64 * scale).round() as usize).max(1);
        if even {
            (pixels & !1).max(2)
        } else {
            pixels
        }
    };
    Ok(Settings {
        width: side(art.width),
        height: side(art.height),
        spp,
        noise: 0.0,
        depth: DEPTH,
        seed: art.seed,
        multi_ggx: false,
        shadow_terminator: 0.0,
    })
}

fn png(rgb: Vec<u8>, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let picture = image::RgbImage::from_raw(width, height, rgb)
        .ok_or("the picture has the wrong size for its pixels")?;
    let mut bytes = Cursor::new(Vec::new());
    picture
        .write_to(&mut bytes, image::ImageFormat::Png)
        .map_err(|error| format!("cannot encode the PNG: {error}"))?;
    Ok(bytes.into_inner())
}

impl McpSession {
    fn path_artwork(&self) -> Result<Artwork, String> {
        let state = self
            .scene3d
            .as_ref()
            .ok_or("no scene: call scene3d_create first")?;
        artwork(&state.resolved).map_err(|error| format!("[unsupported] {error}"))
    }

    /// Path traces the current scene, its longer side at most `max_side` pixels.
    ///
    /// # Errors
    ///
    /// There is no scene, it cannot be path traced, or the backend cannot render it.
    pub fn scene3d_trace(
        &self,
        backend: Backend,
        spp: u32,
        max_side: u32,
    ) -> Result<Traced, String> {
        let art = self.path_artwork()?;
        let settings = settings(&art, spp, max_side, false)?;
        let rgb = Tracer::new(backend)?.render(&art, &settings)?;
        let (width, height) = (settings.width as u32, settings.height as u32);
        Ok(Traced {
            width,
            height,
            png: png(rgb, width, height)?,
        })
    }

    /// Where `output_path` is to be written: a new `.png` or `.mp4` file in an existing folder
    /// of the media root.
    fn new_output(&self, output_path: &str) -> Result<(PathBuf, Kind), String> {
        let refuse = |why: String| format!("invalid 'output_path': {why}");
        let root = self
            .media_root
            .as_ref()
            .ok_or_else(|| refuse("no media root is available".to_string()))?;
        let path = Path::new(output_path.trim());
        let name = path
            .file_name()
            .ok_or_else(|| refuse("it names no file".to_string()))?;
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let kind = match extension.as_str() {
            "png" => Kind::Png,
            "mp4" => Kind::Mp4,
            _ => return Err(refuse("it must end in .png or .mp4".to_string())),
        };
        let parent = path
            .parent()
            .and_then(Path::to_str)
            .filter(|parent| !parent.is_empty())
            .unwrap_or(".");
        let folder = root.resolve(parent).map_err(|error| match error {
            MediaRootError::Outside => refuse("the folder is outside the media root".to_string()),
            MediaRootError::Io(error) => refuse(format!("cannot open its folder: {error}")),
        })?;
        let target = folder.join(name);
        if target.symlink_metadata().is_ok() {
            return Err(refuse(format!(
                "'{output_path}' exists, and nothing is overwritten"
            )));
        }
        Ok((target, kind))
    }

    /// Path traces the current scene into a new file of the media root: a PNG, or an MP4 in
    /// which the camera circles the scene.
    ///
    /// # Errors
    ///
    /// As [`McpSession::scene3d_trace`], or the path is not a new `.png` or `.mp4` file in the
    /// media root, or the file cannot be written.
    pub fn scene3d_export(
        &self,
        output_path: &str,
        options: ExportOptions,
    ) -> Result<Exported, String> {
        let (target, kind) = self.new_output(output_path)?;
        let mut art = self.path_artwork()?;
        let settings = settings(&art, options.spp, options.max_side, kind == Kind::Mp4)?;
        let (width, height) = (settings.width as u32, settings.height as u32);
        let frames = match kind {
            Kind::Png => {
                let rgb = Tracer::new(options.backend)?.render(&art, &settings)?;
                let bytes = png(rgb, width, height)?;
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&target)
                    .and_then(|mut file| file.write_all(&bytes))
                    .map_err(|error| format!("cannot write 'output_path': {error}"))?;
                1
            }
            Kind::Mp4 => write_turntable(&mut art, &settings, &target, options)?,
        };
        Ok(Exported {
            path: target,
            width,
            height,
            frames,
        })
    }
}

/// Renders the camera circling the scene and encodes it. Returns the number of frames.
fn write_turntable(
    art: &mut Artwork,
    settings: &Settings,
    target: &Path,
    options: ExportOptions,
) -> Result<u32, String> {
    let ExportOptions {
        backend,
        duration,
        fps,
        orbit_deg,
        ..
    } = options;
    if !(duration > 0.0 && duration <= MAX_SECONDS) {
        return Err(format!(
            "invalid 'duration': {duration} is not in (0, {MAX_SECONDS}] seconds"
        ));
    }
    if !(1.0..=MAX_VIDEO_FPS).contains(&fps) {
        return Err(format!(
            "invalid 'fps': {fps} is not between 1 and {MAX_VIDEO_FPS}"
        ));
    }
    if !orbit_deg.is_finite() {
        return Err("invalid 'orbit_deg': it must be a finite number".to_string());
    }
    let timeline = Timeline {
        duration,
        fps,
        loop_seamless: true,
        shots: vec![Shot {
            from: 0.0,
            to: duration,
            camera: Some(CameraMotion {
                kind: CameraMove::Orbit,
                amount: orbit_deg,
            }),
            actions: Vec::new(),
        }],
    };
    let frames = timeline.frame_count();
    if frames > MAX_FRAMES {
        return Err(format!(
            "invalid 'duration': {frames} frames are more than {MAX_FRAMES}"
        ));
    }
    let failed = |error: &dyn std::fmt::Display| format!("cannot write 'output_path': {error}");
    let mut tracer = Tracer::new(backend)?;
    let start = to_timeline_camera(art.camera);
    let hw_accel = if cfg!(target_os = "macos") {
        HwAccel::VideoToolbox
    } else {
        HwAccel::Disabled
    };
    let mut writer = NativeMp4Writer::new(
        target,
        settings.width as u32,
        settings.height as u32,
        fps,
        CRF,
        "fast",
        hw_accel,
    )
    .map_err(|error| failed(&error))?;
    for frame in 0..frames {
        let evaluated =
            compile_timeline_frame(&timeline, frame, start, &[]).map_err(|error| failed(&error))?;
        art.camera = from_timeline_camera(evaluated.camera.into());
        let rgb = tracer.render(art, settings)?;
        writer
            .write_rgb_frame(frame, &rgb)
            .map_err(|error| failed(&error))?;
    }
    // The file may have appeared while the frames were rendered.
    if target.symlink_metadata().is_ok() {
        return Err("invalid 'output_path': the file appeared while rendering".to_string());
    }
    writer.finish().map_err(|error| failed(&error))?;
    Ok(frames)
}
