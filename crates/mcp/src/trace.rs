//! Path tracing the session's 3D scene: a picture for the agent to look at, or a PNG or an MP4
//! turntable in the media root.

use crate::session::McpSession;
use rust_motion_rasterizer::render::{HwAccel, NativeMp4Writer};
use rust_motion_rasterizer::security::MediaRootError;
use rust_motion_raytrace::scene_document::{artwork, from_timeline_camera, to_timeline_camera};
use rust_motion_raytrace::{
    compile_timeline_frame, Artwork, CameraMotion, CameraMove, Settings, Shot, Timeline, Tracer,
};
use std::io::{Cursor, Write as _};
use std::path::{Path, PathBuf};

/// Samples per pixel when the call does not say.
pub const DEFAULT_SPP: u32 = 64;
pub use rust_motion_raytrace::TraceBackend as Backend;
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

/// A path-traced picture.
#[derive(Debug, Clone)]
pub struct Traced {
    /// The backend that drew it.
    pub backend: Backend,
    pub width: u32,
    pub height: u32,
    pub png: Vec<u8>,
}

/// How to write a file.
#[derive(Debug, Clone, Copy)]
pub struct ExportOptions {
    /// `None` takes the fastest backend that starts.
    pub backend: Option<Backend>,
    pub spp: u32,
    pub max_side: u32,
    /// Length of a video in seconds.
    pub duration: f64,
    pub fps: f64,
    /// How far the camera circles the scene over a video, in degrees.
    pub orbit_deg: f32,
    /// Whether to filter the noise out; `None` filters on the GPU backends.
    pub denoise: Option<bool>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            backend: None,
            spp: DEFAULT_SPP,
            max_side: DEFAULT_EXPORT_SIDE,
            duration: 4.0,
            fps: 30.0,
            orbit_deg: 360.0,
            denoise: None,
        }
    }
}

/// A file that was written.
#[derive(Debug, Clone)]
pub struct Exported {
    /// The backend that drew it.
    pub backend: Backend,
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
        caustics: false,
    })
}

/// The backend that was asked for, or else the fastest that starts.
fn tracer(backend: Option<Backend>) -> Result<Tracer, String> {
    match backend {
        Some(backend) => Tracer::new(backend),
        None => Ok(Tracer::best()),
    }
}

/// Whether to denoise: as asked, or else wherever the backend has a filter.
fn denoise(asked: Option<bool>, backend: Backend) -> bool {
    asked.unwrap_or(backend != Backend::Cpu)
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
        backend: Option<Backend>,
        spp: u32,
        max_side: u32,
        asked: Option<bool>,
    ) -> Result<Traced, String> {
        let art = self.path_artwork()?;
        let settings = settings(&art, spp, max_side, false)?;
        let mut tracer = tracer(backend)?;
        let backend = tracer.backend();
        let rgb = tracer.render(&art, &settings, denoise(asked, backend))?;
        let (width, height) = (settings.width as u32, settings.height as u32);
        Ok(Traced {
            backend,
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
        let extension = Path::new(output_path.trim())
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let kind = match extension.as_str() {
            "png" => Kind::Png,
            "mp4" => Kind::Mp4,
            _ => return Err(refuse("it must end in .png or .mp4".to_string())),
        };
        let target = root
            .resolve_new(output_path.trim())
            .map_err(|error| match error {
                MediaRootError::Outside => refuse("it is outside the media root".to_string()),
                MediaRootError::Io(error) => refuse(format!("cannot open its folder: {error}")),
            })?;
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
        let mut tracer = tracer(options.backend)?;
        let backend = tracer.backend();
        let filter = denoise(options.denoise, backend);
        let frames = match kind {
            Kind::Png => {
                let rgb = tracer.render(&art, &settings, filter)?;
                let bytes = png(rgb, width, height)?;
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&target)
                    .and_then(|mut file| file.write_all(&bytes))
                    .map_err(|error| format!("cannot write 'output_path': {error}"))?;
                1
            }
            Kind::Mp4 => {
                write_turntable(&mut tracer, &mut art, &settings, &target, options, filter)?
            }
        };
        Ok(Exported {
            backend,
            path: target,
            width,
            height,
            frames,
        })
    }
}

/// Renders the camera circling the scene and encodes it. Returns the number of frames.
fn write_turntable(
    tracer: &mut Tracer,
    art: &mut Artwork,
    settings: &Settings,
    target: &Path,
    options: ExportOptions,
    filter: bool,
) -> Result<u32, String> {
    let ExportOptions {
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
    // Written in a folder of its own, so that the finished file can be put in place without
    // overwriting one that appeared meanwhile.
    let folder = target.parent().unwrap_or_else(|| Path::new("."));
    let partial = tempfile::Builder::new()
        .prefix(".scene3d-")
        .tempdir_in(folder)
        .map_err(|error| failed(&error))?;
    let video = partial.path().join("video.mp4");
    let start = to_timeline_camera(art.camera);
    let hw_accel = if cfg!(target_os = "macos") {
        HwAccel::VideoToolbox
    } else {
        HwAccel::Disabled
    };
    let mut writer = NativeMp4Writer::new(
        &video,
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
        let rgb = tracer.render(art, settings, filter)?;
        writer
            .write_rgb_frame(frame, &rgb)
            .map_err(|error| failed(&error))?;
    }
    writer.finish().map_err(|error| failed(&error))?;
    publish_new(&video, target).map_err(|error| failed(&error))?;
    Ok(frames)
}

/// Puts the finished file `from` at `to`, unless something is there.
fn publish_new(from: &Path, to: &Path) -> std::io::Result<()> {
    match std::fs::hard_link(from, to) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Err(error),
        // Some file systems have no hard links.
        Err(_) if to.symlink_metadata().is_err() => std::fs::rename(from, to),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::publish_new;

    #[test]
    fn publishing_a_finished_file_overwrites_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name);
        std::fs::write(path("finished"), "new").unwrap();
        std::fs::write(path("taken"), "old").unwrap();

        assert!(publish_new(&path("finished"), &path("taken")).is_err());
        publish_new(&path("finished"), &path("free")).unwrap();

        assert_eq!(std::fs::read_to_string(path("taken")).unwrap(), "old");
        assert_eq!(std::fs::read_to_string(path("free")).unwrap(), "new");
    }
}
