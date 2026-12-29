//! The path-traced view of a scene studio. One thread does the rendering, so that a GPU backend
//! builds its pipelines once and requests do not compete for the machine.

use crate::scene_document::path_scene;
use rust_motion_raytrace::{Artwork, Settings, TraceBackend, Tracer};
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use tokio::sync::{oneshot, watch};

/// The longest side of the path-traced picture.
const MAX_SIDE: usize = 1280;
/// Samples per pixel when the request does not say: fewer on the CPU, which is slow.
const CPU_SPP: u32 = 16;
const GPU_SPP: u32 = 64;
/// Bounces of light.
const DEPTH: u32 = 6;

/// A picture to draw: the scene of one revision of the view.
pub(super) struct Wanted {
    pub(super) text: Arc<str>,
    pub(super) revision: u64,
    /// `None` takes the fastest backend that starts.
    pub(super) backend: Option<TraceBackend>,
    pub(super) spp: Option<u32>,
}

/// A path-traced picture.
pub(super) struct PathPicture {
    pub(super) png: Vec<u8>,
    pub(super) backend: TraceBackend,
}

/// Why there is no picture.
#[derive(Debug)]
pub(super) enum Failure {
    /// The scene cannot be path traced, or the backend cannot render it.
    Refused(String),
    /// The file changed before the picture was started: ask for the new one.
    Superseded,
    /// The rendering thread is gone.
    Stopped,
}

type Reply = oneshot::Sender<Result<Arc<PathPicture>, Failure>>;

/// Asks the rendering thread for pictures. The thread ends when the last clone is dropped.
#[derive(Clone)]
pub(super) struct PathView {
    queue: mpsc::Sender<(Wanted, Reply)>,
}

impl PathView {
    /// Render scenes of `folder`. `latest` gives the revision the studio shows now.
    pub(super) fn start<T>(folder: PathBuf, latest: watch::Receiver<T>) -> Self
    where
        T: Revisioned + Send + Sync + 'static,
    {
        let (queue, wanted) = mpsc::channel::<(Wanted, Reply)>();
        // A thread of its own: GPU handles stay on the thread that made them.
        std::thread::spawn(move || {
            let mut worker = Worker::new(folder);
            while let Ok((wanted, reply)) = wanted.recv() {
                // Nobody waits for the picture any more.
                if reply.is_closed() {
                    continue;
                }
                let outcome = if latest.borrow().revision() > wanted.revision {
                    Err(Failure::Superseded)
                } else {
                    worker.picture(&wanted)
                };
                let _ = reply.send(outcome);
            }
        });
        Self { queue }
    }

    pub(super) async fn render(&self, wanted: Wanted) -> Result<Arc<PathPicture>, Failure> {
        let (reply, picture) = oneshot::channel();
        self.queue
            .send((wanted, reply))
            .map_err(|_| Failure::Stopped)?;
        picture.await.map_err(|_| Failure::Stopped)?
    }
}

/// A view that counts its changes.
pub(super) trait Revisioned {
    fn revision(&self) -> u64;
}

type Key = (u64, Option<TraceBackend>, Option<u32>);

struct Worker {
    folder: PathBuf,
    /// The tracers that have been asked for, by the request's backend.
    tracers: Vec<(Option<TraceBackend>, Tracer)>,
    /// The last picture, so that a reloaded page does not render it again.
    last: Option<(Key, Arc<PathPicture>)>,
}

impl Worker {
    fn new(folder: PathBuf) -> Self {
        Self {
            folder,
            tracers: Vec::new(),
            last: None,
        }
    }

    fn picture(&mut self, wanted: &Wanted) -> Result<Arc<PathPicture>, Failure> {
        let key = (wanted.revision, wanted.backend, wanted.spp);
        if let Some((drawn, picture)) = &self.last {
            if *drawn == key {
                return Ok(picture.clone());
            }
        }
        // A bug in the renderer must not end the view.
        let picture = catch_unwind(AssertUnwindSafe(|| self.draw(wanted)))
            .unwrap_or_else(|_| Err("the path tracer failed while drawing this scene".to_string()))
            .map_err(Failure::Refused)?;
        let picture = Arc::new(picture);
        self.last = Some((key, picture.clone()));
        Ok(picture)
    }

    fn draw(&mut self, wanted: &Wanted) -> Result<PathPicture, String> {
        let art = path_scene(&wanted.text, &self.folder)
            .map_err(|failure| failure.message)?
            .artwork;
        let index = match self
            .tracers
            .iter()
            .position(|(asked, _)| *asked == wanted.backend)
        {
            Some(index) => index,
            None => {
                let tracer = match wanted.backend {
                    Some(backend) => Tracer::new(backend)?,
                    None => Tracer::best(),
                };
                self.tracers.push((wanted.backend, tracer));
                self.tracers.len() - 1
            }
        };
        let tracer = &mut self.tracers[index].1;
        let backend = tracer.backend();
        let spp = wanted.spp.unwrap_or(match backend {
            TraceBackend::Cpu => CPU_SPP,
            TraceBackend::GpuBvh | TraceBackend::MetalRt => GPU_SPP,
        });
        let settings = settings(&art, spp);
        // A view is for looking at: filter the noise wherever there is a filter.
        let rgb = tracer.render(&art, &settings, backend != TraceBackend::Cpu)?;
        Ok(PathPicture {
            png: png(rgb, &settings)?,
            backend,
        })
    }
}

fn settings(art: &Artwork, spp: u32) -> Settings {
    let scale = (MAX_SIDE as f64 / art.width.max(art.height) as f64).min(1.0);
    let side = |pixels: usize| ((pixels as f64 * scale).round() as usize).max(1);
    Settings {
        width: side(art.width),
        height: side(art.height),
        spp,
        noise: 0.0,
        depth: DEPTH,
        seed: art.seed,
        multi_ggx: false,
        shadow_terminator: 0.0,
        caustics: false,
    }
}

fn png(rgb: Vec<u8>, settings: &Settings) -> Result<Vec<u8>, String> {
    let picture = image::RgbImage::from_raw(settings.width as u32, settings.height as u32, rgb)
        .ok_or("the picture has the wrong size for its pixels")?;
    let mut bytes = Cursor::new(Vec::new());
    picture
        .write_to(&mut bytes, image::ImageFormat::Png)
        .map_err(|error| format!("cannot encode the PNG: {error}"))?;
    Ok(bytes.into_inner())
}
