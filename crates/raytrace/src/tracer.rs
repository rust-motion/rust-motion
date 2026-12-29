//! A path tracer chosen at run time, for hosts that let their user pick where to render.

use crate::render::render_sums;
use crate::{develop, render, Artwork, Film, Settings};

const CPU_HAS_NO_FILTER: &str = "invalid 'denoise': it needs the gpu-bvh or metal-rt backend";

/// Where a picture is path traced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TraceBackend {
    /// The CPU reference path tracer.
    #[default]
    Cpu,
    /// The wgpu compute path tracer (`gpu` feature).
    GpuBvh,
    /// Apple ray-tracing hardware (`metal-rt` feature, macOS).
    MetalRt,
}

impl TraceBackend {
    /// The backend that `name` spells: `cpu`, `gpu-bvh` or `metal-rt`.
    ///
    /// # Errors
    ///
    /// The name is none of these.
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

    /// The name [`TraceBackend::parse`] reads.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::GpuBvh => "gpu-bvh",
            Self::MetalRt => "metal-rt",
        }
    }
}

/// A backend that is ready to render. Keep it to render several pictures: a GPU backend builds
/// its pipelines once.
pub struct Tracer {
    inner: Inner,
}

enum Inner {
    Cpu,
    #[cfg(feature = "gpu")]
    GpuBvh(Box<crate::gpu::GpuBvhSession>),
    #[cfg(all(target_os = "macos", feature = "metal-rt"))]
    MetalRt(Box<crate::gpu::MetalRtSession>),
}

impl Tracer {
    /// Starts `backend`.
    ///
    /// # Errors
    ///
    /// This build does not have the backend, or the machine cannot start it.
    pub fn new(backend: TraceBackend) -> Result<Self, String> {
        let inner = match backend {
            TraceBackend::Cpu => Inner::Cpu,
            #[cfg(feature = "gpu")]
            TraceBackend::GpuBvh => {
                use crate::gpu::{AccelBackend, GpuBvhSession};
                let session = GpuBvhSession::new(AccelBackend::GpuBvh)
                    .map_err(|error| format!("[gpu] {error}"))?;
                Inner::GpuBvh(Box::new(session))
            }
            #[cfg(not(feature = "gpu"))]
            TraceBackend::GpuBvh => {
                return Err("invalid 'backend': gpu-bvh needs a build with the gpu feature".into())
            }
            #[cfg(all(target_os = "macos", feature = "metal-rt"))]
            TraceBackend::MetalRt => {
                let session =
                    crate::gpu::MetalRtSession::new().map_err(|error| format!("[gpu] {error}"))?;
                Inner::MetalRt(Box::new(session))
            }
            #[cfg(not(all(target_os = "macos", feature = "metal-rt")))]
            TraceBackend::MetalRt => {
                return Err(
                    "invalid 'backend': metal-rt needs macOS and a build with the metal feature"
                        .into(),
                )
            }
        };
        Ok(Self { inner })
    }

    /// The fastest backend that starts: `metal-rt`, then `gpu-bvh`, then the CPU.
    #[must_use]
    pub fn best() -> Self {
        [TraceBackend::MetalRt, TraceBackend::GpuBvh]
            .into_iter()
            .find_map(|backend| Self::new(backend).ok())
            .unwrap_or(Self { inner: Inner::Cpu })
    }

    /// The backend this tracer renders with.
    #[must_use]
    pub fn backend(&self) -> TraceBackend {
        match self.inner {
            Inner::Cpu => TraceBackend::Cpu,
            #[cfg(feature = "gpu")]
            Inner::GpuBvh(_) => TraceBackend::GpuBvh,
            #[cfg(all(target_os = "macos", feature = "metal-rt"))]
            Inner::MetalRt(_) => TraceBackend::MetalRt,
        }
    }

    /// Path traces `art` into a [`Film`] that is not yet developed, so that several traces add
    /// up to one picture. `denoise` keeps what [`Film::develop`] needs to remove noise.
    ///
    /// # Errors
    ///
    /// As [`Tracer::render`].
    pub fn trace(
        &mut self,
        art: &Artwork,
        settings: &Settings,
        denoise: bool,
    ) -> Result<Film, String> {
        match &mut self.inner {
            Inner::Cpu if denoise => Err(CPU_HAS_NO_FILTER.to_string()),
            Inner::Cpu => {
                let color = render_sums(&art.scene, &art.camera, settings)
                    .into_iter()
                    .map(|(sum, used)| [sum.x, sum.y, sum.z, used as f32])
                    .collect();
                Ok(Film::new(settings.width, settings.height, color, None))
            }
            #[cfg(feature = "gpu")]
            Inner::GpuBvh(session) => session
                .try_trace_scene(&art.scene, &art.camera, settings, denoise)
                .map_err(|error| format!("[gpu] {error}")),
            #[cfg(all(target_os = "macos", feature = "metal-rt"))]
            Inner::MetalRt(session) => session
                .try_trace_cached(&art.scene, &art.camera, settings, denoise)
                .map_err(|error| format!("[gpu] {error}")),
        }
    }

    /// Path traces `art` and develops it: row-major RGB8 of `settings.width` by
    /// `settings.height`. `denoise` removes noise from a GPU picture with its edge-avoiding
    /// filter.
    ///
    /// # Errors
    ///
    /// A GPU backend cannot render the scene, or `denoise` is asked of the CPU, which has no
    /// filter.
    pub fn render(
        &mut self,
        art: &Artwork,
        settings: &Settings,
        denoise: bool,
    ) -> Result<Vec<u8>, String> {
        match &mut self.inner {
            Inner::Cpu if denoise => Err(CPU_HAS_NO_FILTER.to_string()),
            Inner::Cpu => {
                let (linear, _) = render(&art.scene, &art.camera, settings);
                Ok(develop(
                    &linear,
                    settings.width,
                    settings.height,
                    &art.grade,
                ))
            }
            #[cfg(feature = "gpu")]
            Inner::GpuBvh(session) => session
                .try_render_scene(&art.scene, &art.camera, settings, &art.grade, denoise)
                .map(|picture| picture.rgb)
                .map_err(|error| format!("[gpu] {error}")),
            #[cfg(all(target_os = "macos", feature = "metal-rt"))]
            Inner::MetalRt(session) => session
                .try_render_scene_cached(&art.scene, &art.camera, settings, &art.grade, denoise)
                .map(|picture| picture.rgb)
                .map_err(|error| format!("[gpu] {error}")),
        }
    }
}
