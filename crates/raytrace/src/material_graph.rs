//! UV/tangent texture sampling and typed Material Graph IR.
//!
//! Inspired by Blender Cycles' `intern/cycles/scene/shader_graph.h` and Google Filament's
//! `MaterialBuilder.cpp`. Provides a typed DAG that evaluates surface attributes (`base_color`,
//! `roughness`, `metallic`, `f0`, `sheen`, `sss`, `transmission`, `emission`, perturbed `normal`)
//! deterministically with `libm` only, and compiles down to [`Material`] for compatibility with
//! the CPU/GPU path tracers and [`crate::EvaluatedSceneIr`].

use crate::math::{v3, V3};
use crate::scene::Material;
use std::sync::Arc;
use thiserror::Error;

/// UV coordinate wrapping mode for texture sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WrapMode {
    #[default]
    Repeat,
    ClampToEdge,
    MirroredRepeat,
}

impl WrapMode {
    #[inline]
    fn wrap(self, t: f32) -> f32 {
        match self {
            WrapMode::Repeat => t - libm::floorf(t),
            WrapMode::ClampToEdge => t.clamp(0.0, 1.0),
            WrapMode::MirroredRepeat => {
                let p = t - 2.0 * libm::floorf(t * 0.5);
                if p > 1.0 {
                    2.0 - p
                } else {
                    p
                }
            }
        }
    }
}

/// Linear RGBA texture buffer supporting deterministic bilinear filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct TextureImage {
    pub width: usize,
    pub height: usize,
    /// Row-major linear `[r, g, b, a]` texels.
    pub data: Vec<[f32; 4]>,
    pub wrap_u: WrapMode,
    pub wrap_v: WrapMode,
}

impl TextureImage {
    /// Creates a linear RGBA texture from `data` (`width * height` texels).
    pub fn new(width: usize, height: usize, data: Vec<[f32; 4]>) -> Option<Self> {
        if width == 0 || height == 0 || data.len() != width * height {
            return None;
        }
        Some(Self {
            width,
            height,
            data,
            wrap_u: WrapMode::Repeat,
            wrap_v: WrapMode::Repeat,
        })
    }

    /// Creates a texture from row-major sRGB RGBA8 bytes, converting RGB to linear.
    pub fn from_srgb_rgba8(width: usize, height: usize, bytes: &[u8]) -> Option<Self> {
        if width == 0 || height == 0 || bytes.len() != width * height * 4 {
            return None;
        }
        let srgb_to_lin = |c: u8| {
            let s = f32::from(c) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                libm::powf((s + 0.055) / 1.055, 2.4)
            }
        };
        let data = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                [
                    srgb_to_lin(p[0]),
                    srgb_to_lin(p[1]),
                    srgb_to_lin(p[2]),
                    f32::from(p[3]) / 255.0,
                ]
            })
            .collect();
        Self::new(width, height, data)
    }

    /// Creates a texture from row-major linear RGBA8 bytes (e.g. normal or metallic-roughness maps).
    pub fn from_linear_rgba8(width: usize, height: usize, bytes: &[u8]) -> Option<Self> {
        if width == 0 || height == 0 || bytes.len() != width * height * 4 {
            return None;
        }
        let data = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                [
                    f32::from(p[0]) / 255.0,
                    f32::from(p[1]) / 255.0,
                    f32::from(p[2]) / 255.0,
                    f32::from(p[3]) / 255.0,
                ]
            })
            .collect();
        Self::new(width, height, data)
    }

    /// Bilinearly samples the texture at `(u, v)`.
    pub fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        let wu = self.wrap_u.wrap(u);
        let wv = self.wrap_v.wrap(v);
        let fx = wu * (self.width as f32 - 1.0);
        let fy = wv * (self.height as f32 - 1.0);
        let x0 = libm::floorf(fx) as usize;
        let y0 = libm::floorf(fy) as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let p00 = self.data[y0 * self.width + x0];
        let p10 = self.data[y0 * self.width + x1];
        let p01 = self.data[y1 * self.width + x0];
        let p11 = self.data[y1 * self.width + x1];
        let mut out = [0.0_f32; 4];
        for c in 0..4 {
            let a = p00[c] + (p10[c] - p00[c]) * tx;
            let b = p01[c] + (p11[c] - p01[c]) * tx;
            out[c] = a + (b - a) * ty;
        }
        out
    }

    /// Unpacks a tangent-space normal map texel into a unit world-space normal.
    pub fn sample_normal(
        &self,
        u: f32,
        v: f32,
        strength: f32,
        normal: V3,
        tangent: [f32; 4],
    ) -> V3 {
        self.sample_normal_turned([u, v], strength, [1.0, 0.0, 0.0, 1.0], normal, tangent)
    }

    /// [`TextureImage::sample_normal`], with the stored `x` and `y` turned by `turn`
    /// (`[m00, m01, m10, m11]`) first.
    fn sample_normal_turned(
        &self,
        [u, v]: [f32; 2],
        strength: f32,
        turn: [f32; 4],
        normal: V3,
        tangent: [f32; 4],
    ) -> V3 {
        let s = self.sample(u, v);
        let x = (s[0] * 2.0 - 1.0) * strength;
        let y = (s[1] * 2.0 - 1.0) * strength;
        let tx = turn[0] * x + turn[1] * y;
        let ty = turn[2] * x + turn[3] * y;
        let tz = (s[2] * 2.0 - 1.0).max(0.05);
        let n = normal.norm();
        let t = v3(tangent[0], tangent[1], tangent[2]);
        let t_ortho = (t - n * n.dot(t)).norm();
        let b = n.cross(t_ortho) * tangent[3];
        (t_ortho * tx + b * ty + n * tz).norm()
    }
}

/// Socket value type in a [`MaterialGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketType {
    Float,
    Color,
    Vec2,
    Vec3,
    Bsdf,
}

/// Typed value produced while evaluating a [`MaterialGraph`] node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SocketValue {
    Float(f32),
    Color(V3),
    Vec2([f32; 2]),
    Vec3(V3),
    Bsdf(SurfaceSample),
}

impl SocketValue {
    pub fn ty(&self) -> SocketType {
        match self {
            SocketValue::Float(_) => SocketType::Float,
            SocketValue::Color(_) => SocketType::Color,
            SocketValue::Vec2(_) => SocketType::Vec2,
            SocketValue::Vec3(_) => SocketType::Vec3,
            SocketValue::Bsdf(_) => SocketType::Bsdf,
        }
    }
}

/// Reference to an upstream node output in a [`MaterialGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeRef(pub usize);

/// Alpha transparency mode matching glTF 2.0 `alphaMode`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask {
        cutoff: f32,
    },
    Blend,
}

/// Color channel selector for packed PBR maps (e.g. glTF metallicRoughness: G=rough, B=metal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorChannel {
    R,
    G,
    B,
    A,
}

/// Backend-neutral flat PBR descriptor lowered from a compatible [`MaterialGraph`] for GPU
/// WGSL/MSL shaders (`gpu-bvh` and `metal-rt`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoweredMaterial {
    pub base_color: V3,
    pub roughness: f32,
    pub metallic: f32,
    /// Normal-incidence reflectance of the dielectric surface.
    pub f0: f32,
    pub transmission: f32,
    pub ior: f32,
    pub emission: V3,
    pub base_color_tex: Option<usize>,
    pub metallic_roughness_tex: Option<usize>,
    pub normal_tex: Option<usize>,
    pub normal_scale: f32,
    pub emissive_tex: Option<usize>,
    /// Where the base colour, metallic-roughness, normal and emissive textures lie.
    pub uv_transforms: [UvTransform; 4],
    /// The texture coordinate set, 0 or 1, that each of those textures is read on.
    pub uv_sets: [u32; 4],
    pub alpha_mode: AlphaMode,
    /// Constant alpha of an [`AlphaMode::Mask`] or [`AlphaMode::Blend`] surface, multiplied by
    /// the base colour texture's and the vertex colour's.
    pub alpha_factor: f32,
    pub sheen: f32,
    pub sss: f32,
    pub sss_radius: f32,
}

/// Where a texture lies on the UV coordinates, as glTF's `KHR_texture_transform` places it:
/// scaled, turned about the origin, then moved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvTransform {
    pub offset: [f32; 2],
    /// Radians, counter-clockwise on the image.
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl Default for UvTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl UvTransform {
    pub const IDENTITY: Self = Self {
        offset: [0.0, 0.0],
        rotation: 0.0,
        scale: [1.0, 1.0],
    };

    /// The linear part as `[m00, m01, m10, m11]`: `u' = m00 u + m01 v + offset[0]` and
    /// `v' = m10 u + m11 v + offset[1]`.
    pub fn matrix(&self) -> [f32; 4] {
        let (sin, cos) = (libm::sinf(self.rotation), libm::cosf(self.rotation));
        let [sx, sy] = self.scale;
        [cos * sx, sin * sy, -sin * sx, cos * sy]
    }

    /// The coordinates to sample for the surface coordinates `uv`.
    pub fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        let [a, b, c, d] = self.matrix();
        [
            a * uv[0] + b * uv[1] + self.offset[0],
            c * uv[0] + d * uv[1] + self.offset[1],
        ]
    }

    /// What turns the `x` and `y` of a normal map placed by this transform back into the
    /// surface's tangent frame: the rotation and the signs of the scale, as `[m00, m01, m10,
    /// m11]`.
    pub fn normal_turn(&self) -> [f32; 4] {
        let (sin, cos) = (libm::sinf(self.rotation), libm::cosf(self.rotation));
        let [sx, sy] = self.scale.map(|s| if s < 0.0 { -1.0 } else { 1.0 });
        [sx * cos, sx * sin, -sy * sin, sy * cos]
    }
}

/// Where a lowered texture is read: on which coordinate set, and how it lies on it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Placement {
    transform: UvTransform,
    set: u32,
}

/// Typed nodes supported by the Material Graph IR.
#[derive(Debug, Clone, PartialEq)]
pub enum MaterialNode {
    ConstantFloat(f32),
    ConstantColor(V3),
    /// The first set of texture coordinates (`TEXCOORD_0`).
    TexCoord,
    /// The second set of texture coordinates (`TEXCOORD_1`).
    TexCoord1,
    /// Texture coordinates moved, turned and scaled.
    TransformUv {
        uv: NodeRef,
        transform: UvTransform,
    },
    ImageTexture {
        texture: usize,
        uv: Option<NodeRef>,
    },
    ChannelSelect {
        texture: usize,
        channel: ColorChannel,
        uv: Option<NodeRef>,
    },
    NormalMap {
        texture: usize,
        strength: f32,
        uv: Option<NodeRef>,
    },
    MixColor {
        a: NodeRef,
        b: NodeRef,
        factor: NodeRef,
    },
    MultiplyColor {
        a: NodeRef,
        b: NodeRef,
    },
    /// The product of two scalar sockets, for a factor on a texture channel.
    MultiplyFloat {
        a: NodeRef,
        b: NodeRef,
    },
    Fresnel {
        ior: f32,
    },
    PrincipledBsdf {
        base_color: NodeRef,
        roughness: NodeRef,
        metallic: Option<NodeRef>,
        emission: Option<NodeRef>,
        normal: Option<NodeRef>,
        sheen: f32,
        sss: f32,
        sss_radius: f32,
        transmission: f32,
        ior: f32,
    },
}

/// Evaluated surface parameters emitted by a [`MaterialGraph`] at one shading point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSample {
    pub base_color: V3,
    pub roughness: f32,
    pub metallic: f32,
    /// Normal-incidence reflectance of the dielectric surface.
    pub f0: f32,
    pub emission: V3,
    pub normal: V3,
    pub sheen: f32,
    pub sss: f32,
    pub sss_radius: f32,
    pub transmission: f32,
    pub ior: f32,
}

/// Validation and evaluation errors returned by [`MaterialGraph`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MaterialError {
    #[error("material graph has no output node")]
    MissingOutput,
    #[error("material node {0} does not exist")]
    UnknownNode(usize),
    #[error("material texture slot {0} is missing")]
    MissingTexture(usize),
    #[error("material graph contains a cycle involving node {0}")]
    CycleDetected(usize),
    #[error("socket type mismatch on node {node}: expected {expected:?}, got {actual:?}")]
    TypeMismatch {
        node: usize,
        expected: SocketType,
        actual: SocketType,
    },
}

/// Internal zero-cost abstraction allowing [`MaterialGraph`] to sample either owned
/// `TextureImage` slices or `Arc<TextureImage>` slices without duplicating evaluator code.
trait AsTexture {
    fn as_texture(&self) -> &TextureImage;
}

impl AsTexture for TextureImage {
    fn as_texture(&self) -> &TextureImage {
        self
    }
}

impl AsTexture for Arc<TextureImage> {
    fn as_texture(&self) -> &TextureImage {
        self
    }
}

/// Where a surface is not all there: an alpha cutout, or a blended surface. The alpha is
/// `factor` times the texture's and the vertex colour's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlphaCutout {
    /// Surface points whose alpha is below this are not there. `None` blends instead: a share
    /// `alpha` of the rays meets the surface and the rest go through it.
    pub cutoff: Option<f32>,
    /// Constant alpha, multiplied by the texture's when there is one.
    pub factor: f32,
    /// Texture whose alpha channel is read.
    pub texture: Option<usize>,
    /// Where that texture lies on the coordinates.
    pub transform: UvTransform,
    /// The texture coordinate set, 0 or 1, that it is read on.
    pub uv_set: u32,
}

/// Typed DAG material graph inspired by Cycles' `ShaderGraph`.
#[derive(Debug, Clone, Default)]
pub struct MaterialGraph {
    pub name: String,
    pub nodes: Vec<MaterialNode>,
    pub output: Option<NodeRef>,
    pub cutout: Option<AlphaCutout>,
}

impl MaterialGraph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            output: None,
            cutout: None,
        }
    }

    /// Whether the output surface has a glass part.
    pub(crate) fn transmits(&self) -> bool {
        matches!(
            self.output.and_then(|o| self.nodes.get(o.0)),
            Some(MaterialNode::PrincipledBsdf { transmission, .. }) if *transmission > 0.0
        )
    }

    pub fn push(&mut self, node: MaterialNode) -> NodeRef {
        let id = self.nodes.len();
        self.nodes.push(node);
        NodeRef(id)
    }

    pub fn set_output(&mut self, node: NodeRef) {
        self.output = Some(node);
    }

    /// Validates that the output exists, references resolve, there are no cycles, texture
    /// slots are present in `texture_count`, and static socket types match.
    pub fn validate(&self, texture_count: usize) -> Result<(), MaterialError> {
        let out = self.output.ok_or(MaterialError::MissingOutput)?;
        if let Some(texture) = self.cutout.and_then(|c| c.texture) {
            if texture >= texture_count {
                return Err(MaterialError::MissingTexture(texture));
            }
        }
        let mut state = vec![0u8; self.nodes.len()]; // 0=unvisited, 1=visiting, 2=done
        let mut types = vec![None; self.nodes.len()];
        let out_ty = self.visit_check(out.0, texture_count, &mut state, &mut types)?;
        if out_ty != SocketType::Bsdf {
            return Err(MaterialError::TypeMismatch {
                node: out.0,
                expected: SocketType::Bsdf,
                actual: out_ty,
            });
        }
        Ok(())
    }

    fn expect_color_like(node: usize, actual: SocketType) -> Result<(), MaterialError> {
        match actual {
            SocketType::Color | SocketType::Vec3 | SocketType::Float => Ok(()),
            _ => Err(MaterialError::TypeMismatch {
                node,
                expected: SocketType::Color,
                actual,
            }),
        }
    }

    fn expect_float_like(node: usize, actual: SocketType) -> Result<(), MaterialError> {
        match actual {
            SocketType::Float | SocketType::Color => Ok(()),
            _ => Err(MaterialError::TypeMismatch {
                node,
                expected: SocketType::Float,
                actual,
            }),
        }
    }

    fn visit_check(
        &self,
        id: usize,
        texture_count: usize,
        state: &mut [u8],
        types: &mut [Option<SocketType>],
    ) -> Result<SocketType, MaterialError> {
        let node = self.nodes.get(id).ok_or(MaterialError::UnknownNode(id))?;
        match state[id] {
            1 => return Err(MaterialError::CycleDetected(id)),
            2 => {
                if let Some(ty) = types[id] {
                    return Ok(ty);
                }
            }
            _ => {}
        }
        state[id] = 1;
        let ty = match node {
            MaterialNode::ConstantFloat(_) | MaterialNode::Fresnel { .. } => SocketType::Float,
            MaterialNode::ConstantColor(_) => SocketType::Color,
            MaterialNode::TexCoord | MaterialNode::TexCoord1 => SocketType::Vec2,
            MaterialNode::TransformUv { uv, .. } => {
                let u_ty = self.visit_check(uv.0, texture_count, state, types)?;
                if u_ty != SocketType::Vec2 {
                    return Err(MaterialError::TypeMismatch {
                        node: uv.0,
                        expected: SocketType::Vec2,
                        actual: u_ty,
                    });
                }
                SocketType::Vec2
            }
            MaterialNode::ImageTexture { texture, uv } => {
                if *texture >= texture_count {
                    return Err(MaterialError::MissingTexture(*texture));
                }
                if let Some(u) = uv {
                    let u_ty = self.visit_check(u.0, texture_count, state, types)?;
                    if u_ty != SocketType::Vec2 {
                        return Err(MaterialError::TypeMismatch {
                            node: u.0,
                            expected: SocketType::Vec2,
                            actual: u_ty,
                        });
                    }
                }
                SocketType::Color
            }
            MaterialNode::NormalMap { texture, uv, .. } => {
                if *texture >= texture_count {
                    return Err(MaterialError::MissingTexture(*texture));
                }
                if let Some(u) = uv {
                    let u_ty = self.visit_check(u.0, texture_count, state, types)?;
                    if u_ty != SocketType::Vec2 {
                        return Err(MaterialError::TypeMismatch {
                            node: u.0,
                            expected: SocketType::Vec2,
                            actual: u_ty,
                        });
                    }
                }
                SocketType::Vec3
            }
            MaterialNode::ChannelSelect { texture, uv, .. } => {
                if *texture >= texture_count {
                    return Err(MaterialError::MissingTexture(*texture));
                }
                if let Some(u) = uv {
                    let u_ty = self.visit_check(u.0, texture_count, state, types)?;
                    if u_ty != SocketType::Vec2 {
                        return Err(MaterialError::TypeMismatch {
                            node: u.0,
                            expected: SocketType::Vec2,
                            actual: u_ty,
                        });
                    }
                }
                SocketType::Float
            }
            MaterialNode::MixColor { a, b, factor } => {
                let ta = self.visit_check(a.0, texture_count, state, types)?;
                Self::expect_color_like(a.0, ta)?;
                let tb = self.visit_check(b.0, texture_count, state, types)?;
                Self::expect_color_like(b.0, tb)?;
                let tf = self.visit_check(factor.0, texture_count, state, types)?;
                Self::expect_float_like(factor.0, tf)?;
                SocketType::Color
            }
            MaterialNode::MultiplyColor { a, b } => {
                let ta = self.visit_check(a.0, texture_count, state, types)?;
                Self::expect_color_like(a.0, ta)?;
                let tb = self.visit_check(b.0, texture_count, state, types)?;
                Self::expect_color_like(b.0, tb)?;
                SocketType::Color
            }
            MaterialNode::MultiplyFloat { a, b } => {
                let ta = self.visit_check(a.0, texture_count, state, types)?;
                Self::expect_float_like(a.0, ta)?;
                let tb = self.visit_check(b.0, texture_count, state, types)?;
                Self::expect_float_like(b.0, tb)?;
                SocketType::Float
            }
            MaterialNode::PrincipledBsdf {
                base_color,
                roughness,
                metallic,
                emission,
                normal,
                ..
            } => {
                let tb = self.visit_check(base_color.0, texture_count, state, types)?;
                Self::expect_color_like(base_color.0, tb)?;
                let tr = self.visit_check(roughness.0, texture_count, state, types)?;
                Self::expect_float_like(roughness.0, tr)?;
                if let Some(m) = metallic {
                    let tm = self.visit_check(m.0, texture_count, state, types)?;
                    Self::expect_float_like(m.0, tm)?;
                }
                if let Some(e) = emission {
                    let te = self.visit_check(e.0, texture_count, state, types)?;
                    Self::expect_color_like(e.0, te)?;
                }
                if let Some(n) = normal {
                    let tn = self.visit_check(n.0, texture_count, state, types)?;
                    if tn != SocketType::Vec3 {
                        return Err(MaterialError::TypeMismatch {
                            node: n.0,
                            expected: SocketType::Vec3,
                            actual: tn,
                        });
                    }
                }
                SocketType::Bsdf
            }
        };
        state[id] = 2;
        types[id] = Some(ty);
        Ok(ty)
    }

    /// Attempts to lower this graph to a GPU-compatible [`LoweredMaterial`] descriptor.
    /// Returns `None` for custom DAG topologies (e.g. `MixColor`/`Fresnel`) not yet lowered to
    /// WGSL/MSL so GPU backends fail explicitly instead of silently simplifying them.
    pub fn lower_principled(&self) -> Option<LoweredMaterial> {
        let out = self.output?;
        let MaterialNode::PrincipledBsdf {
            base_color,
            roughness,
            metallic,
            emission,
            normal,
            sheen,
            sss,
            sss_radius,
            transmission,
            ior,
        } = self.nodes.get(out.0)?
        else {
            return None;
        };
        let (base_col, base_color_tex, base_uv) = self.match_color_or_tex(*base_color)?;
        // GPU shaders read cutout alpha from the base colour texture, where it lies.
        let (alpha_mode, alpha_factor) = match self.cutout {
            None => (AlphaMode::Opaque, 1.0),
            Some(c)
                if c.texture == base_color_tex
                    && (c.texture.is_none()
                        || (c.transform == base_uv.transform && c.uv_set == base_uv.set)) =>
            {
                let mode = match c.cutoff {
                    Some(cutoff) => AlphaMode::Mask { cutoff },
                    None => AlphaMode::Blend,
                };
                (mode, c.factor)
            }
            Some(_) => return None,
        };
        let (rough_val, rough_mr_tex, rough_uv) =
            self.match_float_or_channel(*roughness, ColorChannel::G)?;
        let (metal_val, metal_mr_tex, metal_uv) = match metallic {
            Some(m) => self.match_float_or_channel(*m, ColorChannel::B)?,
            None => (0.0, None, Placement::default()),
        };
        let (metallic_roughness_tex, mr_uv) = match (rough_mr_tex, metal_mr_tex) {
            (Some(a), Some(b)) if a != b || rough_uv != metal_uv => return None,
            (Some(a), _) => (Some(a), rough_uv),
            (None, texture) => (texture, metal_uv),
        };
        let (emit_col, emissive_tex, emissive_uv) = match emission {
            Some(e) => self.match_color_or_tex(*e)?,
            None => (V3::ZERO, None, Placement::default()),
        };
        let (normal_tex, normal_scale, normal_uv) = match normal {
            Some(n) => match self.nodes.get(n.0)? {
                MaterialNode::NormalMap {
                    texture,
                    strength,
                    uv,
                } => (Some(*texture), *strength, self.placed_uv(uv)?),
                _ => return None,
            },
            None => (None, 1.0, Placement::default()),
        };
        let f0 = ((*ior - 1.0) / (*ior + 1.0)).powi(2).clamp(0.01, 0.25);
        Some(LoweredMaterial {
            base_color: base_col,
            roughness: rough_val.clamp(0.02, 1.0),
            metallic: metal_val.clamp(0.0, 1.0),
            f0,
            transmission: transmission.clamp(0.0, 1.0),
            ior: ior.max(1.0),
            emission: emit_col,
            base_color_tex,
            metallic_roughness_tex,
            normal_tex,
            normal_scale,
            emissive_tex,
            uv_transforms: [base_uv, mr_uv, normal_uv, emissive_uv].map(|p| p.transform),
            uv_sets: [base_uv, mr_uv, normal_uv, emissive_uv].map(|p| p.set),
            alpha_mode,
            alpha_factor,
            sheen: sheen.clamp(0.0, 1.0),
            sss: sss.clamp(0.0, 1.0),
            sss_radius: sss_radius.max(0.0),
        })
    }

    /// The placement of a texture that the GPU shaders can apply: a set of coordinates, or one
    /// transform of one.
    fn placed_uv(&self, uv: &Option<NodeRef>) -> Option<Placement> {
        let Some(r) = uv else {
            return Some(Placement::default());
        };
        let set = |node: &MaterialNode| match node {
            MaterialNode::TexCoord => Some(0),
            MaterialNode::TexCoord1 => Some(1),
            _ => None,
        };
        let node = self.nodes.get(r.0)?;
        let (transform, node) = match node {
            MaterialNode::TransformUv { uv, transform } => (*transform, self.nodes.get(uv.0)?),
            _ => (UvTransform::IDENTITY, node),
        };
        Some(Placement {
            transform,
            set: set(node)?,
        })
    }

    /// The coordinate set that the normal map is read on, whose tangents it needs.
    pub(crate) fn normal_uv_set(&self) -> u32 {
        self.nodes
            .iter()
            .find_map(|node| match node {
                MaterialNode::NormalMap { uv, .. } => self.placed_uv(uv).map(|p| p.set),
                _ => None,
            })
            .unwrap_or(0)
    }

    /// How normals read through `uv` are turned. A chain of transforms turns them in order.
    fn normal_turn(&self, uv: &Option<NodeRef>) -> [f32; 4] {
        let mut turn = [1.0, 0.0, 0.0, 1.0];
        let mut next = *uv;
        // A validated graph has no cycles, so the chain ends.
        while let Some(MaterialNode::TransformUv { uv, transform }) =
            next.and_then(|r| self.nodes.get(r.0))
        {
            let [a, b, c, d] = transform.normal_turn();
            let [e, f, g, h] = turn;
            turn = [a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h];
            next = Some(*uv);
        }
        turn
    }

    fn match_color_or_tex(&self, r: NodeRef) -> Option<(V3, Option<usize>, Placement)> {
        let none = Placement::default();
        match self.nodes.get(r.0)? {
            MaterialNode::ConstantColor(c) => Some((*c, None, none)),
            MaterialNode::ImageTexture { texture, uv } => {
                Some((V3::splat(1.0), Some(*texture), self.placed_uv(uv)?))
            }
            MaterialNode::MultiplyColor { a, b } => {
                match (self.nodes.get(a.0)?, self.nodes.get(b.0)?) {
                    (
                        MaterialNode::ImageTexture { texture, uv },
                        MaterialNode::ConstantColor(c),
                    )
                    | (
                        MaterialNode::ConstantColor(c),
                        MaterialNode::ImageTexture { texture, uv },
                    ) => Some((*c, Some(*texture), self.placed_uv(uv)?)),
                    (MaterialNode::ConstantColor(ca), MaterialNode::ConstantColor(cb)) => {
                        Some((*ca * *cb, None, none))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn match_float_or_channel(
        &self,
        r: NodeRef,
        expected: ColorChannel,
    ) -> Option<(f32, Option<usize>, Placement)> {
        match self.nodes.get(r.0)? {
            MaterialNode::ConstantFloat(f) => Some((*f, None, Placement::default())),
            MaterialNode::ChannelSelect {
                texture,
                channel,
                uv,
            } if *channel == expected => Some((1.0, Some(*texture), self.placed_uv(uv)?)),
            MaterialNode::MultiplyFloat { a, b } => {
                let (fa, ta, ua) = self.match_float_or_channel(*a, expected)?;
                let (fb, tb, ub) = self.match_float_or_channel(*b, expected)?;
                // The shaders multiply one factor by one texture.
                match (ta, tb) {
                    (Some(_), Some(_)) => None,
                    (Some(texture), None) => Some((fa * fb, Some(texture), ua)),
                    (None, texture) => Some((fa * fb, texture, ub)),
                }
            }
            _ => None,
        }
    }

    /// [`Self::evaluate_surface_shared`] with a second set of texture coordinates.
    pub(crate) fn evaluate_surface_sets(
        &self,
        uvs: [[f32; 2]; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[Arc<TextureImage>],
    ) -> Result<SurfaceSample, MaterialError> {
        let out = self.output.ok_or(MaterialError::MissingOutput)?;
        match self.eval_node(out.0, uvs, normal, tangent, ndv, textures)? {
            SocketValue::Bsdf(s) => Ok(s),
            other => Err(MaterialError::TypeMismatch {
                node: out.0,
                expected: SocketType::Bsdf,
                actual: other.ty(),
            }),
        }
    }

    /// Evaluates an already-validated graph using [`Arc`]-shared textures (zero-copy hot path).
    /// Both sets of texture coordinates read `uv`.
    pub fn evaluate_surface_shared(
        &self,
        uv: [f32; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[Arc<TextureImage>],
    ) -> Result<SurfaceSample, MaterialError> {
        let out = self.output.ok_or(MaterialError::MissingOutput)?;
        let val = self.eval_node(out.0, [uv; 2], normal, tangent, ndv, textures)?;
        match val {
            SocketValue::Bsdf(s) => Ok(s),
            other => Err(MaterialError::TypeMismatch {
                node: out.0,
                expected: SocketType::Bsdf,
                actual: other.ty(),
            }),
        }
    }

    /// Evaluates an already-validated graph without repeating DAG checks (hot path for ray hits).
    pub fn evaluate_surface_unchecked(
        &self,
        uv: [f32; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[TextureImage],
    ) -> Result<SurfaceSample, MaterialError> {
        let out = self.output.ok_or(MaterialError::MissingOutput)?;
        let val = self.eval_node(out.0, [uv; 2], normal, tangent, ndv, textures)?;
        match val {
            SocketValue::Bsdf(s) => Ok(s),
            other => Err(MaterialError::TypeMismatch {
                node: out.0,
                expected: SocketType::Bsdf,
                actual: other.ty(),
            }),
        }
    }

    /// Evaluates the graph at a shading point `(uv, normal, tangent, ndv)`.
    pub fn evaluate_surface(
        &self,
        uv: [f32; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[TextureImage],
    ) -> Result<SurfaceSample, MaterialError> {
        self.validate(textures.len())?;
        self.evaluate_surface_unchecked(uv, normal, tangent, ndv, textures)
    }

    /// Compiles the graph's representative flat [`Material`] at UV `(0.5, 0.5)` for fallback
    /// compatibility with fixed-struct renderers.
    pub fn compile_to_material(
        &self,
        textures: &[TextureImage],
    ) -> Result<Material, MaterialError> {
        let s = self.evaluate_surface(
            [0.5, 0.5],
            v3(0.0, 0.0, 1.0),
            [1.0, 0.0, 0.0, 1.0],
            1.0,
            textures,
        )?;
        Ok(Material {
            base: s.base_color,
            roughness: s.roughness,
            f0: s.f0,
            metallic: s.metallic,
            transmission: s.transmission,
            ior: s.ior,
            glow: s.emission.lum().clamp(0.0, 4.0),
            grain: 0.0,
            sheen: s.sheen,
            sss: s.sss,
            sss_radius: s.sss_radius,
            ..Material::default()
        })
    }

    fn eval_color<T: AsTexture>(
        &self,
        node: NodeRef,
        uvs: [[f32; 2]; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[T],
    ) -> Result<V3, MaterialError> {
        match self.eval_node(node.0, uvs, normal, tangent, ndv, textures)? {
            SocketValue::Color(c) | SocketValue::Vec3(c) => Ok(c),
            SocketValue::Float(f) => Ok(V3::splat(f)),
            other => Err(MaterialError::TypeMismatch {
                node: node.0,
                expected: SocketType::Color,
                actual: other.ty(),
            }),
        }
    }

    fn eval_float<T: AsTexture>(
        &self,
        node: NodeRef,
        uvs: [[f32; 2]; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[T],
    ) -> Result<f32, MaterialError> {
        match self.eval_node(node.0, uvs, normal, tangent, ndv, textures)? {
            SocketValue::Float(f) => Ok(f),
            SocketValue::Color(c) => Ok(c.lum()),
            other => Err(MaterialError::TypeMismatch {
                node: node.0,
                expected: SocketType::Float,
                actual: other.ty(),
            }),
        }
    }

    fn eval_node<T: AsTexture>(
        &self,
        id: usize,
        uvs: [[f32; 2]; 2],
        normal: V3,
        tangent: [f32; 4],
        ndv: f32,
        textures: &[T],
    ) -> Result<SocketValue, MaterialError> {
        let node = self.nodes.get(id).ok_or(MaterialError::UnknownNode(id))?;
        match node {
            MaterialNode::ConstantFloat(f) => Ok(SocketValue::Float(*f)),
            MaterialNode::ConstantColor(c) => Ok(SocketValue::Color(*c)),
            MaterialNode::TexCoord => Ok(SocketValue::Vec2(uvs[0])),
            MaterialNode::TexCoord1 => Ok(SocketValue::Vec2(uvs[1])),
            MaterialNode::TransformUv {
                uv: uv_in,
                transform,
            } => match self.eval_node(uv_in.0, uvs, normal, tangent, ndv, textures)? {
                SocketValue::Vec2(u) => Ok(SocketValue::Vec2(transform.apply(u))),
                other => Err(MaterialError::TypeMismatch {
                    node: uv_in.0,
                    expected: SocketType::Vec2,
                    actual: other.ty(),
                }),
            },
            MaterialNode::ImageTexture { texture, uv: uv_in } => {
                let coords = match uv_in {
                    Some(r) => match self.eval_node(r.0, uvs, normal, tangent, ndv, textures)? {
                        SocketValue::Vec2(u) => u,
                        other => {
                            return Err(MaterialError::TypeMismatch {
                                node: r.0,
                                expected: SocketType::Vec2,
                                actual: other.ty(),
                            })
                        }
                    },
                    None => uvs[0],
                };
                let tex = textures
                    .get(*texture)
                    .map(AsTexture::as_texture)
                    .ok_or(MaterialError::MissingTexture(*texture))?;
                let s = tex.sample(coords[0], coords[1]);
                Ok(SocketValue::Color(v3(s[0], s[1], s[2])))
            }
            MaterialNode::ChannelSelect {
                texture,
                channel,
                uv: uv_in,
            } => {
                let coords = match uv_in {
                    Some(r) => match self.eval_node(r.0, uvs, normal, tangent, ndv, textures)? {
                        SocketValue::Vec2(u) => u,
                        other => {
                            return Err(MaterialError::TypeMismatch {
                                node: r.0,
                                expected: SocketType::Vec2,
                                actual: other.ty(),
                            })
                        }
                    },
                    None => uvs[0],
                };
                let tex = textures
                    .get(*texture)
                    .map(AsTexture::as_texture)
                    .ok_or(MaterialError::MissingTexture(*texture))?;
                let s = tex.sample(coords[0], coords[1]);
                let v = match channel {
                    ColorChannel::R => s[0],
                    ColorChannel::G => s[1],
                    ColorChannel::B => s[2],
                    ColorChannel::A => s[3],
                };
                Ok(SocketValue::Float(v))
            }
            MaterialNode::NormalMap {
                texture,
                strength,
                uv: uv_in,
            } => {
                let coords = match uv_in {
                    Some(r) => match self.eval_node(r.0, uvs, normal, tangent, ndv, textures)? {
                        SocketValue::Vec2(u) => u,
                        other => {
                            return Err(MaterialError::TypeMismatch {
                                node: r.0,
                                expected: SocketType::Vec2,
                                actual: other.ty(),
                            })
                        }
                    },
                    None => uvs[0],
                };
                let tex = textures
                    .get(*texture)
                    .map(AsTexture::as_texture)
                    .ok_or(MaterialError::MissingTexture(*texture))?;
                Ok(SocketValue::Vec3(tex.sample_normal_turned(
                    coords,
                    *strength,
                    self.normal_turn(uv_in),
                    normal,
                    tangent,
                )))
            }
            MaterialNode::MixColor { a, b, factor } => {
                let ca = self.eval_color(*a, uvs, normal, tangent, ndv, textures)?;
                let cb = self.eval_color(*b, uvs, normal, tangent, ndv, textures)?;
                let f = self
                    .eval_float(*factor, uvs, normal, tangent, ndv, textures)?
                    .clamp(0.0, 1.0);
                Ok(SocketValue::Color(ca.lerp(cb, f)))
            }
            MaterialNode::MultiplyColor { a, b } => {
                let ca = self.eval_color(*a, uvs, normal, tangent, ndv, textures)?;
                let cb = self.eval_color(*b, uvs, normal, tangent, ndv, textures)?;
                Ok(SocketValue::Color(ca * cb))
            }
            MaterialNode::MultiplyFloat { a, b } => {
                let fa = self.eval_float(*a, uvs, normal, tangent, ndv, textures)?;
                let fb = self.eval_float(*b, uvs, normal, tangent, ndv, textures)?;
                Ok(SocketValue::Float(fa * fb))
            }
            MaterialNode::Fresnel { ior } => {
                let f0 = ((*ior - 1.0) / (*ior + 1.0)).powi(2).clamp(0.0, 1.0);
                let m = (1.0 - ndv.clamp(0.0, 1.0)).powi(5);
                Ok(SocketValue::Float(f0 + (1.0 - f0) * m))
            }
            MaterialNode::PrincipledBsdf {
                base_color,
                roughness,
                metallic,
                emission,
                normal: n_in,
                sheen,
                sss,
                sss_radius,
                transmission,
                ior,
            } => {
                let base = self.eval_color(*base_color, uvs, normal, tangent, ndv, textures)?;
                let rough = self
                    .eval_float(*roughness, uvs, normal, tangent, ndv, textures)?
                    .clamp(0.02, 1.0);
                let metal = match metallic {
                    Some(m) => self
                        .eval_float(*m, uvs, normal, tangent, ndv, textures)?
                        .clamp(0.0, 1.0),
                    None => 0.0,
                };
                let emit = match emission {
                    Some(e) => self.eval_color(*e, uvs, normal, tangent, ndv, textures)?,
                    None => V3::ZERO,
                };
                let n_out = match n_in {
                    Some(nr) => match self.eval_node(nr.0, uvs, normal, tangent, ndv, textures)? {
                        SocketValue::Vec3(v) => v.norm(),
                        other => {
                            return Err(MaterialError::TypeMismatch {
                                node: nr.0,
                                expected: SocketType::Vec3,
                                actual: other.ty(),
                            })
                        }
                    },
                    None => normal.norm(),
                };
                let f0 = ((*ior - 1.0) / (*ior + 1.0)).powi(2).clamp(0.01, 0.25);
                Ok(SocketValue::Bsdf(SurfaceSample {
                    base_color: base,
                    roughness: rough,
                    metallic: metal,
                    f0,
                    emission: emit,
                    normal: n_out,
                    sheen: sheen.clamp(0.0, 1.0),
                    sss: sss.clamp(0.0, 1.0),
                    sss_radius: sss_radius.max(0.0),
                    transmission: transmission.clamp(0.0, 1.0),
                    ior: ior.max(1.0),
                }))
            }
        }
    }
}
