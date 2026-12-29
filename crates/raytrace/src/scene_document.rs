//! The path-traced view of a resolved version 1 scene document
//! (`rust_motion_rasterizer::scene3d::document`), the kind that the studio and the MCP server
//! edit.
//!
//! The document is +Y up, with sRGB colours and the light intensities of the preview renderer;
//! the path tracer is +Z up, linear and radiometric. What the path tracer cannot show is an
//! error, not a silent change.
//!
//! - Geometry is triangulated and smoothed as the preview does it.
//! - An ambient light is an even sky of its radiance.
//! - A directional, point or spot light of intensity `I` delivers an irradiance of `π·I`, so
//!   that a matte surface of albedo `a` facing it has the preview's brightness, `a·I`. Unlike
//!   the preview, it casts shadows.
//! - A solid background is what the camera sees behind the scene. Without one it sees the sky.
//! - Without any light, surfaces keep their flat colour.
//! - No tone curve is applied: colours brighter than the screen shows are clipped, as in the
//!   preview.

use crate::art::Artwork;
use crate::lights::{Falloff, Light};
use crate::math::{v3, Affine, PI, V3};
use crate::post::{Grade, ToneMap};
use crate::render::Camera;
use crate::scene::{Environment, Ground, Material, MeshData, SceneBuilder};
use rust_motion_rasterizer::mesh3d::{Mat4, Vec3};
use rust_motion_rasterizer::scene::Color;
use rust_motion_rasterizer::scene3d::document::ResolvedScene;
use rust_motion_rasterizer::scene3d::{
    triangulate, Geometry3D, Light3DType, Material3D, Node3D, Scene3DBackground, Scene3DCamera,
    Scene3DLight,
};

/// The smallest roughness the preview draws.
const MIN_ROUGHNESS: f32 = 0.045;

/// Something in a document that the path tracer cannot show.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{place}: {what} cannot be path traced; use the preview renderer")]
pub struct Unsupported {
    /// The node or field at fault.
    pub place: String,
    pub what: &'static str,
}

fn unsupported(place: impl Into<String>, what: &'static str) -> Unsupported {
    Unsupported {
        place: place.into(),
        what,
    }
}

/// Turns a direction or a point of the +Y-up document into the +Z-up world.
fn z_up(v: Vec3) -> V3 {
    v3(v.x, -v.z, v.y)
}

fn linear_channel(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        libm::powf((c + 0.055) / 1.055, 2.4)
    }
}

fn linear(c: Color) -> V3 {
    v3(
        linear_channel(c.r),
        linear_channel(c.g),
        linear_channel(c.b),
    )
}

/// The scene, camera and look that path trace `resolved` at its viewport size.
///
/// # Errors
///
/// [`Unsupported`] names the first thing in the document that cannot be path traced.
pub fn artwork(resolved: &ResolvedScene) -> Result<Artwork, Unsupported> {
    let scene = &resolved.scene;
    let mut builder = SceneBuilder::new();
    let mut nodes = Nodes {
        builder: &mut builder,
        meshes: Vec::new(),
        clip: Clip::of(&scene.camera),
        lit: !scene.lights.is_empty(),
    };
    for (index, node) in scene.nodes.iter().enumerate() {
        nodes.add(node, index, Mat4::IDENTITY)?;
    }

    let mut sky = V3::ZERO;
    for light in &scene.lights {
        add_light(&mut builder, &mut sky, light);
    }
    let mut environment = Environment::new(sky, sky, Vec::new());
    match &scene.background {
        Scene3DBackground::Transparent => {}
        Scene3DBackground::Solid { color } => match color.a {
            0 => {}
            255 => environment = environment.with_backdrop(linear(*color)),
            _ => return Err(unsupported("background", "a translucent colour")),
        },
        Scene3DBackground::Skybox { .. } => {
            return Err(unsupported("background", "a skybox texture"))
        }
    }

    Ok(Artwork {
        scene: builder.finish(Ground::none(), environment),
        camera: camera(&scene.camera)?,
        grade: Grade {
            exposure: 1.0,
            bloom: 0.0,
            vignette: 0.0,
            saturation: 1.0,
            tonemap: ToneMap::Standard,
        },
        width: resolved.viewport.width as usize,
        height: resolved.viewport.height as usize,
        seed: 0,
    })
}

/// The way from `from` to `to`.
fn between(from: Vec3, to: Vec3) -> Vec3 {
    Vec3::new(to.x - from.x, to.y - from.y, to.z - from.z)
}

/// The preview's near and far planes, which the path tracer does not have.
struct Clip {
    eye: Vec3,
    forward: Vec3,
    near: f32,
    far: f32,
}

impl Clip {
    fn of(camera: &Scene3DCamera) -> Self {
        Self {
            eye: camera.position,
            forward: between(camera.position, camera.target).normalize(),
            near: camera.near_clip,
            far: camera.far_clip,
        }
    }

    /// The plane that would cut away part of a surface at `points`.
    fn cutting(&self, world: &Mat4, points: &[Vec3]) -> Option<&'static str> {
        points.iter().find_map(|&point| {
            let depth = between(self.eye, world.transform_point(point)).dot(self.forward);
            if depth > 0.0 && depth < self.near {
                Some("a near plane that cuts the scene")
            } else if depth > self.far {
                Some("a far plane that cuts the scene")
            } else {
                None
            }
        })
    }
}

/// A geometry that has been added, so that nodes that share it share its mesh.
struct Added<'a> {
    geometry: &'a Geometry3D,
    /// `None` for a geometry without a triangle.
    mesh: Option<usize>,
    points: Vec<Vec3>,
}

struct Nodes<'a, 'b> {
    builder: &'b mut SceneBuilder,
    meshes: Vec<Added<'a>>,
    clip: Clip,
    lit: bool,
}

impl<'a> Nodes<'a, '_> {
    fn add(&mut self, node: &'a Node3D, index: usize, parent: Mat4) -> Result<(), Unsupported> {
        if !node.visible {
            return Ok(());
        }
        let name = node.id.clone().unwrap_or_else(|| format!("node_{index}"));
        if node.instancing.is_some() {
            return Err(unsupported(name, "an instancing buffer"));
        }
        let world = node.world_matrix(&parent);
        let material =
            material(&node.material, self.lit).map_err(|what| unsupported(&name, what))?;
        let added = self.mesh(&node.geometry);
        if let Some(mesh) = self.meshes[added].mesh {
            if let Some(what) = self.clip.cutting(&world, &self.meshes[added].points) {
                return Err(unsupported("camera", what));
            }
            self.builder
                .instance_named(name, mesh, placement(&world), vec![material]);
        }
        for child in &node.children {
            self.add(child, index, world)?;
        }
        Ok(())
    }

    /// Where `geometry` is among the added ones, adding it first if it is new.
    fn mesh(&mut self, geometry: &'a Geometry3D) -> usize {
        if let Some(found) = self
            .meshes
            .iter()
            .position(|added| added.geometry == geometry)
        {
            return found;
        }
        let triangles = triangulate(&geometry.to_mesh());
        let mesh = (!triangles.indices.is_empty()).then(|| {
            let mut data = MeshData::default();
            for (&p, &n) in triangles.positions.iter().zip(&triangles.normals) {
                data.push(z_up(p), z_up(n));
            }
            for &t in triangles.indices.as_chunks::<3>().0 {
                data.tri(t[0], t[1], t[2], 0);
            }
            self.builder.mesh(data)
        });
        self.meshes.push(Added {
            geometry,
            mesh,
            points: triangles.positions,
        });
        self.meshes.len() - 1
    }
}

/// The document's object-to-world matrix, for a mesh whose vertices are already turned +Z up.
fn placement(world: &Mat4) -> Affine {
    let column = |i: usize| Vec3::new(world.0[i * 4], world.0[i * 4 + 1], world.0[i * 4 + 2]);
    Affine {
        c0: z_up(column(0)),
        c1: -z_up(column(2)),
        c2: z_up(column(1)),
        t: z_up(column(3)),
    }
}

fn material(material: &Material3D, lit: bool) -> Result<Material, &'static str> {
    let surface = |color: Color, roughness: f32, metallic: f32, unlit: bool| {
        if color.a < 255 {
            return Err("a translucent colour");
        }
        Ok(Material {
            base: linear(color),
            roughness: roughness.clamp(MIN_ROUGHNESS, 1.0),
            metallic: metallic.clamp(0.0, 1.0),
            unlit,
            ..Material::default()
        })
    };
    match material {
        Material3D::Pbr(m) => {
            if m.base_color_texture.is_some()
                || m.metallic_roughness_texture.is_some()
                || m.normal_texture.is_some()
            {
                return Err("a texture");
            }
            if m.emissive_intensity > 0.0 && m.emissive_color != Color::BLACK {
                return Err("an emissive surface");
            }
            surface(m.base_color, m.roughness, m.metallic, !lit)
        }
        // The preview draws it as a matte surface of its tint.
        Material3D::MatCap(m) => surface(m.tint, 1.0, 0.0, !lit),
        Material3D::Unlit(m) => {
            if m.texture.is_some() {
                return Err("a texture");
            }
            surface(m.color, 1.0, 0.0, true)
        }
        Material3D::Wireframe(_) => Err("a wireframe material"),
        Material3D::BlinnPhong(_) => Err("a Blinn-Phong material"),
    }
}

fn add_light(builder: &mut SceneBuilder, sky: &mut V3, light: &Scene3DLight) {
    let radiance = linear(light.color) * light.intensity.max(0.0);
    let falloff = Falloff::Ranged {
        range: light.range.clamp(0.0, 1.0e12),
        decay: light.decay.clamp(0.0, 64.0),
    };
    let cos = |degrees: f32| libm::cosf(degrees.clamp(0.0, 180.0).to_radians());
    match light.light_type {
        Light3DType::Ambient => *sky += radiance,
        Light3DType::Directional => builder.light(Light::Directional {
            toward: -z_up(light.direction).norm(),
            irradiance: radiance * PI,
            angle: 0.0,
        }),
        Light3DType::Point => builder.light(Light::Point {
            position: z_up(light.position),
            intensity: radiance * PI,
            radius: 0.0,
            falloff,
        }),
        Light3DType::Spot => builder.light(Light::Spot {
            position: z_up(light.position),
            direction: z_up(light.direction).norm(),
            intensity: radiance * PI,
            radius: 0.0,
            falloff,
            cos_inner: cos(light.inner_cone_angle_deg),
            cos_outer: cos(light.outer_cone_angle_deg),
        }),
    }
}

fn camera(camera: &Scene3DCamera) -> Result<Camera, Unsupported> {
    if camera.is_orthographic {
        return Err(unsupported("camera", "an orthographic projection"));
    }
    if camera.dof.is_some() {
        return Err(unsupported("camera", "a depth of field setting"));
    }
    let eye = z_up(camera.position);
    let target = z_up(camera.target);
    let forward = (target - eye).norm();
    // When the view runs along the given up direction, take the one the preview takes.
    let up = [
        camera.up,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
    ]
    .into_iter()
    .map(|up| z_up(up).norm())
    .find(|&up| forward.cross(up).len() >= 1.0e-4)
    .unwrap_or_else(|| z_up(Vec3::new(0.0, 1.0, 0.0)));
    Ok(Camera {
        eye,
        target,
        up,
        fov: camera.fov_y_deg,
        aperture: 0.0,
        focus: (target - eye).len(),
    })
}

/// A camera of [`artwork`] as camera moves see it. [`crate::compile_timeline_frame`] orbits
/// around +Y, and the world's up here is +Z.
pub fn to_timeline_camera(camera: Camera) -> Camera {
    let turn = |v: V3| v3(v.x, v.z, -v.y);
    Camera {
        eye: turn(camera.eye),
        target: turn(camera.target),
        up: turn(camera.up),
        ..camera
    }
}

/// The inverse of [`to_timeline_camera`].
pub fn from_timeline_camera(camera: Camera) -> Camera {
    let turn = |v: V3| v3(v.x, -v.z, v.y);
    Camera {
        eye: turn(camera.eye),
        target: turn(camera.target),
        up: turn(camera.up),
        ..camera
    }
}
