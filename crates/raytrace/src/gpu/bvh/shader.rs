//! The `gpu-bvh` shader, compiled with only the parts a scene uses.
//!
//! `bvh_pt.wgsl` marks its optional parts with `//#if NAME`, `//#else` and `//#endif` lines.
//! A plain scene is compiled without glass, environment maps, local lights, cutouts and the
//! statistics of adaptive sampling, so it costs no more than before those existed. It also keeps
//! the shader small enough for the Windows software adapter (WARP), whose compiler crashes on
//! the whole of it.

use super::GpuSceneTables;

const SOURCE: &str = include_str!("bvh_pt.wgsl");

/// The optional parts of the path tracer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Features {
    pub glass: bool,
    pub env_map: bool,
    pub lights: bool,
    /// Cutouts and blended surfaces.
    pub cutouts: bool,
    pub blend: bool,
    pub adaptive: bool,
}

impl Features {
    /// What the scene behind these tables needs, and with `adaptive` a render that stops
    /// sampling a pixel once its noise is low enough.
    pub(super) fn of(tables: &GpuSceneTables, adaptive: bool) -> Self {
        Self {
            glass: tables.scene[2] != 0,
            env_map: tables.env_size[2] != 0,
            lights: tables.scene[1] != 0,
            cutouts: tables.scene[3] != 0,
            blend: tables.scene[3] & 2 != 0,
            adaptive,
        }
    }

    /// Whether the compiler of the Windows software adapter (WARP) gets through the shader with
    /// these parts. It crashes on glass next to lights or an environment map, so scenes with
    /// glass, an environment map or cutouts are refused there; local lights compile.
    pub(super) fn compiles_on_warp(self) -> bool {
        !(self.glass || self.env_map || self.cutouts || self.blend)
    }

    fn has(self, name: &str) -> bool {
        match name {
            "GLASS" => self.glass,
            "ENVMAP" => self.env_map,
            "LIGHTS" => self.lights,
            "CUTOUT" => self.cutouts,
            // Shadow rays walk through what lets some light past.
            "WALK" => self.glass || self.blend,
            "ADAPTIVE" => self.adaptive,
            _ => panic!("unknown shader feature {name}"),
        }
    }

    /// The WGSL with these parts only.
    pub(super) fn source(self) -> String {
        preprocess(SOURCE, |name| self.has(name))
    }
}

/// Keeps the lines outside directives and inside the blocks that are on. Blocks may nest.
fn preprocess(source: &str, on: impl Fn(&str) -> bool) -> String {
    // Whether each enclosing block is taken.
    let mut blocks: Vec<bool> = Vec::new();
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        let directive = line.trim();
        if let Some(name) = directive.strip_prefix("//#if ") {
            blocks.push(on(name.trim()));
        } else if directive == "//#else" {
            let taken = blocks.last_mut().expect("//#else without //#if");
            *taken = !*taken;
        } else if directive == "//#endif" {
            blocks.pop().expect("//#endif without //#if");
        } else if blocks.iter().all(|&taken| taken) {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(blocks.is_empty(), "//#if without //#endif");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_combination() -> impl Iterator<Item = Features> {
        (0..64).map(|bits| Features {
            glass: bits & 1 != 0,
            env_map: bits & 2 != 0,
            lights: bits & 4 != 0,
            cutouts: bits & 8 != 0,
            blend: bits & 16 != 0,
            adaptive: bits & 32 != 0,
        })
    }

    #[test]
    fn every_combination_of_features_is_valid_wgsl() {
        for features in every_combination() {
            let source = features.source();
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{features:?}: {}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{features:?}: {e:?}"));
        }
    }

    #[test]
    fn a_feature_that_is_off_leaves_no_code() {
        let plain = Features::default().source();
        for code in [
            "sample_glass(",
            "glass_reflection(",
            "env_map_sample(",
            "env_map_radiance(",
            "sample_light(",
            "hit_light(",
            "let cutoff",
            "//#",
        ] {
            assert!(!plain.contains(code), "{code}");
        }
    }

    #[test]
    fn the_windows_software_adapter_takes_plain_scenes_and_local_lights() {
        let taken: Vec<Features> = every_combination()
            .filter(|f| f.compiles_on_warp())
            .collect();
        let with = |lights, adaptive| Features {
            lights,
            adaptive,
            ..Features::default()
        };
        assert_eq!(
            taken,
            [
                with(false, false),
                with(true, false),
                with(false, true),
                with(true, true)
            ]
        );
    }

    #[test]
    fn the_sampling_statistics_are_compiled_only_with_a_noise_threshold() {
        // With them in a shader that did not use them, FXC's optimizer made DirectX 12 render
        // a washed-out picture.
        assert!(!Features::default().source().contains("stats"));
        let adaptive = Features {
            adaptive: true,
            ..Features::default()
        };
        assert!(adaptive.source().contains("stats_index"));
    }

    #[test]
    fn nested_and_alternative_blocks() {
        let source = "a\n//#if A\nb\n//#if B\nc\n//#else\nd\n//#endif\n//#else\ne\n//#endif\nf\n";
        let with = |on: &'static [&str]| preprocess(source, |name| on.contains(&name));
        assert_eq!(with(&[]), "a\ne\nf\n");
        assert_eq!(with(&["A"]), "a\nb\nd\nf\n");
        assert_eq!(with(&["A", "B"]), "a\nb\nc\nf\n");
        assert_eq!(with(&["B"]), "a\ne\nf\n");
    }
}
