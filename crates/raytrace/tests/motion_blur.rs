//! The moments that an open shutter is traced at.

use rust_motion_raytrace::{
    compile_timeline_at, compile_timeline_frame, parse_any_document, v3, Camera, CameraMotion,
    CameraMove, ParsedDocument, SampleOverrides, Shot, Shutter, Tier, Timeline, TraceBackend,
    Tracer,
};

fn settings(spp: u32) -> rust_motion_raytrace::Settings {
    let mut settings = Tier::Final.settings(32, 24, 7);
    settings.spp = spp;
    settings.noise = 0.01;
    settings
}

fn camera() -> Camera {
    Camera {
        eye: v3(0.0, 0.0, 10.0),
        target: v3(0.0, 0.0, 0.0),
        up: v3(0.0, 1.0, 0.0),
        fov: 30.0,
        aperture: 0.0,
        focus: 10.0,
    }
}

fn orbit(loop_seamless: bool) -> Timeline {
    Timeline {
        duration: 1.0,
        fps: 4.0,
        loop_seamless,
        shots: vec![Shot {
            from: 0.0,
            to: 1.0,
            camera: Some(CameraMotion {
                kind: CameraMove::Orbit,
                amount: 360.0,
            }),
            actions: Vec::new(),
        }],
    }
}

#[test]
fn a_time_between_frames_is_between_their_times() {
    for timeline in [orbit(true), orbit(false)] {
        for frame in 0..6 {
            assert_eq!(
                timeline.sample_time_at(f64::from(frame)),
                timeline.sample_time(frame),
                "frame {frame}"
            );
        }
        let (_, before) = timeline.sample_time(1);
        let (_, after) = timeline.sample_time(2);
        let (_, between) = timeline.sample_time_at(1.5);
        assert!((between - (before + after) / 2.0).abs() < 1e-12);
    }
}

#[test]
fn a_camera_between_frames_is_between_their_cameras() {
    let timeline = orbit(true);
    let at = |frame: f64| {
        compile_timeline_at(&timeline, frame, camera(), &[])
            .expect("no targets")
            .camera
            .eye
    };
    let of = |frame: u32| {
        compile_timeline_frame(&timeline, frame, camera(), &[])
            .expect("no targets")
            .camera
            .eye
    };
    // A quarter turn each frame: half a frame is an eighth of a turn.
    assert_eq!(at(1.0), of(1));
    let eighth = 10.0 * std::f32::consts::FRAC_1_SQRT_2;
    assert!((at(0.5).x - eighth).abs() < 1e-4, "{:?}", at(0.5));
    assert!((at(0.5).z - eighth).abs() < 1e-4, "{:?}", at(0.5));
}

#[test]
fn the_moments_of_a_shutter_share_the_samples_evenly() {
    let shutter = Shutter::new(0.5, 4).expect("a shutter");

    let moments: Vec<_> = shutter.moments(&settings(100)).collect();

    let offsets: Vec<f64> = moments.iter().map(|(offset, _)| *offset).collect();
    assert_eq!(offsets, [0.0625, 0.1875, 0.3125, 0.4375]);
    for (_, set) in &moments {
        assert_eq!(set.spp, 25);
        // A pixel that stopped early in one moment would weigh that moment less.
        assert_eq!(set.noise, 0.0);
    }
    let mut seeds: Vec<u32> = moments.iter().map(|(_, set)| set.seed).collect();
    assert_eq!(seeds[0], 7);
    seeds.sort_unstable();
    seeds.dedup();
    assert_eq!(seeds.len(), 4, "no two moments repeat each other's noise");
}

#[test]
fn a_shutter_gives_every_moment_a_sample() {
    let shutter = Shutter::new(1.0, 8).expect("a shutter");

    let moments: Vec<_> = shutter.moments(&settings(1)).collect();

    // Fewer moments than asked for would blur nothing at all at one sample a pixel.
    assert_eq!(moments.len(), 8);
    assert!(moments.iter().all(|(_, set)| set.spp == 1));
}

#[test]
fn a_shutter_is_open_for_a_part_of_a_frame() {
    for open in [0.0, -0.5, 1.5, f32::NAN, f32::INFINITY] {
        assert!(Shutter::new(open, 8).is_err(), "{open}");
    }
    for steps in [0, 1, 65] {
        assert!(Shutter::new(0.5, steps).is_err(), "{steps}");
    }
    assert!(Shutter::new(1.0, 2).is_ok());
    assert!(Shutter::new(0.001, 64).is_ok());
}

#[test]
fn an_exposure_is_the_mean_of_its_moments() {
    let document = r#"{"version": 2, "viewport": {"width": 32, "height": 24},
        "nodes": [{"id": "a", "shape": {"type": "inflate", "outline": {"name": "heart"}}}]}"#;
    let ParsedDocument::Cpu(document) = parse_any_document(document).expect("a document") else {
        panic!("a path-traced document");
    };
    let art = document.resolve().artwork;
    let (settings, _) = rust_motion_raytrace::resolve_overrides(
        &art,
        Tier::Final,
        None,
        SampleOverrides::default(),
    );
    let mut settings = settings;
    settings.spp = 8;
    let shutter = Shutter::new(0.5, 2).expect("a shutter");
    let mut tracer = Tracer::new(TraceBackend::Cpu).expect("CPU");

    let mut offsets = Vec::new();
    let film = shutter
        .expose(&settings, |offset, set| {
            offsets.push(offset);
            tracer.trace(&art, set, false)
        })
        .expect("an exposure");

    assert_eq!(offsets, [0.125, 0.375]);
    assert_eq!(film.mean_spp(), 8.0);
    let apart: Vec<_> = shutter
        .moments(&settings)
        .map(|(_, set)| {
            tracer
                .trace(&art, &set, false)
                .expect("a film")
                .linear(false)
        })
        .collect();
    for (i, pixel) in film.linear(false).into_iter().enumerate() {
        let mean = (apart[0][i] + apart[1][i]) * 0.5;
        assert!(
            (pixel - mean).len() <= 1e-5 * (1.0 + mean.len()),
            "pixel {i}"
        );
    }
}

#[test]
fn a_moment_is_held_before_the_next_cut() {
    let shot = |from, to| Shot {
        from,
        to,
        camera: None,
        actions: Vec::new(),
    };
    for loop_seamless in [false, true] {
        let timeline = Timeline {
            duration: 1.0,
            fps: 4.0,
            loop_seamless,
            shots: vec![shot(0.0, 0.5), shot(0.5, 1.0)],
        };
        // The cut at 0.5 s: 1.5 frames from the start, or 2 of a loop.
        let cut = if loop_seamless { 2.0 } else { 1.5 };

        let held = timeline.before_next_cut(1, cut + 0.4);

        assert!(held < cut && held > cut - 1e-3, "{held} for {cut}");
        assert!(timeline.sample_time_at(held).1 < 0.5);
        assert_eq!(timeline.before_next_cut(1, 1.2), 1.2);
        // A frame after the cut is in the new shot, and the end of the animation is no cut.
        assert_eq!(timeline.before_next_cut(2, 2.9), 2.9);
    }
}
