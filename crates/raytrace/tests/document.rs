//! Version 2 document parsing, typed errors and resolution tests.

mod common;

use rust_motion_raytrace::{parse_document, render_artwork, DocumentError, SampleOverrides, Tier};

fn tiny(width: usize, height: usize, spp: u32, depth: u32) -> SampleOverrides {
    SampleOverrides {
        spp: Some(spp),
        depth: Some(depth),
        width: Some(width),
        height: Some(height),
        ..SampleOverrides::default()
    }
}

#[test]
fn checked_in_hearts_document_matches_the_builtin_artwork() {
    let document = parse_document(common::HEARTS_DOC).expect("valid document");
    assert_eq!(document.viewport().width, 1080);
    assert_eq!(document.viewport().height, 1350);
    assert_eq!(document.seed(), 7);
    assert_eq!(document.node_count(), 1);
    let resolved = document.resolve();
    let builtin = common::hearts_builtin_artwork();
    assert_eq!(
        resolved.artwork.scene.instance_count(),
        builtin.scene.instance_count()
    );
    assert_eq!(
        resolved.artwork.scene.unique_triangles(),
        builtin.scene.unique_triangles()
    );
    let overrides = tiny(24, 30, 1, 2);
    let from_doc = render_artwork(&resolved.artwork, Tier::Final, Some(7), overrides);
    let from_builtin = render_artwork(&builtin, Tier::Final, Some(7), overrides);
    assert_eq!(from_doc.width, 24);
    assert_eq!(from_doc.height, 30);
    assert_eq!(from_doc.rgb, from_builtin.rgb);
    assert!(from_doc
        .rgb
        .as_chunks::<3>()
        .0
        .iter()
        .any(|p| *p != [0, 0, 0]));
}

#[test]
fn document_renders_small_frame_with_pixels() {
    let document = parse_document(common::HEARTS_DOC).expect("valid document");
    let artwork = document.resolve().artwork;
    let rendered = render_artwork(&artwork, Tier::Final, Some(7), tiny(16, 20, 1, 2));
    assert_eq!(rendered.rgb.len(), 16 * 20 * 3);
    assert_eq!(rendered.width, 16);
    assert_eq!(rendered.height, 20);
    let first = [rendered.rgb[0], rendered.rgb[1], rendered.rgb[2]];
    assert!(
        rendered.rgb.as_chunks::<3>().0.iter().any(|p| *p != first),
        "the frame should not be one flat colour"
    );
    assert!(rendered.mean_spp >= 1.0);
}

#[test]
fn version_is_checked_before_strict_parsing() {
    let error = parse_document(r#"{ "version": 3, "not_a_field": true }"#).unwrap_err();
    assert_eq!(error, DocumentError::UnsupportedVersion { found: 3 });

    let error = parse_document(r#"{ "version": 2.5, "nodes": [] }"#).unwrap_err();
    assert!(matches!(
        error,
        DocumentError::InvalidValue { field, .. } if field == "version"
    ));

    let error = parse_document(r#"{ "version": "2", "nodes": [] }"#).unwrap_err();
    assert!(matches!(error, DocumentError::InvalidType { .. }));

    let error = parse_document(r#"{ "nodes": [] }"#).unwrap_err();
    assert!(matches!(error, DocumentError::MissingField { field, .. } if field == "version"));
}

#[test]
fn unknown_names_suggest_the_nearest_known_word() {
    let error = parse_document(
        r#"{
            "version": 2,
            "looks": "candy_pop",
            "nodes": [ { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } } } ]
        }"#,
    )
    .unwrap_err();
    match error {
        DocumentError::UnknownName {
            name, suggestion, ..
        } => {
            assert_eq!(name, "looks");
            assert!(suggestion.contains("look"), "{suggestion}");
        }
        other => panic!("expected UnknownName, got {other:?}"),
    }

    let error = parse_document(
        r#"{
            "version": 2,
            "nodes": [ { "id": "a", "shape": { "type": "inflate", "outline": { "name": "hart" } } } ]
        }"#,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("did you mean `heart`"),
        "{error}"
    );
}

#[test]
fn invalid_documents_fail_with_typed_errors() {
    let duplicate = r#"{
        "version": 2,
        "nodes": [
            { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } } },
            { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } } }
        ]
    }"#;
    assert!(matches!(
        parse_document(duplicate).unwrap_err(),
        DocumentError::DuplicateId { .. }
    ));

    let reserved = r#"{
        "version": 2,
        "nodes": [ { "id": "ground", "shape": { "type": "inflate", "outline": { "name": "heart" } } } ]
    }"#;
    assert!(matches!(
        parse_document(reserved).unwrap_err(),
        DocumentError::InvalidValue { field, .. } if field == "id"
    ));

    let bad_color = r#"{
        "version": 2,
        "backdrop": { "type": "flat", "colors": ["nope"] },
        "nodes": [ { "id": "a", "shape": { "type": "inflate", "outline": { "name": "heart" } } } ]
    }"#;
    assert!(matches!(
        parse_document(bad_color).unwrap_err(),
        DocumentError::InvalidColor { .. }
    ));

    let empty = r#"{ "version": 2, "nodes": [] }"#;
    assert!(matches!(
        parse_document(empty).unwrap_err(),
        DocumentError::InvalidValue { field, .. } if field == "nodes"
    ));

    let too_big = format!(
        "{{\"version\":2,\"nodes\":[{{\"id\":\"a\",\"shape\":{{\"type\":\"inflate\",\"outline\":{{\"name\":\"heart\"}}}}}}],\"pad\":\"{}\"}}",
        "x".repeat(2_000_000)
    );
    assert!(matches!(
        parse_document(&too_big).unwrap_err(),
        DocumentError::TooLarge { .. }
    ));

    let too_many = r#"{
        "version": 2,
        "viewport": { "width": 1, "height": 8192 },
        "nodes": [ {
            "id": "a",
            "shape": { "type": "inflate", "outline": { "name": "heart" } },
            "arrange": { "type": "tile", "across": 8, "bleed": true }
        } ]
    }"#;
    assert!(matches!(
        parse_document(too_many).unwrap_err(),
        DocumentError::InvalidValue { field, .. } if field == "across"
    ));
}

#[test]
fn defaults_resolve_and_explain_prints_them() {
    let minimal = r#"{
        "version": 2,
        "nodes": [ { "id": "hearts", "shape": { "type": "inflate", "outline": { "name": "heart" } } } ]
    }"#;
    let document = parse_document(minimal).expect("valid minimal document");
    let explain = document.explain();
    assert!(
        explain.contains("viewport: 1080x1350 (seed 1)"),
        "{explain}"
    );
    assert!(explain.contains("look: plain"), "{explain}");
    assert!(explain.contains("lens normal"), "{explain}");
    assert!(explain.contains("no arrange (1 copy)"), "{explain}");

    let full = parse_document(common::HEARTS_DOC).expect("valid full document");
    let explain = full.explain();
    assert!(explain.contains("look: candy_pop"), "{explain}");
    assert!(explain.contains("5x7 (35 copies)"), "{explain}");
    assert!(explain.contains("lens long (fov 21.00 deg"), "{explain}");
    assert!(explain.contains("puff balloon = 0.98"), "{explain}");
    assert!(
        explain.contains("palette candy x7 assign neighbours_differ"),
        "{explain}"
    );
    assert!(explain.contains("4 softboxes"), "{explain}");
}

#[test]
fn arrangement_words_change_layout_predictably() {
    let base = |arrange: &str| {
        r##"{
            "version": 2,
            "viewport": { "width": 1080, "height": 1350 },
            "nodes": [{
                "id": "a",
                "shape": { "type": "inflate", "outline": { "name": "heart" } },
                "material": { "preset": "candy", "color": "#ff0000" },
                "arrange": ARRANGE
            }]
        }"##
        .replace("ARRANGE", arrange)
    };
    let snug = parse_document(&base(
        r#"{"type":"tile","pattern":"brick","across":3,"spacing":"snug","jitter":"lively","bleed":true}"#,
    ))
    .unwrap()
    .resolve();
    let quiet = parse_document(&base(
        r#"{"type":"tile","pattern":"brick","across":3,"spacing":"snug","jitter":"none","bleed":false}"#,
    ))
    .unwrap()
    .resolve();
    let airy = parse_document(&base(
        r#"{"type":"tile","pattern":"brick","across":2,"spacing":"airy","jitter":"calm","bleed":true}"#,
    ))
    .unwrap()
    .resolve();
    assert_eq!(snug.artwork.scene.instance_count(), 35);
    assert_eq!(quiet.artwork.scene.instance_count(), 3 * 4);
    assert_eq!(airy.artwork.scene.instance_count(), 3 * 5);
}

#[test]
fn extended_example_documents_parse_and_explain_all_families() {
    let cases = [
        ("../../examples/3d/jelly.json", "gpu_jelly", "jelly_dome"),
        ("../../examples/3d/glass.json", "gpu_glass", "glass_form"),
        ("../../examples/3d/cluster.json", "gpu_toys", "toy"),
        ("../../examples/3d/creature.json", "gpu_toys", "creature"),
        (
            "../../examples/3d/megacity.json",
            "gpu_megacity",
            "megacity",
        ),
        ("../../examples/3d/diorama.json", "gpu_megacity", "megacity"),
        (
            "../../examples/3d/cyberdeck.json",
            "gpu_cyberdeck",
            "cyberdeck",
        ),
    ];
    for (path, expected_family, expected_word) in cases {
        let full = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        let text = std::fs::read_to_string(&full).expect("example document exists");
        let parsed = rust_motion_raytrace::parse_any_document(&text)
            .unwrap_or_else(|e| panic!("{path} failed to parse: {e}"));
        assert_eq!(parsed.family_name(), expected_family, "{path}");
        let tl = parsed.timeline().expect("example has timeline");
        assert_eq!(tl.frame_count(), 48, "{path}");
        let explain = parsed.explain();
        assert!(explain.contains(expected_word), "{path}: {explain}");
        assert!(explain.contains("timeline:"), "{path}: {explain}");
    }
}

#[test]
fn timeline_and_mixed_family_validation_return_typed_errors() {
    let mixed = r#"{
        "version": 2,
        "nodes": [
            { "id": "j", "shape": { "type": "jelly_dome" } },
            { "id": "g", "shape": { "type": "glass_form", "form": "orb" } }
        ]
    }"#;
    assert!(matches!(
        rust_motion_raytrace::parse_any_document(mixed).unwrap_err(),
        DocumentError::InvalidValue { field, .. } if field == "nodes"
    ));

    let bad_target = r#"{
        "version": 2,
        "nodes": [ { "id": "jelly", "shape": { "type": "jelly_dome" } } ],
        "timeline": {
            "duration": 2.0,
            "fps": 24,
            "shots": [
                { "from": 0.0, "to": 2.0, "actions": [ { "target": "ghost", "verb": "bob" } ] }
            ]
        }
    }"#;
    assert!(matches!(
        rust_motion_raytrace::parse_any_document(bad_target).unwrap_err(),
        DocumentError::InvalidValue { field, .. } if field == "target"
    ));
}
