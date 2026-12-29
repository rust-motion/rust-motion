//! Version 1 scene documents (`rust_motion_rasterizer::scene3d::document`): the drawing that
//! `rust-motion scene3d render` and the studio share. Version 2 documents are path-traced.

use rust_motion_rasterizer::mesh3d::Mesh3D;
use rust_motion_rasterizer::scene3d::document::{
    render_png, resolve, DocumentError, ModelCache, Picture, Scene3DDocument,
};
use rust_motion_rasterizer::security::{MediaRoot, MediaRootError};
use rust_motion_raytrace::Artwork;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Keys that only a version 2 document has.
const PATH_TRACER_KEYS: [&str; 3] = ["look", "backdrop", "seed"];

/// Why a scene document could not be drawn.
pub(crate) struct DrawError {
    /// The document error code, when the document is at fault.
    pub(crate) code: Option<&'static str>,
    /// What went wrong. A scene document's errors start with `[<code>]`.
    pub(crate) message: String,
}

impl DrawError {
    fn coded(code: &'static str, message: impl std::fmt::Display) -> Self {
        Self {
            code: Some(code),
            message: format!("[{code}] {message}"),
        }
    }
}

impl From<DocumentError> for DrawError {
    fn from(error: DocumentError) -> Self {
        Self::coded(error.code(), error)
    }
}

/// Whether `text` is meant for the path tracer (`version: 2`) rather than the rasterizer.
///
/// A document without a version that has a key only a version 2 document has also goes to the
/// path tracer, which says that the version is missing.
pub(crate) fn is_path_tracer_document(text: &str) -> bool {
    let Ok(Value::Object(root)) = serde_json::from_str(text) else {
        return false;
    };
    match root.get("version") {
        Some(version) => version.as_i64() == Some(2),
        None => PATH_TRACER_KEYS.iter().any(|key| root.contains_key(*key)),
    }
}

/// The folder that the glTF paths of the scene file `scene` start in, and may not leave.
pub(crate) fn scene_folder(scene: &Path) -> &Path {
    scene
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Draw the version 1 scene document `text`. glTF files are read from inside `folder`.
/// `max_side` shrinks the picture so that its longer side is at most that many pixels.
pub(crate) fn draw(text: &str, folder: &Path, max_side: Option<u32>) -> Result<Picture, DrawError> {
    if is_path_tracer_document(text) {
        return Err(DrawError::coded(
            "unsupported_version",
            "this is a version 2 document, which is path-traced with `rust-motion scene3d \
             render`; this view draws version 1 scene documents",
        ));
    }
    let document = Scene3DDocument::from_json(text)?;
    let mut models = ModelCache::default();
    let resolved = resolve(&document, &mut |path: &str| {
        load_asset(folder, path, &mut models)
    })?;
    render_png(&resolved, max_side).map_err(|message| DrawError {
        code: None,
        message,
    })
}

/// A version 1 scene document ready for the path tracer.
pub(crate) struct PathScene {
    pub(crate) artwork: Artwork,
    /// What the picture was made of: the text and every model it names, so that a resumed
    /// animation does not mix frames of different scenes.
    pub(crate) source_tag: String,
}

/// The version 1 scene document `text` for the path tracer. glTF files are read from inside
/// `folder`.
pub(crate) fn path_scene(text: &str, folder: &Path) -> Result<PathScene, DrawError> {
    let document = Scene3DDocument::from_json(text)?;
    let mut models = ModelCache::default();
    let mut source_tag = format!("document:{text}");
    let mut tagged = HashSet::new();
    let resolved = resolve(&document, &mut |path: &str| {
        let file = model_file(folder, path)?;
        // Decoded before it is read for the tag: decoding refuses what must not be read, such
        // as a FIFO or a file too large to hold.
        let mesh = models.read(&file)?;
        if tagged.insert(path.to_string()) {
            let bytes = std::fs::read(&file).map_err(|error| error.to_string())?;
            let digest: String = Sha256::digest(&bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            source_tag.push_str(&format!("\nmodel:{path}:{digest}"));
        }
        Ok(mesh)
    })?;
    let artwork = rust_motion_raytrace::scene_document::artwork(&resolved)
        .map_err(|error| DrawError::coded("unsupported", error))?;
    Ok(PathScene {
        artwork,
        source_tag,
    })
}

/// [`draw`] for the studio, which shows only the text of a failure.
///
/// # Errors
///
/// A document that cannot be read gives `[<code>] <message>`, the same text the MCP tools return.
pub(crate) fn draw_scene(
    text: &str,
    folder: &Path,
    max_side: Option<u32>,
) -> Result<Picture, String> {
    draw(text, folder, max_side).map_err(|failure| failure.message)
}

fn load_asset(folder: &Path, path: &str, models: &mut ModelCache) -> Result<Arc<Mesh3D>, String> {
    let file = model_file(folder, path)?;
    models.read(&file)
}

/// Where the model named `path` by a scene in `folder` is: a relative path starting there, or an
/// absolute one that starts with the folder.
///
/// # Errors
///
/// The path leaves the folder, by its text or through a link, or nothing is there.
pub(crate) fn model_file(folder: &Path, path: &str) -> Result<PathBuf, String> {
    let root = MediaRoot::new(folder)
        .map_err(|error| format!("cannot read the scene's folder: {error}"))?;
    root.resolve(path).map_err(|error| match error {
        MediaRootError::Outside => "the file is outside the scene's folder".to_string(),
        MediaRootError::Io(error) => error.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::{draw_scene, is_path_tracer_document, path_scene};
    use std::path::Path;

    #[test]
    fn the_version_picks_the_renderer() {
        assert!(is_path_tracer_document(r#"{"version": 2, "nodes": []}"#));
        assert!(is_path_tracer_document(
            r#"{"look": "candy_pop", "nodes": []}"#
        ));
        assert!(!is_path_tracer_document(r#"{"version": 1, "nodes": []}"#));
        assert!(!is_path_tracer_document(r#"{"nodes": []}"#));
        assert!(!is_path_tracer_document("{"));
    }

    #[test]
    fn a_version_2_document_is_named_as_one() {
        let Err(message) = draw_scene(
            r#"{"version": 2, "seed": 7, "nodes": []}"#,
            Path::new("."),
            None,
        ) else {
            panic!("drew a version 2 document");
        };
        assert!(
            message.starts_with("[unsupported_version]") && message.contains("path-traced"),
            "{message}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_in_place_of_a_model_is_refused_and_not_read() {
        let dir = tempfile::tempdir().unwrap();
        let made = std::process::Command::new("mkfifo")
            .arg(dir.path().join("fifo.gltf"))
            .status();
        assert!(made.unwrap().success());
        let folder = dir.path().to_path_buf();
        let (send, receive) = std::sync::mpsc::channel();

        std::thread::spawn(move || {
            let text = r#"{"nodes":[{"id":"a","shape":{"type":"gltf","path":"fifo.gltf"}}]}"#;
            let outcome = path_scene(text, &folder).map(|_| ());
            let _ = send.send(outcome.map_err(|failure| failure.message));
        });
        let outcome = receive
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("it is waiting on the FIFO");

        let message = outcome.expect_err("a FIFO is no model");
        assert!(message.contains("not a file"), "{message}");
    }
}
