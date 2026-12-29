//! The studio serving a 3D scene file over HTTP and WebSocket.

use futures_util::StreamExt;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Error as SocketError;

/// Generous: the test machine may be busy, and nothing is timed.
const PATIENCE: Duration = Duration::from_secs(60);

fn scene(color: &str) -> String {
    json!({
        "viewport": { "width": 160, "height": 90 },
        "nodes": [ { "id": "block", "shape": { "type": "box", "size": [1.0, 1.0, 1.0] },
                     "material": { "color": color } } ]
    })
    .to_string()
}

/// Serve `project` on a free port for the rest of the test.
async fn start(project: Option<&Path>) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let project = project.map(Path::to_path_buf);
    tokio::spawn(async move {
        rust_motion_cli::studio::serve_studio(listener, project.as_deref())
            .await
            .unwrap();
    });
    address
}

async fn get(address: SocketAddr, path: &str) -> reqwest::Response {
    reqwest::get(format!("http://{address}{path}"))
        .await
        .unwrap()
}

/// Ask until the scene has reached `revision`.
async fn wait_for(address: SocketAddr, revision: u64) -> Value {
    let started = Instant::now();
    loop {
        let state: Value = get(address, "/api/scene").await.json().await.unwrap();
        if state["revision"].as_u64().is_some_and(|r| r >= revision) {
            return state;
        }
        assert!(started.elapsed() < PATIENCE, "still at {state}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn frame(address: SocketAddr) -> Vec<u8> {
    let response = get(address, "/api/scene/frame.png").await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "image/png");
    assert_eq!(response.headers()["cache-control"], "no-store");
    response.bytes().await.unwrap().to_vec()
}

#[tokio::test]
async fn a_foreign_host_gets_403() {
    let address = start(None).await;
    let client = reqwest::Client::new();
    let status = |host: &str| {
        let request = client
            .get(format!("http://{address}/api/status"))
            .header(reqwest::header::HOST, host);
        async move { request.send().await.unwrap().status().as_u16() }
    };

    assert_eq!(status(&address.to_string()).await, 200);
    assert_eq!(status("evil.example").await, 403);
}

#[tokio::test]
async fn saving_the_file_changes_the_served_picture() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("scene.json");
    std::fs::write(&file, scene("#ff0000")).unwrap();
    let address = start(Some(&file)).await;

    let state = wait_for(address, 1).await;
    assert_eq!(state["error"], Value::Null);
    assert_eq!(state["has_frame"], true);
    assert_eq!(
        (&state["width"], &state["height"]),
        (&json!(160), &json!(90))
    );
    let red = frame(address).await;
    assert!(red.starts_with(b"\x89PNG"));

    std::fs::write(&file, scene("#0000ff")).unwrap();
    wait_for(address, 2).await;
    assert_ne!(frame(address).await, red);
}

#[tokio::test]
async fn the_websocket_announces_changes_and_refuses_foreign_origins() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("scene.json");
    std::fs::write(&file, scene("#ff0000")).unwrap();
    let address = start(Some(&file)).await;
    wait_for(address, 1).await;
    let url = format!("ws://{address}/ws");

    let (mut socket, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
    let mut next = async || {
        let message = tokio::time::timeout(PATIENCE, socket.next())
            .await
            .expect("a message")
            .unwrap()
            .unwrap();
        serde_json::from_str::<Value>(message.to_text().unwrap()).unwrap()
    };
    let first = next().await;
    assert_eq!(
        (&first["type"], &first["revision"]),
        (&json!("scene"), &json!(1))
    );
    std::fs::write(&file, scene("#0000ff")).unwrap();
    let second = next().await;
    assert_eq!(
        (&second["type"], &second["revision"]),
        (&json!("scene"), &json!(2))
    );

    let mut foreign = url.into_client_request().unwrap();
    foreign
        .headers_mut()
        .insert("origin", "http://evil.example".parse().unwrap());
    match tokio_tungstenite::connect_async(foreign).await {
        Err(SocketError::Http(response)) => assert_eq!(response.status(), 403),
        other => panic!("a foreign origin was not refused: {other:?}"),
    }
}

#[tokio::test]
async fn the_page_shows_errors_as_text() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("scene.json");
    std::fs::write(&file, scene("#ff0000")).unwrap();
    let address = start(Some(&file)).await;

    let page = get(address, "/").await.text().await.unwrap();

    assert!(page.contains("/api/scene/frame.png"), "not the scene page");
    assert!(page.contains("textContent"));
    assert!(!page.contains("innerHTML"));
    // A restarted studio may have no picture: the page must not leave the old one up.
    assert!(page.contains("frame.hidden = !scene.has_frame;"));
}

/// Start a studio on `text` and wait for its first picture.
async fn studio_of(dir: &tempfile::TempDir, text: &str) -> SocketAddr {
    let file = dir.path().join("scene.json");
    std::fs::write(&file, text).unwrap();
    let address = start(Some(&file)).await;
    wait_for(address, 1).await;
    address
}

/// The path-traced view, and the backend that drew it.
async fn traced(address: SocketAddr, query: &str) -> (Vec<u8>, String) {
    let response = get(address, &format!("/api/scene/path.png{query}")).await;
    let status = response.status();
    if status != 200 {
        panic!("{status}: {}", response.text().await.unwrap());
    }
    assert_eq!(response.headers()["content-type"], "image/png");
    assert_eq!(response.headers()["cache-control"], "no-store");
    let backend = response.headers()["x-render-backend"]
        .to_str()
        .unwrap()
        .to_string();
    (response.bytes().await.unwrap().to_vec(), backend)
}

#[tokio::test]
async fn the_path_view_is_path_traced_and_follows_saves() {
    let dir = tempfile::tempdir().unwrap();
    let address = studio_of(&dir, &scene("#ff0000")).await;

    let (red, backend) = traced(address, "?backend=cpu&spp=4").await;

    assert_eq!(backend, "cpu");
    let picture = image::load_from_memory(&red).unwrap();
    assert_eq!((picture.width(), picture.height()), (160, 90));
    assert_ne!(red, frame(address).await, "that is the preview");

    std::fs::write(dir.path().join("scene.json"), scene("#0000ff")).unwrap();
    wait_for(address, 2).await;
    assert_ne!(traced(address, "?backend=cpu&spp=4").await.0, red);
}

#[tokio::test]
async fn the_path_view_picks_a_backend_when_none_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let address = studio_of(&dir, &scene("#ff0000")).await;

    let (png, backend) = traced(address, "?spp=2").await;

    assert!(png.starts_with(b"\x89PNG"));
    assert!(["cpu", "gpu-bvh", "metal-rt"].contains(&backend.as_str()));
}

#[tokio::test]
async fn the_path_view_says_why_it_cannot_draw() {
    let dir = tempfile::tempdir().unwrap();
    let translucent = json!({
        "viewport": { "width": 160, "height": 90 },
        "nodes": [ { "id": "pane", "shape": { "type": "box", "size": [1.0, 1.0, 1.0] },
                     "material": { "color": "rgba(255, 0, 0, 0.5)" } } ]
    })
    .to_string();
    let address = studio_of(&dir, &translucent).await;
    assert!(
        frame(address).await.starts_with(b"\x89PNG"),
        "the preview draws it"
    );
    let refused = |query: &'static str| async move {
        let response = get(address, &format!("/api/scene/path.png{query}")).await;
        let status = response.status().as_u16();
        let body: Value = response.json().await.unwrap();
        (status, body["error"].as_str().unwrap().to_string())
    };

    let (status, why) = refused("?backend=cpu").await;
    assert_eq!(status, 422, "{why}");
    assert!(why.contains("pane") && why.contains("translucent"), "{why}");
    for (query, word) in [
        ("?backend=raytrace", "backend"),
        ("?spp=0", "spp"),
        ("?spp=100000", "spp"),
    ] {
        let (status, why) = refused(query).await;
        assert_eq!(status, 400, "{query}: {why}");
        assert!(why.contains(word), "{query}: {why}");
    }
}

#[tokio::test]
async fn the_scene_page_offers_the_path_view() {
    let dir = tempfile::tempdir().unwrap();
    let address = studio_of(&dir, &scene("#ff0000")).await;

    let page = get(address, "/").await.text().await.unwrap();

    assert!(page.contains("/api/scene/path.png"));
    assert!(!page.contains("innerHTML"));
}

#[tokio::test]
async fn another_site_cannot_ask_for_the_path_view() {
    let dir = tempfile::tempdir().unwrap();
    let address = studio_of(&dir, &scene("#ff0000")).await;

    // A browser says where a request for a picture comes from, although it sends no Origin.
    for (site, status) in [
        ("cross-site", 403),
        ("same-site", 403),
        ("same-origin", 200),
        ("none", 200),
    ] {
        let response = reqwest::Client::new()
            .get(format!(
                "http://{address}/api/scene/path.png?backend=cpu&spp=1"
            ))
            .header("sec-fetch-site", site)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status, "{site}");
    }
}
