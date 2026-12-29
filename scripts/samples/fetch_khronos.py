#!/usr/bin/env python3
"""Fetch official Khronos glTF sample models for the 3D importer.

The models are not part of this repository. They are downloaded from a pinned commit of
KhronosGroup/glTF-Sample-Assets, checked against a SHA-256 of every file, and written as
self-contained files that `rust-motion scene3d render` reads:

    python3 scripts/samples/fetch_khronos.py            # into target/khronos-samples
    python3 scripts/samples/fetch_khronos.py --out DIR

Each model keeps its own license, printed after the download. DamagedHelmet includes
CC-BY-NC-4.0 work: it may not be used commercially.
"""

import argparse
import base64
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

COMMIT = "6927e3f720516e33929f0361d564a2c075f4b3d2"
BASE = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/{COMMIT}/Models"

# Models distributed as binary glTF: (name, license, SHA-256 of <name>.glb).
BINARY = [
    ("AnimatedMorphCube", "CC0-1.0",
     "214ee56160a50dbf22543a1d66dbf860986e87f0efac3d89feac1359d0e6aeab"),
    ("CesiumMan", "CC-BY-4.0 (Cesium); the Cesium logo is a trademark",
     "b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9"),
    ("DamagedHelmet", "CC-BY-4.0 and CC-BY-NC-4.0",
     "a1e3b04de97b11de564ce6e53b95f02954a297f0008183ac63a4f5974f6b32d8"),
    ("EmissiveStrengthTest", "CC-BY-4.0 (Ed Mackey)",
     "074898ec4c3636230faffe0cacac7403c3f6135db61f943da28ffaa88ca2a39f"),
    ("Fox", "CC0-1.0 (model), CC-BY-4.0 (rig and conversion)",
     "d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7"),
    ("LightsPunctualLamp", "CC-BY-4.0 (DGG)",
     "b9a95cd0e17dea5284117e54807b49b746960038457a31a0011b9344acc11104"),
    ("NormalTangentMirrorTest", "CC-BY-4.0 (Ed Mackey)",
     "31ce5f3c873fc55531a17ccacf001e3d1d482a508695aa826fa79cc196e0ce78"),
    ("NormalTangentTest", "CC0-1.0",
     "5ac0932355ae1ea05a7485eeddcc3f1fbe56c678e00b519075feced80e9e9d6a"),
    ("TransmissionTest", "CC0-1.0",
     "dd9732dae5517f8605ad4324d78b077b969c3e8357c056280d0a4e4b67797d15"),
    ("UnlitTest", "CC-BY-4.0 (Ed Mackey)",
     "e07b68c6fd9fbf73d372c610a681b89d6b013bdd1a506e46a411df82210a2481"),
]

# TextureTransformTest has no binary form: its files are embedded into one .gltf.
EMBEDDED_NAME = "TextureTransformTest"
EMBEDDED_LICENSE = "CC0-1.0"
EMBEDDED_FILES = {
    "TextureTransformTest.gltf":
        "c22c8c6c96c0ea4bcbb9b47ea245a093c5ef59acc5fd425effa4c00da4cdf164",
    "TextureTransformTest.bin":
        "d0cdd23f2fa0996a0db99d4932fb9912a51a34e27c8bf832d072dc856ee9a7af",
    "Arrow.png": "5df5b251fed0ac306cf859a30b59a4953d152483a4bed2b84e5bba1c667a1e64",
    "Correct.png": "3a14b12635ebbcee3ea427fbdb4d20da73e4740ec7a51683d700a2d6b4b7861a",
    "Error.png": "8d1032ef535a5c379bf78f9f565d3180ee3fc2d1cfef6892dee6e567728b619c",
    "NotSupported.png": "1fbdeca7e5c105d677a39578e4bab82b89c8aa9f406ee681ede05635ea0f8c74",
    "UV.png": "ac37ff52fe06a4c8c35ad4e1e7e8da039dfa8afc9b629d40a44ca8b8cfe9d03d",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str, expected: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "rust-motion-samples"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if digest(data) != expected:
        raise SystemExit(f"{url}: SHA-256 is {digest(data)}, expected {expected}")
    return data


def fetch_binary(name: str, expected: str, out: Path) -> None:
    target = out / f"{name}.glb"
    if target.exists() and digest(target.read_bytes()) == expected:
        return
    target.write_bytes(download(f"{BASE}/{name}/glTF-Binary/{name}.glb", expected))


def embed_uri(files: dict[str, bytes], uri: str) -> str:
    kind = "image/png" if uri.endswith(".png") else "application/octet-stream"
    return f"data:{kind};base64,{base64.b64encode(files[uri]).decode()}"


def fetch_embedded(out: Path) -> None:
    files = {
        file: download(f"{BASE}/{EMBEDDED_NAME}/glTF/{file}", expected)
        for file, expected in EMBEDDED_FILES.items()
    }
    document = json.loads(files[f"{EMBEDDED_NAME}.gltf"])
    for entry in document.get("buffers", []) + document.get("images", []):
        entry["uri"] = embed_uri(files, entry["uri"])
    (out / f"{EMBEDDED_NAME}.gltf").write_text(json.dumps(document))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("target/khronos-samples"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, _license, expected in BINARY:
        fetch_binary(name, expected, out)
    fetch_embedded(out)
    licenses = [(name, license) for name, license, _ in BINARY]
    licenses.append((EMBEDDED_NAME, EMBEDDED_LICENSE))
    print(f"{len(licenses)} models in {out}")
    for name, license in sorted(licenses):
        print(f"  {name}: {license}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
