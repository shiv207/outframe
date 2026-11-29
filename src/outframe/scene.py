"""Scene manifest and portable geometry exports."""

import json
import struct
from pathlib import Path

import numpy as np

ARTIFACT_TYPES = {
    "source.mp4": "video/mp4",
    "observed.ply": "application/octet-stream",
    "observed.gaussian.ply": "application/octet-stream",
    "observations.npz": "application/octet-stream",
    "occupancy.npz": "application/octet-stream",
    "occupancy.bin": "application/octet-stream",
    "point-support.bin": "application/octet-stream",
    "inferred.glb": "model/gltf-binary",
}


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_scene(path: Path) -> dict:
    file = path / "scene.json" if path.is_dir() else path
    manifest = json.loads(file.read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("artifacts"), dict):
        raise ValueError("Unsupported Outframe scene manifest")
    return manifest


def write_mesh(path: Path, xyz: np.ndarray, triangles: np.ndarray) -> None:
    positions = xyz.astype("<f4").tobytes()
    indices = triangles.astype("<u4").tobytes()
    binary = positions + indices
    data = {
        "asset": {"version": "2.0", "generator": "Outframe"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [.85, .43, .12, 1.], "metallicFactor": 0,
        }}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(positions), "target": 34962},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(xyz), "type": "VEC3",
             "min": xyz.min(axis=0).tolist(), "max": xyz.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": triangles.size, "type": "SCALAR"},
        ],
    }
    metadata = json.dumps(data, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 4)
    total = 12 + 8 + len(metadata) + 8 + len(binary)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, total))
        stream.write(struct.pack("<I4s", len(metadata), b"JSON"))
        stream.write(metadata)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
