"""Validate persistent outputs and optional observed-only comparison."""

import argparse
from pathlib import Path

import numpy as np

from outframe.scene import read_scene
from outframe.splats import read_splats

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
parser.add_argument("--baseline", type=Path)
parser.add_argument("--initialized", type=Path,
                    help="Compare an optimized scene to the same initialized geometry")
args = parser.parse_args()
scene = args.scene
manifest = read_scene(scene)
assert manifest["quality"] == "reconstructed"
assert manifest["scale"] == "relative"
assert manifest["model"]["id"] == "depth-anything/DA3-SMALL"
cameras = manifest["cameras"]
assert len(cameras) >= 2
centers = np.array([item["center"] for item in cameras])
assert np.ptp(centers, axis=0).max() > 0
for item in cameras:
    pose = np.array(item["world_to_camera"])
    rotation = pose[:, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
    np.testing.assert_allclose(-rotation.T @ pose[:, 3], item["center"], atol=1e-6)
splats = read_splats(scene / "observed.gaussian.ply")
assert len(splats.xyz) == manifest["metrics"]["gaussians"] > 0
assert (np.exp(splats.log_scale) > 0).all()
np.testing.assert_allclose(np.linalg.norm(splats.quat, axis=1), 1., atol=1e-4)
with np.load(scene / "occupancy.npz", allow_pickle=False) as data:
    state = data["state"]
    surface = data["observed_surface_count"] > 0
    free = data["observed_free_count"] > 0
    inferred = data["inferred"] != 0
    assert not ((surface | free) & inferred).any()
    assert (state == 0).any()
    assert (state[surface] == 2).all()
    assert np.count_nonzero(state == 3) == np.count_nonzero(inferred)
    np.testing.assert_array_equal(state.ravel(), np.fromfile(scene / "occupancy.bin", dtype=np.uint8))
if args.baseline:
    for name in ("observed.ply", "observed.gaussian.ply"):
        assert (scene / name).read_bytes() == (args.baseline / name).read_bytes()
    with np.load(scene / "occupancy.npz", allow_pickle=False) as a, np.load(
        args.baseline / "occupancy.npz", allow_pickle=False
    ) as b:
        for name in ("observed_surface_count", "observed_free_count"):
            np.testing.assert_array_equal(a[name], b[name])
if args.initialized:
    initial = read_scene(args.initialized)
    assert manifest["gaussian_fit"] == "optimized" and initial["gaussian_fit"] == "initialized"
    original = read_splats(args.initialized / "observed.gaussian.ply")
    np.testing.assert_array_equal(splats.xyz, original.xyz)
    np.testing.assert_array_equal(splats.quat, original.quat)
    assert any(not np.array_equal(getattr(splats, field), getattr(original, field))
               for field in ("dc", "opacity_logit", "log_scale"))
    assert manifest["cameras"] == initial["cameras"]
    assert manifest["grid"] == initial["grid"]
    for name in ("observed.ply", "occupancy.bin", "point-support.bin", "inferred.glb"):
        if name in manifest["artifacts"] or name in initial["artifacts"]:
            assert (scene / name).read_bytes() == (args.initialized / name).read_bytes()
    for archive in ("occupancy.npz", "observations.npz"):
        with np.load(scene / archive, allow_pickle=False) as a, np.load(
            args.initialized / archive, allow_pickle=False
        ) as b:
            assert set(a.files) == set(b.files)
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name])
    print("Optimization changed rendering parameters; centers, cameras and evidence are identical")
print(f"{len(cameras)} estimated cameras, {len(splats.xyz)} Gaussians, {inferred.sum()} inferred voxels")
