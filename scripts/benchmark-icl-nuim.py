"""Prepare and score the fixed clean ICL-NUIM living-room kt0 split."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from outframe.evaluation import DEPTH_ALPHA_THRESHOLD, evaluate
from outframe.fusion import valid_depth
from outframe.geometry import Camera, Geometry, project, rescale_intrinsics, unproject
from outframe.ingestion import decode
from outframe.pipeline import Settings, reconstruct
from outframe.scene import read_scene, write_json
from outframe.spatial import Grid, integrate

DATASET = "ICL-NUIM living room kt0, clean RGB-D (CC BY 3.0)"
SOURCE = "https://www.doc.ic.ac.uk/~ahanda"
ARCHIVE = "living_room_traj0_frei_png.tar.gz"
POSES = "livingRoom0.gt.freiburg"
PINS = {
    ARCHIVE: (f"{SOURCE}/{ARCHIVE}", "4eca8c2e9f77c1bd7436c746d22ea6144b8c01fe9bc29a84e734186823f1f1ad"),
    POSES: (f"{SOURCE}/VaFRIC/{POSES}", "658bfae1e3118c9f97ad7c99721649e3de65b16e209c1f5271dbc2a84cb67d61"),
}
INPUT_IDS = (431, 461, 491, 521, 551, 581, 611, 641)
HELD_OUT_IDS = (476, 536, 596, 671)
# Sample the wider trajectory outside the reconstruction interval for completion only.
COMPLETION_IDS = tuple(idx for idx in range(30, 1508, 60) if not INPUT_IDS[0] <= idx <= INPUT_IDS[-1])
FPS = 5
SIZE = (640, 480)
K = np.array([[481.2, 0., 319.5], [0., 480., 239.5], [0., 0., 1.]])
# ICL's native cameras have Y up. Reflect the camera and world Y axes together.
FLIP_Y = np.diag([1., -1., 1.])


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in PINS.items():
        path = directory / name
        if path.exists():
            if digest(path) != sha:
                raise ValueError(f"SHA-256 mismatch: {path}")
            continue
        with TemporaryDirectory(dir=directory) as temporary:
            download = Path(temporary) / name
            subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", str(download), url], check=True)
            if digest(download) != sha:
                raise ValueError(f"SHA-256 mismatch: {url}")
            download.replace(path)


def read_images(root: Path, keys: set[tuple[str, int]]) -> dict[tuple[str, int], np.ndarray]:
    members = {f"{kind}/{idx}.png": (kind, idx) for kind, idx in keys}
    images = {}
    with tarfile.open(root / "reference" / ARCHIVE, "r|gz") as archive:
        for member in archive:
            if member.name not in members:
                continue
            if not member.isfile():
                raise ValueError(f"Unexpected archive member: {member.name}")
            key = members.pop(member.name)
            image = cv2.imdecode(np.frombuffer(archive.extractfile(member).read(), dtype=np.uint8),
                                 cv2.IMREAD_UNCHANGED)
            expected = ((*SIZE[::-1], 3), np.uint8) if key[0] == "rgb" else (SIZE[::-1], np.uint16)
            if image is None or (image.shape, image.dtype) != expected:
                raise ValueError(f"Unexpected image format: {member.name}")
            images[key] = image
            if not members:
                break
    if members:
        raise ValueError(f"Reference images missing: {', '.join(sorted(members))}")
    return images


def timestamp(idx: int) -> float:
    return (idx - INPUT_IDS[0]) / ((INPUT_IDS[1] - INPUT_IDS[0]) * FPS)


def prepare(root: Path) -> None:
    ids = INPUT_IDS + HELD_OUT_IDS + COMPLETION_IDS
    if len(set(ids)) != len(ids):
        raise ValueError("The benchmark split has overlapping IDs")
    fetch(root / "reference")
    images = read_images(root, {("rgb", idx) for idx in INPUT_IDS})
    video = root / "inputs.mp4"
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary)
        for frame, idx in enumerate(INPUT_IDS):
            if not cv2.imwrite(str(staging / f"{frame:02d}.png"), images["rgb", idx]):
                raise OSError(f"Could not write frame {idx}")
        output = staging / video.name
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-framerate", str(FPS), "-i", str(staging / "%02d.png"),
            "-c:v", "libx264rgb", "-crf", "0", "-threads", "1", "-pix_fmt", "rgb24", str(output),
        ], check=True)
        _, decoded = decode(output)
        for frame, idx in zip(decoded, INPUT_IDS, strict=True):
            if frame.timestamp != timestamp(idx) or not np.array_equal(frame.rgb, images["rgb", idx][..., ::-1]):
                raise ValueError(f"Decoded video diverged from input RGB frame {idx}")
        output.replace(video)
    write_json(root / "split.json", {
        "dataset": DATASET,
        "inputs": [{"id": idx, "timestamp": timestamp(idx)} for idx in INPUT_IDS],
        "held_out": [{"id": idx, "timestamp": timestamp(idx)} for idx in HELD_OUT_IDS],
        "completion_only_ids": COMPLETION_IDS,
        "video_sha256": digest(video),
    })


def reference_cameras(root: Path, ids: tuple[int, ...]) -> dict[int, Camera]:
    rows = np.loadtxt(root / "reference" / POSES)
    result = {}
    for idx in ids:
        row, = rows[rows[:, 0] == idx]
        r = FLIP_Y @ Rotation.from_quat(row[4:]).as_matrix().T @ FLIP_Y
        result[idx] = Camera(K, np.column_stack((r, -r @ FLIP_Y @ row[1:4])))
    return result


def depth_points(camera: Camera, depth: np.ndarray) -> np.ndarray:
    # Sample every second pixel on each axis, with a fixed phase.
    y, x = np.nonzero(depth[::2, ::2] > 0)
    return unproject(camera, np.column_stack((2 * x, 2 * y)), depth[2 * y, 2 * x])


def reference_reprojection(cameras: dict[int, Camera], images: dict) -> list[dict]:
    stats = []
    for a, b in zip(INPUT_IDS, INPUT_IDS[1:]):
        points = depth_points(cameras[a], images["depth", a] / 5000.)
        pixels, z = project(cameras[b], points)
        u, v = np.rint(pixels).astype(int).T
        in_frame = (z > 0) & (u >= 0) & (u < SIZE[0]) & (v >= 0) & (v < SIZE[1])
        target = images["depth", b][v[in_frame], u[in_frame]] / 5000.
        valid = target > 0
        residual = abs(z[in_frame][valid] - target[valid])
        median = float(np.median(residual)) if len(residual) else np.inf
        if len(residual) < 1000 or median > .01:
            raise ValueError(f"Independent input-depth reprojection failed for {a} -> {b}: {median} m")
        stats.append({"source": a, "target": b, "samples": len(residual), "median_absolute_m": median})
    return stats


def similarity(reference: list[Camera], estimated: list[Camera]) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit scene = scale * rotation @ reference + translation using input cameras."""
    # Average paired orientation relations before fitting scale to camera centers.
    rotation = Rotation.from_matrix([
        e.w2c[:, :3].T @ r.w2c[:, :3] for r, e in zip(reference, estimated, strict=True)
    ]).mean().as_matrix()
    source = np.stack([camera.center for camera in reference]) @ rotation.T
    target = np.stack([camera.center for camera in estimated])
    source_centered = source - source.mean(axis=0)
    variance = np.square(source_centered).sum()
    if variance <= 1e-12:
        raise ValueError("Input references have no usable metric camera baseline")
    scale = float((source_centered * (target - target.mean(axis=0))).sum() / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Input cameras do not support a positive scene scale: {scale:.6g}")
    return scale, rotation, target.mean(axis=0) - scale * source.mean(axis=0)


def aligned_camera(camera: Camera, scale: float, rotation: np.ndarray, translation: np.ndarray) -> Camera:
    r = camera.w2c[:, :3] @ rotation.T
    return Camera(camera.k, np.column_stack((r, scale * camera.w2c[:, 3] - r @ translation)))


def align(root: Path, run: Path, manifest: dict) -> None:
    output = run / "alignment.json"
    if output.exists():
        raise ValueError(f"Alignment already frozen in {output}")
    if manifest["keyframes"] != [timestamp(idx) for idx in INPUT_IDS]:
        raise ValueError("Reconstruction did not use the full pinned input split")
    split = json.loads((root / "split.json").read_text())
    if [frame["id"] for frame in split["inputs"]] != list(INPUT_IDS):
        raise ValueError("Prepared video uses a different input split")
    with np.load(run / "initialized" / "observations.npz", allow_pickle=False) as observations:
        if split["video_sha256"] != digest(root / "inputs.mp4"):
            raise ValueError("Input video disagrees with the prepared split")
        if split["video_sha256"] not in observations["signature"].item():
            raise ValueError("Scene observations were generated from a different video")
    cameras = reference_cameras(root, INPUT_IDS)
    reference = list(cameras.values())
    estimated = [
        Camera(np.asarray(item["intrinsics"]), np.asarray(item["world_to_camera"]))
        for item in manifest["cameras"]
    ]
    scale, rotation, translation = similarity(reference, estimated)
    aligned = [aligned_camera(camera, scale, rotation, translation) for camera in reference]
    errors = np.stack([a.center - e.center for a, e in zip(aligned, estimated, strict=True)])
    angles = Rotation.from_matrix([
        a.w2c[:, :3] @ e.w2c[:, :3].T for a, e in zip(aligned, estimated, strict=True)
    ]).magnitude()
    stats = reference_reprojection(cameras, read_images(root, {("depth", idx) for idx in INPUT_IDS}))
    write_json(output, {
        "input_ids": INPUT_IDS,
        "initialized_manifest_sha256": digest(run / "initialized" / "scene.json"),
        "scene_units_per_meter": scale,
        "reference_to_scene_rotation": rotation.tolist(),
        "reference_to_scene_translation": translation.tolist(),
        "input_center_rmse_m": float(np.sqrt(np.square(errors).sum(axis=1).mean()) / scale),
        "input_orientation_mean_degrees": float(np.rad2deg(angles).mean()),
        "input_reference_reprojection": stats,
    })


def reference_voxels(grid: Grid, cameras: list[Camera], depths: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    endpoints = [depth_points(camera, depth) for camera, depth in zip(cameras, depths, strict=True)]
    if any(not len(points) for points in endpoints):
        raise ValueError("Every reference view must contain valid depth")
    bounds = np.concatenate((*endpoints, [camera.center for camera in cameras]))
    low = np.minimum(grid.index(bounds.min(axis=0)) - 1, 0)
    high = np.maximum(grid.index(bounds.max(axis=0)) + 2, grid.shape)
    expanded = Grid(grid.origin + low * grid.cell, grid.cell, tuple(high - low))
    for camera, points in zip(cameras, endpoints, strict=True):
        integrate(expanded, camera.center, points)
    crop = tuple(slice(int(-offset), int(size - offset)) for offset, size in zip(low, grid.shape))
    occupied = expanded.surface[crop] > 0
    return occupied, (expanded.free[crop] > 0) & ~occupied


def score(root: Path, run: Path, manifest: dict) -> None:
    started = perf_counter()
    transform = json.loads((run / "alignment.json").read_text())
    if (transform["input_ids"] != list(INPUT_IDS)
            or transform["initialized_manifest_sha256"] != digest(run / "initialized" / "scene.json")):
        raise ValueError("Alignment is for a different initialized scene")
    for variant, overrides in (("observed", {"completion": "none"}),
                               ("optimized", {"optimization_steps": 40})):
        other = read_scene(run / variant)
        if any(other[key] != manifest[key] for key in ("cameras", "grid", "keyframes", "model")):
            raise ValueError(f"{variant} was generated with different reconstruction geometry")
        if other["settings"] != {**manifest["settings"], **overrides}:
            raise ValueError(f"Unexpected settings for {variant}")
        if digest(run / variant / "observations.npz") != digest(run / "initialized" / "observations.npz"):
            raise ValueError(f"{variant} did not use the same cached input observations")
    scale = transform["scene_units_per_meter"]
    rotation = np.asarray(transform["reference_to_scene_rotation"])
    translation = np.asarray(transform["reference_to_scene_translation"])
    geometry_ids = HELD_OUT_IDS + COMPLETION_IDS
    cameras = {
        idx: aligned_camera(camera, scale, rotation, translation)
        for idx, camera in reference_cameras(root, INPUT_IDS + geometry_ids).items()
    }
    images = read_images(root, {("depth", idx) for idx in cameras} | {("rgb", idx) for idx in HELD_OUT_IDS})
    depths = {idx: images["depth", idx] * (scale / 5000.) for idx in cameras}
    metadata = manifest["grid"]
    grid = Grid(np.asarray(metadata["origin"]), metadata["cell"], tuple(metadata["shape"]))
    input_surface, input_free = reference_voxels(grid, [cameras[i] for i in INPUT_IDS],
                                                [depths[i] for i in INPUT_IDS])
    held_surface, held_free = reference_voxels(grid, [cameras[i] for i in geometry_ids],
                                              [depths[i] for i in geometry_ids])
    valid = (held_surface | held_free) & ~(input_surface | input_free)
    reference_free = (input_free | held_free) & ~(input_surface | held_surface)
    references = run / "references"
    references.mkdir(exist_ok=True)
    np.savez_compressed(references / "hidden.npz", occupied=held_surface, valid=valid,
                        origin=grid.origin, cell=grid.cell)
    for idx in HELD_OUT_IDS:
        camera = cameras[idx]
        np.savez_compressed(
            references / f"{idx}.npz", rgb=images["rgb", idx][..., ::-1],
            depth=depths[idx].astype(np.float32), valid=depths[idx] > 0,
            intrinsics=camera.k, world_to_camera=camera.w2c, timestamp=timestamp(idx),
        )
    config = run / "evaluation.toml"
    paths = [f"references/{idx}.npz" for idx in HELD_OUT_IDS]
    sections = [f"dataset = {json.dumps(DATASET)}"]
    for name in ("observed", "initialized", "optimized"):
        sections.append(f'[[scenes]]\nname = "{name}"\npath = "{name}"\n'
                        'occupancy_reference = "references/hidden.npz"')
        if name != "observed":
            sections[-1] += f'\nnovel_views = {json.dumps(paths)}\nrender_directory = "renders/{name}"'
    config.write_text("\n\n".join(sections) + "\n")
    prepared = perf_counter()
    report = evaluate(config)
    evaluated = perf_counter()
    report["alignment_sha256"] = digest(run / "alignment.json")
    report["held_out_ids"] = HELD_OUT_IDS
    report["common_depth"] = compare_renders(run, scale)
    report["hidden_reference"] = {
        "geometry_view_ids": geometry_ids,
        "cell_m": grid.cell / scale,
        "valid_voxels": int(valid.sum()),
        "occupied_voxels": int((held_surface & valid).sum()),
    }
    for scene in report["scenes"]:
        with np.load(run / scene["name"] / "occupancy.npz", allow_pickle=False) as occupancy:
            seen = (occupancy["observed_surface_count"] > 0) | (occupancy["observed_free_count"] > 0)
            inferred = occupancy["inferred"] > 0
        mask = valid & ~seen
        scene["hidden_voxels"] = {
            "valid": int(mask.sum()),
            "true_positive": int((mask & inferred & held_surface).sum()),
            "false_positive": int((mask & inferred & ~held_surface).sum()),
            "false_negative": int((mask & ~inferred & held_surface).sum()),
            "unknown": int((mask & ~inferred).sum()),
            "inferred_outside_hidden_reference": int((inferred & ~valid).sum()),
            "inferred_conflicts_with_reference_free": int((inferred & reference_free).sum()),
            "reference_hidden_with_model_evidence": int((valid & seen).sum()),
        }
    report["evaluation_seconds"] = {"prepare_references": prepared - started,
                                    "score_and_save_renders": evaluated - prepared,
                                    "compare_and_summarize": perf_counter() - evaluated}
    write_json(run / "metrics.json", report)


def compare_renders(run: Path, scale: float) -> list[dict]:
    scores = []
    for index, idx in enumerate(HELD_OUT_IDS):
        with np.load(run / "references" / f"{idx}.npz", allow_pickle=False) as reference:
            rgb, depth, valid = reference["rgb"], reference["depth"], reference["valid"]
        panels = [rgb]
        renders = {}
        mask = valid.copy()
        for variant in ("initialized", "optimized"):
            with np.load(run / "renders" / variant / f"{index:03d}.npz", allow_pickle=False) as rendered:
                panels.append(np.rint(rendered["rgb"].clip(0, 1) * 255).astype(np.uint8))
                renders[variant] = rendered["depth"]
                mask &= rendered["alpha"] >= DEPTH_ALPHA_THRESHOLD
        scores.append({
            "id": idx, "valid_pixels": int(valid.sum()), "common_supported_pixels": int(mask.sum()),
            **{f"{name}_rmse_m": float(np.sqrt(np.square(values[mask] - depth[mask]).mean()) / scale)
               if mask.any() else None for name, values in renders.items()},
        })
        labeled = []
        for title, panel in zip(("Reference", "Initialized", "40-step fit"), panels, strict=True):
            image = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
            image = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
            cv2.putText(image, f"{idx} | {title}", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .65,
                        (240, 240, 240), 1, cv2.LINE_AA)
            labeled.append(image)
        if not cv2.imwrite(str(run / "renders" / f"comparison-{idx}.png"), np.hstack(labeled)):
            raise OSError(f"Could not save comparison for frame {idx}")
    return scores


def load_input_geometry(scene: Path, input_hash: str) -> tuple[Geometry, dict]:
    manifest = read_scene(scene)
    if (manifest["quality"] != "reconstructed" or manifest["gaussian_fit"] != "initialized"
            or manifest["keyframes"] != [timestamp(i) for i in INPUT_IDS]):
        raise ValueError(f"Expected initialized geometry from the pinned input split in {scene}")
    with np.load(scene / "observations.npz", allow_pickle=False) as data:
        if input_hash not in data["signature"].item():
            raise ValueError(f"Observation cache disagrees with the pinned clip in {scene}")
        cameras = tuple(Camera(k, p) for k, p in zip(data["k"], data["w2c"], strict=True))
        model = manifest["model"]
        return Geometry(data["depth"], data["confidence"], data["rgb"], cameras,
                        model["id"], model["revision"]), manifest


def depth_alignment(geometry: Geometry, references: dict[int, Camera], depths: dict[int, np.ndarray]) -> dict:
    """Align cameras without using center displacement to determine scale."""
    _, height, width = geometry.depth.shape
    scales = []
    for i, (prediction, mask) in enumerate(zip(geometry.depth, valid_depth(geometry), strict=True)):
        target = cv2.resize(depths[INPUT_IDS[i]], (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        valid = mask & (target > 0)
        if not valid.any():
            raise ValueError("An input view has no valid depth to calibrate scale")
        scales.append(float(np.median(prediction[valid] / target[valid])))
    scale = float(np.median(scales))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Input depths do not support a positive scale")
    reference = list(references.values())
    rotation = Rotation.from_matrix([
        e.w2c[:, :3].T @ r.w2c[:, :3] for r, e in zip(reference, geometry.cameras, strict=True)
    ]).mean().as_matrix()
    source = np.stack([camera.center for camera in reference])
    target = np.stack([camera.center for camera in geometry.cameras])
    translation = target.mean(axis=0) - scale * rotation @ source.mean(axis=0)
    residual = (scale * source @ rotation.T + translation - target) / scale
    return {
        "input_scale_by_view": scales, "scale": scale, "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        "input_center_rmse_m": float(np.sqrt(np.square(residual).sum() / len(source))),
        "input_orientation_mean_deg": float(np.rad2deg(Rotation.from_matrix([
            c.w2c[:, :3] @ rotation @ r.w2c[:, :3].T
            for r, c in zip(reference, geometry.cameras, strict=True)
        ]).magnitude()).mean()),
    }


def transform_camera(camera: Camera, alignment: dict) -> Camera:
    return aligned_camera(camera, alignment["scale"], np.asarray(alignment["rotation"]),
                          np.asarray(alignment["translation"]))


def camera_comparison(root: Path, run: Path, candidate: Path | None) -> None:
    run.mkdir(parents=True)
    source = root / "inputs.mp4"
    input_hash = digest(source)
    if input_hash != json.loads((root / "split.json").read_text())["video_sha256"]:
        raise ValueError("Prepared video hash does not match the pinned split")
    baseline = root / "run" / "initialized"
    geometry, manifest = load_input_geometry(baseline, input_hash)
    inputs = reference_cameras(root, INPUT_IDS)
    input_depth = {idx: z / 5000. for (_, idx), z in
                   read_images(root, {("depth", i) for i in INPUT_IDS}).items()}
    first = depth_alignment(geometry, inputs, input_depth)
    if candidate is None:
        alternative = run / "reference-camera"
        cameras = tuple(transform_camera(camera, first) for camera in inputs.values())
        size = tuple(geometry.rgb.shape[2:0:-1])
        cameras = tuple(Camera(rescale_intrinsics(c.k, SIZE, size), c.w2c) for c in cameras)
        reference_geometry = replace(geometry, cameras=cameras)
        settings = Settings(**manifest["settings"])
        def reference_observations(path, *_args):
            # Use a distinct signature so regular reconstruction cannot load this as DA3 geometry.
            np.savez_compressed(path, signature="reference-camera-control",
                                depth=geometry.depth, confidence=geometry.confidence, rgb=geometry.rgb,
                                k=np.stack([c.k for c in cameras]), w2c=np.stack([c.w2c for c in cameras]))
            return reference_geometry

        with patch("outframe.pipeline._geometry", side_effect=reference_observations):
            control = reconstruct(source, alternative, settings, progress=print)
        control["warnings"] = ["Benchmark control uses reference input cameras and DA3 predicted optical depth."]
        control["camera_source"] = "ICL-NUIM input references"
        write_json(alternative / "scene.json", control)
        variants = ("baseline", "reference-camera")
        labels = ("DA3 cameras", "Reference input cameras")
        second = first
    else:
        alternative = candidate
        prototype, candidate_manifest = load_input_geometry(alternative, input_hash)
        if any(candidate_manifest[key] != manifest[key] for key in ("settings", "model")):
            raise ValueError("Use matching model and reconstruction settings for the selection prototype")
        variants = ("baseline", "candidate")
        labels = ("Baseline", "Candidate")
        second = depth_alignment(prototype, inputs, input_depth)
    pairs = list(zip(variants, (baseline, alternative), (first, second), strict=True))
    write_json(run / "alignment.json", {
        "input_ids": INPUT_IDS, "video_sha256": input_hash,
        "render_near_m": .05,
        "variants": {name: {**alignment, "scene_sha256": digest(path / "scene.json")}
                     for name, path, alignment in pairs},
    })
    geometry_ids = HELD_OUT_IDS + COMPLETION_IDS
    references = reference_cameras(root, INPUT_IDS + geometry_ids)
    images = read_images(root, {("depth", i) for i in geometry_ids} | {("rgb", i) for i in HELD_OUT_IDS})
    depth_m = {**input_depth, **{i: images["depth", i] / 5000. for i in geometry_ids}}
    sections = [f"dataset = {json.dumps(DATASET)}"]
    conflicts = {}
    prepared = perf_counter()
    for name, path, alignment in pairs:
        directory = run / "references" / name
        directory.mkdir(parents=True)
        scale = alignment["scale"]
        cameras = {i: transform_camera(c, alignment) for i, c in references.items()}
        for i in HELD_OUT_IDS:
            camera = cameras[i]
            np.savez_compressed(
                directory / f"{i}.npz", rgb=images["rgb", i][..., ::-1],
                depth=(depth_m[i] * scale).astype(np.float32), valid=depth_m[i] > 0,
                intrinsics=camera.k, world_to_camera=camera.w2c, timestamp=timestamp(i),
            )
        paths = [f"references/{name}/{i}.npz" for i in HELD_OUT_IDS]
        sections.append(f'[[scenes]]\nname = "{name}"\npath = {json.dumps(os.path.relpath(path, run))}\n'
                        f'novel_views = {json.dumps(paths)}\nrender_directory = "renders/{name}"\n'
                        f'near_plane = {.05 * scale}')
        with np.load(path / "occupancy.npz", allow_pickle=False) as data:
            grid = Grid(data["origin"], float(data["cell"]), data["state"].shape)
            inferred = data["inferred"] > 0
            observed = data["observed_surface_count"] > 0
        _, free = reference_voxels(grid, list(cameras.values()), [depth_m[i] * scale for i in cameras])
        conflicts[name] = {
            "cell_m": grid.cell / scale,
            "reference_free_voxels": int(free.sum()),
            "inferred": int(inferred.sum()), "inferred_in_reference_free": int((inferred & free).sum()),
            "observed_surface": int(observed.sum()),
            "observed_surface_in_reference_free": int((observed & free).sum()),
        }
    config = run / "evaluation.toml"
    config.write_text("\n\n".join(sections) + "\n")
    report = evaluate(config)
    scores = []
    for idx, frame in enumerate(HELD_OUT_IDS):
        panels = []
        support = depth_m[frame] > 0
        for name, _, alignment in pairs:
            with np.load(run / "renders" / name / f"{idx:03d}.npz", allow_pickle=False) as rendered:
                support &= rendered["alpha"] >= DEPTH_ALPHA_THRESHOLD
                panels.append((rendered["rgb"], rendered["depth"] / alignment["scale"]))
        scores.append({
            "id": frame, "common_supported_pixels": int(support.sum()),
            **{name: float(np.sqrt(np.mean((z[support] - depth_m[frame][support])**2)))
               if support.any() else None for (name, _, _), (_, z) in zip(pairs, panels, strict=True)},
        })
        rgb = [images["rgb", frame], *[
            cv2.cvtColor(np.rint(color.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            for color, _ in panels
        ]]
        for i, label in enumerate(("Reference", *labels)):
            rgb[i] = cv2.copyMakeBorder(rgb[i], 28, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(rgb[i], f"{frame} | {label}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .56,
                        (240, 240, 240), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(run / "renders" / f"comparison-{frame}.png"), np.hstack(rgb)):
            raise OSError(f"Could not save comparison for frame {frame}")
    report.update(common_depth_rmse_m=scores, reference_free_space=conflicts,
                  alignment_sha256=digest(run / "alignment.json"), scoring_seconds=perf_counter() - prepared)
    write_json(run / "metrics.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "align", "score", "camera-control"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/icl-nuim"))
    parser.add_argument("--run", type=Path, help="Directory containing the baseline scenes")
    parser.add_argument("--candidate", type=Path, help="Compare an initialized selection prototype")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root)
    elif args.stage == "camera-control":
        camera_comparison(args.root, args.run or args.root / "camera-control", args.candidate)
    else:
        run = args.run or args.root / "run"
        manifest = read_scene(run / "initialized")
        if manifest["quality"] != "reconstructed" or manifest["gaussian_fit"] != "initialized":
            raise ValueError("Expected a reconstructed initialized scene")
        {"align": align, "score": score}[args.stage](args.root, run, manifest)


if __name__ == "__main__":
    main()
