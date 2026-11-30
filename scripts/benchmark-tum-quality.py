"""Compare camera and depth sources on a frozen TUM Freiburg 1 desk split."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from outframe.evaluation import DEPTH_ALPHA_THRESHOLD, _ssim, evaluate
from outframe.fusion import valid_depth
from outframe.geometry import Camera, Geometry, rescale_intrinsics
from outframe.ingestion import decode
from outframe.pipeline import Settings, reconstruct
from outframe.scene import read_scene, write_json


ARCHIVE = Path("artifacts/training/occupancy15/sources/rgbd_dataset_freiburg1_desk.tgz")
ARCHIVE_SHA256 = "e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c"
URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz"
PREFIX = "rgbd_dataset_freiburg1_desk"
K = np.array([[525., 0., 319.5], [0., 525., 239.5], [0., 0., 1.]])
INPUT_POSITIONS = (0, 1, 2, 3, 4, 5, 6, 7)
HELD_POSITIONS = (8, 16, 24, 32)
SIZE = (640, 480)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_members(names: set[str]) -> dict[str, bytes]:
    missing = set(names)
    found = {}
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./")
            if entry.isfile() and name in missing:
                found[name] = archive.extractfile(entry).read()
                missing.remove(name)
                if not missing:
                    break
    if missing:
        raise ValueError(f"TUM archive is missing {sorted(missing)[:4]}")
    return found


def camera_at(timestamp: float, times: np.ndarray, poses: np.ndarray,
              rotations: Slerp) -> Camera:
    index = int(np.searchsorted(times, timestamp))
    if index == 0 or index == len(times) or times[index] - times[index - 1] > .08:
        raise ValueError(f"No nearby motion-capture pose at {timestamp}")
    center = (1 - (timestamp - times[index - 1]) / (times[index] - times[index - 1])) * poses[index - 1, 1:4]
    center += ((timestamp - times[index - 1]) / (times[index] - times[index - 1])) * poses[index, 1:4]
    rotation = rotations(timestamp).as_matrix()
    r = rotation.T
    return Camera(K, np.column_stack((r, -r @ center)))


def records() -> list[dict]:
    metadata = read_members({f"{PREFIX}/{name}" for name in ("rgb.txt", "depth.txt", "groundtruth.txt")})
    def rows(filename: str) -> list[tuple[float, str]]:
        result = []
        for line in metadata[f"{PREFIX}/{filename}"].decode().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            stamp, name = line.split()
            result.append((float(stamp), f"{PREFIX}/{name}"))
        return result

    ground = np.loadtxt(metadata[f"{PREFIX}/groundtruth.txt"].decode().splitlines())
    times, unique = np.unique(ground[:, 0], return_index=True)
    ground = ground[unique]
    rotations = Slerp(times, Rotation.from_quat(ground[:, 4:]))
    rgb_rows, depth_rows = rows("rgb.txt"), rows("depth.txt")
    rgb_times = np.array([item[0] for item in rgb_rows])
    entries = []
    for depth_time, depth_file in depth_rows:
        rgb_index = int(np.argmin(abs(rgb_times - depth_time)))
        rgb_time, rgb_file = rgb_rows[rgb_index]
        if abs(rgb_time - depth_time) > .02:
            continue
        entries.append({"time": depth_time, "rgb_time": rgb_time, "rgb": rgb_file,
                        "depth": depth_file,
                        "camera": camera_at(depth_time, times, ground, rotations)})
    if len(entries) < 64:
        raise ValueError(f"Only {len(entries)} registered RGB-D frames have nearby reference poses")
    return [entries[i] for i in np.linspace(0, len(entries) - 1, 64, dtype=int)]


def load_images(selected: dict[int, dict]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    names = {record[key] for record in selected.values() for key in ("rgb", "depth")}
    encoded = read_members(names)
    result = {}
    for index, record in selected.items():
        rgb = cv2.imdecode(np.frombuffer(encoded[record["rgb"]], np.uint8), cv2.IMREAD_COLOR)
        depth = cv2.imdecode(np.frombuffer(encoded[record["depth"]], np.uint8), cv2.IMREAD_UNCHANGED)
        if rgb is None or rgb.shape != (480, 640, 3):
            raise ValueError(f"Invalid registered RGB frame {record['rgb']}")
        if depth is None or depth.shape != (480, 640) or depth.dtype != np.uint16:
            raise ValueError(f"Invalid registered depth frame {record['depth']}")
        result[index] = (cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / 5000.)
    return result


def write_video(path: Path, images: dict[int, tuple[np.ndarray, np.ndarray]], positions: tuple[int, ...]) -> None:
    with TemporaryDirectory(dir=path.parent) as temporary:
        temp = Path(temporary)
        for frame, position in enumerate(positions):
            rgb, _ = images[position]
            if not cv2.imwrite(str(temp / f"{frame:02d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not stage input image {position}")
        output = temp / "inputs.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-framerate", "5", "-i",
                        str(temp / "%02d.png"), "-c:v", "libx264rgb", "-crf", "0",
                        "-threads", "1", "-pix_fmt", "rgb24", str(output)], check=True)
        _, decoded = decode(output)
        for index, frame in enumerate(decoded):
            expected = images[positions[index]][0]
            if frame.timestamp != index / 5 or not np.array_equal(frame.rgb, expected):
                raise ValueError(f"Lossless input video differs at training position {positions[index]}")
        output.replace(path)


def align(geometry: Geometry, references: list[Camera], depths: list[np.ndarray]) -> dict:
    scales = []
    for prediction, mask, reference in zip(geometry.depth, valid_depth(geometry), depths, strict=True):
        target = cv2.resize(reference, (geometry.depth.shape[2], geometry.depth.shape[1]),
                            interpolation=cv2.INTER_NEAREST_EXACT)
        valid = mask & (target > 0)
        if not valid.any():
            raise ValueError("An input camera has no valid registered depth for scale calibration")
        scales.append(float(np.median(prediction[valid] / target[valid])))
    scale = float(np.median(scales))
    rotations = [estimated.w2c[:, :3].T @ reference.w2c[:, :3]
                 for estimated, reference in zip(geometry.cameras, references, strict=True)]
    rotation = Rotation.from_matrix(rotations).mean().as_matrix()
    source = np.stack([camera.center for camera in references])
    target = np.stack([camera.center for camera in geometry.cameras])
    translation = target.mean(axis=0) - scale * rotation @ source.mean(axis=0)
    residual = scale * source @ rotation.T + translation - target
    return {"scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
            "input_center_rmse_m": float(np.sqrt(np.square(residual).sum() / len(source)) / scale),
            "input_scale_by_view": scales}


def transform(camera: Camera, alignment: dict) -> Camera:
    scale = alignment["scale"]
    rotation = np.asarray(alignment["rotation"])
    translation = np.asarray(alignment["translation"])
    r = camera.w2c[:, :3] @ rotation.T
    center = scale * rotation @ camera.center + translation
    return Camera(camera.k, np.column_stack((r, -r @ center)))


def load_scene_geometry(path: Path) -> tuple[Geometry, dict, dict]:
    manifest = read_scene(path)
    with np.load(path / "observations.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    model = manifest["model"]
    geometry = Geometry(arrays["depth"], arrays["confidence"], arrays["rgb"],
                        tuple(Camera(k, pose) for k, pose in zip(arrays["k"], arrays["w2c"], strict=True)),
                        model["id"], model["revision"])
    return geometry, manifest, arrays


def replay(video: Path, output: Path, settings: Settings, geometry: Geometry,
           arrays: dict, signature: str | None) -> dict:
    def observations(path, _video, frames, _settings, _device):
        if [frame.timestamp for frame in frames] != [index / 5 for index in range(8)]:
            raise ValueError("Replay changed the frozen eight-frame split")
        packed = dict(arrays)
        if signature is not None:
            packed["signature"] = np.asarray(f"tum-quality:{signature}")
        packed["depth"] = geometry.depth
        packed["confidence"] = geometry.confidence
        packed["rgb"] = geometry.rgb
        packed["k"] = np.stack([camera.k for camera in geometry.cameras])
        packed["w2c"] = np.stack([camera.w2c for camera in geometry.cameras])
        np.savez_compressed(path, **packed)
        return geometry
    with patch("outframe.pipeline._geometry", side_effect=observations):
        return reconstruct(video, output, settings, progress=lambda stage: print(stage, flush=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError(f"TUM archive checksum mismatch: {ARCHIVE}")
    entries = records()
    selected_images = load_images({i: entries[i] for i in INPUT_POSITIONS})
    args.output.mkdir(parents=True, exist_ok=False)
    video = args.output / "inputs.mp4"
    write_video(video, selected_images, INPUT_POSITIONS)
    split = {"dataset": "TUM RGB-D Freiburg 1 desk, CC BY 4.0", "source": URL,
             "archive_sha256": ARCHIVE_SHA256, "video_sha256": digest(video),
             "input_positions": INPUT_POSITIONS, "held_out_positions": HELD_POSITIONS,
             "input_ids": [{"position": i, "rgb_time": entries[i]["rgb_time"],
                            "depth_time": entries[i]["time"]} for i in INPUT_POSITIONS],
             "held_out_ids": [{"position": i, "rgb_time": entries[i]["rgb_time"],
                               "depth_time": entries[i]["time"]} for i in HELD_POSITIONS],
             "held_out_data_access": "after input-only alignment and all scene exports"}
    write_json(args.output / "split.json", split)

    baseline = args.output / "estimated-camera-da3-depth-initialized"
    command = [".venv/bin/outframe", "reconstruct", str(video), "--profile", "low-vram",
               "--device", "cuda", "--completion", "architectural", "--keyframes", "8",
               "--resolution", "252", "--gaussian-budget", "28000", "--voxel-resolution", "48",
               "--optimization-steps", "0", "--out", str(baseline)]
    subprocess.run(command, check=True)
    da3, manifest, arrays = load_scene_geometry(baseline)
    camera_refs = [entries[i]["camera"] for i in INPUT_POSITIONS]
    input_depths = [selected_images[i][1] for i in INPUT_POSITIONS]
    alignment = align(da3, camera_refs, input_depths)
    width, height = da3.depth.shape[2], da3.depth.shape[1]
    reference_cameras = tuple(
        Camera(rescale_intrinsics(camera.k, SIZE, (width, height)), transform(camera, alignment).w2c)
        for camera in camera_refs
    )
    depth_stack = np.stack([
        cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST_EXACT) * alignment["scale"]
        for depth in input_depths
    ])
    sensor_confidence = (depth_stack > 0).astype(np.float32)
    sensor_geometry = replace(da3, depth=depth_stack, confidence=sensor_confidence,
                              cameras=reference_cameras)

    write_json(args.output / "alignment.json", {
        "input_positions": INPUT_POSITIONS, "held_out_positions": HELD_POSITIONS,
        "method": "input-only median DA3-to-registered-depth scale and camera-frame similarity",
        **alignment,
    })
    settings0 = Settings(**manifest["settings"])
    settings40 = replace(settings0, optimization_steps=40)
    variants = {
        "estimated-camera-da3-depth": (da3, arrays, None, baseline),
        "reference-camera-da3-depth": (replace(da3, cameras=reference_cameras), arrays, None, None),
        "reference-camera-sensor-depth": (sensor_geometry, arrays, "reference-camera-sensor-depth", None),
    }
    scenes = [("estimated-camera-da3-depth", "initialized", baseline)]
    for name, (geometry, source_arrays, signature, _) in variants.items():
        if name != "estimated-camera-da3-depth":
            output = args.output / f"{name}-initialized"
            result = replay(video, output, settings0, geometry, source_arrays, signature)
            if result["quality"] != "reconstructed":
                raise ValueError(f"Initialization failed: {name}")
            scenes.append((name, "initialized", output))
    # Save all fitted scenes from exactly the same observations as their initialized pair.
    for name, (geometry, source_arrays, signature, source_path) in variants.items():
        if name == "estimated-camera-da3-depth":
            geometry, _, source_arrays = load_scene_geometry(source_path)
        output = args.output / f"{name}-fit-40"
        result = replay(video, output, settings40, geometry, source_arrays, signature)
        if result["quality"] != "reconstructed":
            raise ValueError(f"Forty-step fit failed: {name}")
        scenes.append((name, "fit-40", output))

    # Held-out RGB, depth, and poses enter only after input-only setup is frozen.
    views = load_images({i: entries[i] for i in HELD_POSITIONS})
    score_dir = args.output / "scoring"
    score_dir.mkdir()
    ref_dir = score_dir / "references"
    ref_dir.mkdir()
    sections = ['dataset = "TUM RGB-D Freiburg 1 desk, frozen split"']
    for name, fit, scene in scenes:
        for i in HELD_POSITIONS:
            color, depth = views[i]
            camera = transform(entries[i]["camera"], alignment)
            ref_name = f"{name}-{i}.npz"
            np.savez_compressed(ref_dir / ref_name, rgb=color, depth=depth * alignment["scale"],
                                valid=depth > 0, intrinsics=camera.k, world_to_camera=camera.w2c,
                                timestamp=entries[i]["time"])
        scene_name = f"{name}-{fit}"
        paths = [f"references/{name}-{i}.npz" for i in HELD_POSITIONS]
        sections.append(f'[[scenes]]\nname = {json.dumps(scene_name)}\npath = {json.dumps(str(scene.resolve()))}\n'
                        f'novel_views = {json.dumps(paths)}\nrender_directory = {json.dumps("renders/" + scene_name)}\n'
                        f'near_plane = {0.05 * alignment["scale"]}')
    config = score_dir / "evaluation.toml"
    config.write_text("\n\n".join(sections) + "\n")
    report = evaluate(config)
    common = {}
    for fit in ("initialized", "fit-40"):
        rows = []
        for view_index, i in enumerate(HELD_POSITIONS):
            rgb, depth = views[i]
            target = rgb.astype(np.float32) / 255.
            mask = depth > 0
            rendered = {}
            for name in variants:
                path = score_dir / "renders" / f"{name}-{fit}" / f"{view_index:03d}.npz"
                with np.load(path, allow_pickle=False) as data:
                    rendered[name] = {key: data[key] for key in ("rgb", "alpha", "depth")}
                mask &= rendered[name]["alpha"] >= DEPTH_ALPHA_THRESHOLD
            row = {"position": i, "common_pixels": int(mask.sum()),
                   "valid_reference_pixels": int((depth > 0).sum())}
            panels = [rgb]
            for name in variants:
                item = rendered[name]
                mse = float(np.mean((item["rgb"][mask] - target[mask]) ** 2))
                row[name] = {"common_psnr_db": float(-10 * np.log10(max(mse, 1e-12))),
                             "common_ssim": _ssim(item["rgb"], target, mask),
                             "depth_rmse_m": float(np.sqrt(np.mean(
                                 (item["depth"][mask] / alignment["scale"] - depth[mask]) ** 2)))
                             if mask.any() else None}
                panels.append(np.rint(item["rgb"].clip(0, 1) * 255).astype(np.uint8))
            rows.append(row)
            labeled = []
            for title, panel in zip(("Reference", *variants.keys()), panels, strict=True):
                panel = cv2.copyMakeBorder(panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(panel, f"{i} | {title}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                            .42, (245, 245, 245), 1, cv2.LINE_AA)
                labeled.append(panel)
            cv2.imwrite(str(score_dir / "renders" / f"comparison-{fit}-{i}.png"), np.hstack(labeled))
        common[fit] = rows
    report["common_support_by_fit"] = common
    report["frozen_alignment_sha256"] = digest(args.output / "alignment.json")
    report["input_video_sha256"] = digest(video)
    write_json(score_dir / "metrics.json", report)
    print(json.dumps({"dataset": report["dataset"], "alignment": alignment,
                      "common_support_by_fit": common, "metrics_path": str(score_dir / "metrics.json")},
                     indent=2))


if __name__ == "__main__":
    main()
