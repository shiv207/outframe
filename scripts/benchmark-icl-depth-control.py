"""Compare camera/depth sources on the frozen ICL-NUIM kt0 split."""

import argparse
import json
import runpy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from outframe.evaluation import DEPTH_ALPHA_THRESHOLD, _ssim, evaluate
from outframe.geometry import Camera, Geometry, rescale_intrinsics
from outframe.pipeline import Settings, reconstruct
from outframe.scene import read_scene, write_json


def load_geometry(scene: Path) -> tuple[Geometry, dict, dict]:
    manifest = read_scene(scene)
    with np.load(scene / "observations.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    model = manifest["model"]
    cameras = tuple(Camera(k, pose) for k, pose in zip(arrays["k"], arrays["w2c"], strict=True))
    geometry = Geometry(arrays["depth"], arrays["confidence"], arrays["rgb"], cameras,
                        model["id"], model["revision"])
    return geometry, manifest, arrays


def rebuild(video: Path, output: Path, settings: Settings, geometry: Geometry,
            arrays: dict, signature: str | None) -> dict:
    def observations(path, _video, frames, _settings, _device):
        expected = [item["timestamp"] for item in json.loads(
            (Path("artifacts/icl-nuim") / "split.json").read_text())["inputs"]]
        selected = [frame.timestamp for frame in frames]
        if selected != expected:
            raise ValueError(f"Replay selected {selected}, expected frozen inputs {expected}")
        packed = dict(arrays)
        if signature is not None:
            packed["signature"] = np.asarray(f"icl-depth-control:{signature}")
        packed["k"] = np.stack([camera.k for camera in geometry.cameras])
        packed["w2c"] = np.stack([camera.w2c for camera in geometry.cameras])
        packed["depth"] = geometry.depth
        packed["confidence"] = geometry.confidence
        np.savez_compressed(path, **packed)
        return geometry

    with patch("outframe.pipeline._geometry", side_effect=observations):
        return reconstruct(video, output, settings, progress=lambda stage: print(stage, flush=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("artifacts/icl-nuim")
    controls = Path("artifacts/verification/room-quality/control")
    module = runpy.run_path("scripts/benchmark-icl-nuim.py")
    ids = module["INPUT_IDS"]
    baseline_path = root / "run/initialized"
    reference_camera_path = controls / "reference-camera"
    baseline, manifest, baseline_arrays = load_geometry(baseline_path)
    reference_camera, camera_manifest, camera_arrays = load_geometry(reference_camera_path)
    if manifest["keyframes"] != camera_manifest["keyframes"]:
        raise ValueError("Camera control and baseline input splits differ")
    if manifest["settings"] != camera_manifest["settings"]:
        raise ValueError("Camera control and baseline settings differ")
    input_hash = module["digest"](root / "inputs.mp4")
    if input_hash != json.loads((root / "split.json").read_text())["video_sha256"]:
        raise ValueError("Input video hash disagrees with the frozen split")

    # This alignment was frozen from input references only before either control.
    alignment_path = controls / "alignment.json"
    estimated_alignment_path = Path("artifacts/verification/camera-refinement/icl-eval/alignment.json")
    alignment_doc = json.loads(alignment_path.read_text())
    alignment = alignment_doc["variants"]["reference-camera"]
    if alignment_doc["input_ids"] != list(ids):
        raise ValueError("Frozen alignment uses different input IDs")

    images = module["read_images"](root, {(kind, idx) for kind in ("rgb", "depth") for idx in ids})
    _, h, w = baseline.depth.shape
    scale = float(alignment["scale"])
    sensor_depth = np.stack([
        cv2.resize(images["depth", idx].astype(np.float32) / 5000., (w, h),
                   interpolation=cv2.INTER_NEAREST_EXACT) * scale
        for idx in ids
    ])
    sensor_confidence = (sensor_depth > 0).astype(np.float32)
    refs = module["reference_cameras"](root, ids)
    transformed_cameras = tuple(
        Camera(rescale_intrinsics(refs[idx].k, module["SIZE"], (w, h)),
               module["transform_camera"](refs[idx], alignment).w2c)
        for idx in ids
    )
    measured_depth = replace(reference_camera, depth=sensor_depth, confidence=sensor_confidence,
                             cameras=transformed_cameras)

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "setup.json", {
        "dataset": "ICL-NUIM living room kt0, clean RGB-D (CC BY 3.0)",
        "input_ids": ids, "held_out_ids": module["HELD_OUT_IDS"],
        "input_video_sha256": input_hash,
        "input_reference_depth_sha256": module["digest"](root / "reference" / module["ARCHIVE"]),
        "camera_alignment_sha256": module["digest"](alignment_path),
        "estimated_camera_alignment_sha256": module["digest"](estimated_alignment_path),
        "alignment_source": "input camera poses and input registered depth only",
        "alignment_scene_units_per_meter": scale,
        "depth_resize": "nearest-exact to DA3 processed raster",
        "sensor_depth_scale": "PNG / 5000 meters, then frozen input-only scene scale",
        "held_out_access": "only after geometry exports were written",
    })

    variants = {
        "estimated-camera-da3-depth": (baseline, baseline_arrays),
        "reference-camera-da3-depth": (reference_camera, camera_arrays),
        "reference-camera-sensor-depth": (measured_depth, camera_arrays),
    }
    settings_init = Settings(**manifest["settings"])
    settings_fit = replace(settings_init, optimization_steps=40)
    video = root / "inputs.mp4"
    scenes = []
    for name, (geometry, arrays) in variants.items():
        for fit_name, settings in (("initialized", settings_init), ("fit-40", settings_fit)):
            output = args.output / f"{name}-{fit_name}"
            if name == "estimated-camera-da3-depth" and fit_name == "initialized":
                output = baseline_path
            elif name == "estimated-camera-da3-depth" and fit_name == "fit-40":
                output = Path("artifacts/verification/camera-refinement/icl-40-eval/baseline")
            elif name == "reference-camera-da3-depth" and fit_name == "initialized":
                output = reference_camera_path
            elif name == "reference-camera-da3-depth" and fit_name == "fit-40":
                result = rebuild(video, output, settings, geometry, arrays,
                                 None if name == "reference-camera-da3-depth" else name)
                if result["quality"] != "reconstructed":
                    raise ValueError(f"{output} reconstruction failed: {result['quality']}")
            else:
                reused = geometry
                arrays_for_run = dict(arrays)
                result = rebuild(video, output, settings, reused, arrays_for_run,
                                 None if name == "reference-camera-da3-depth" else name)
                if result["quality"] != "reconstructed":
                    raise ValueError(f"{output} reconstruction failed: {result['quality']}")
                loaded = read_scene(output)
                loaded["camera_source"] = name
                loaded["warnings"].append("ICL-NUIM benchmark control; no room-accuracy claim.")
                write_json(output / "scene.json", loaded)
            scenes.append((name, fit_name, output))

    # Read held-out references only after every candidate geometry and fit exists.
    score_root = args.output / "scoring"
    refs_dir = score_root / "references"
    refs_dir.mkdir(parents=True)
    all_ids = module["INPUT_IDS"] + module["HELD_OUT_IDS"]
    poses = module["reference_cameras"](root, all_ids)
    held = module["read_images"](root, {key for idx in module["HELD_OUT_IDS"]
                                        for key in (("rgb", idx), ("depth", idx))})
    baseline_alignment = json.loads((Path("artifacts/verification/camera-refinement/icl-eval/alignment.json")
                                     ).read_text())["variants"]["baseline"]
    alignment_by_name = {
        "estimated-camera-da3-depth": baseline_alignment,
        "reference-camera-da3-depth": alignment,
        "reference-camera-sensor-depth": alignment,
    }
    sections = ['dataset = "ICL-NUIM kt0 frozen held-out references"']
    ref_depth = {}
    for idx in module["HELD_OUT_IDS"]:
        depth_m = held["depth", idx].astype(np.float32) / 5000.
        ref_depth[idx] = depth_m
        np.savez_compressed(refs_dir / f"{idx}.npz", rgb=held["rgb", idx][..., ::-1],
                            depth=depth_m, valid=depth_m > 0,
                            intrinsics=poses[idx].k, world_to_camera=poses[idx].w2c[:3],
                            timestamp=module["timestamp"](idx))
    for name, fit_name, output in scenes:
        alignment_info = alignment_by_name[name]
        cameras = [module["transform_camera"](poses[idx], alignment_info)
                   for idx in module["HELD_OUT_IDS"]]
        for idx, camera in zip(module["HELD_OUT_IDS"], cameras, strict=True):
            path = refs_dir / f"{name}-{idx}.npz"
            # Depth target is expressed in the scene units of the evaluated variant.
            np.savez_compressed(path, rgb=held["rgb", idx][..., ::-1],
                                depth=ref_depth[idx] * alignment_info["scale"],
                                valid=ref_depth[idx] > 0, intrinsics=camera.k,
                                world_to_camera=camera.w2c,
                                timestamp=module["timestamp"](idx))
        scene_name = f"{name}-{fit_name}"
        paths = [f"references/{name}-{idx}.npz" for idx in module["HELD_OUT_IDS"]]
        sections.append(f'[[scenes]]\nname = {json.dumps(scene_name)}\n'
                        f'path = {json.dumps(str(output.resolve()))}\n'
                        f'novel_views = {json.dumps(paths)}\n'
                        f'render_directory = {json.dumps("renders/" + scene_name)}\n'
                        f'near_plane = {0.05 * alignment_info["scale"]}')
    config = score_root / "evaluation.toml"
    config.write_text("\n\n".join(sections) + "\n")
    report = evaluate(config)
    scale_by_name = {name: float(alignment_by_name[name]["scale"]) for name in variants}
    common_scores = {}
    for fit_name in ("initialized", "fit-40"):
        common_scores[fit_name] = []
        for view_index, idx in enumerate(module["HELD_OUT_IDS"]):
            reference = held["rgb", idx][..., ::-1].astype(np.float32) / 255.
            depth_m = ref_depth[idx]
            mask = depth_m > 0
            arrays_by_name = {}
            for name in variants:
                path = score_root / "renders" / f"{name}-{fit_name}" / f"{view_index:03d}.npz"
                with np.load(path, allow_pickle=False) as rendered:
                    arrays_by_name[name] = {key: rendered[key] for key in ("rgb", "alpha", "depth")}
                mask &= arrays_by_name[name]["alpha"] >= DEPTH_ALPHA_THRESHOLD
            scores = {"id": idx, "common_pixels": int(mask.sum()),
                      "reference_valid_pixels": int((depth_m > 0).sum())}
            panels = [held["rgb", idx][..., ::-1]]
            for name in variants:
                rendered = arrays_by_name[name]
                color = rendered["rgb"]
                target = depth_m[mask]
                predicted = rendered["depth"][mask] / scale_by_name[name]
                mse = float(np.mean((color[mask] - reference[mask]) ** 2))
                scores[name] = {
                    "common_psnr_db": float(-10 * np.log10(max(mse, 1e-12))),
                    "common_ssim": _ssim(color, reference, mask),
                    "depth_rmse_m": float(np.sqrt(np.mean((predicted - target) ** 2)))
                    if mask.any() else None,
                }
                panels.append(np.rint(color.clip(0, 1) * 255).astype(np.uint8))
            common_scores[fit_name].append(scores)
            labeled = []
            titles = ["Reference", *[name.replace("-", " ") for name in variants]]
            for title, panel in zip(titles, panels, strict=True):
                panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(panel, f"{idx} | {title}", (10, 21), cv2.FONT_HERSHEY_SIMPLEX,
                            .48, (245, 245, 245), 1, cv2.LINE_AA)
                labeled.append(panel)
            cv2.imwrite(str(score_root / "renders" / f"comparison-{fit_name}-{idx}.png"),
                        np.hstack(labeled))
    report["common_support_by_fit"] = common_scores
    write_json(score_root / "metrics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
