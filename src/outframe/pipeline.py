"""Reconstruct an evidence-aware scene and publish its manifest."""

import fcntl
import hashlib
import resource
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal

import numpy as np

from .fusion import downsample, observe
from .da3_runtime import DA3_MODEL, DA3_REVISION
from .geometry import Camera, DepthAnything, Geometry, IntrinsicsCalibration
from .ingestion import Frame, PhotoSet, decode, decode_photos, select
from .scene import ARTIFACT_TYPES, write_json, write_mesh
from .spatial import Grid, complete, fit_planes, integrate
from .splats import make_splats, optimize, write_points, write_splats


@dataclass(frozen=True)
class Settings:
    keyframes: int = 10
    resolution: int = 420
    gaussian_budget: int = 90_000
    voxel_resolution: int = 72
    optimization_steps: int = 0
    device: str = "auto"
    completion: Literal["none", "architectural"] = "architectural"

    def __post_init__(self) -> None:
        bounds = {
            "keyframes": (2, 20), "resolution": (140, 560), "gaussian_budget": (1000, 200_000),
            "voxel_resolution": (16, 112), "optimization_steps": (0, 400),
        }
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        if self.completion not in {"none", "architectural"}:
            raise ValueError("completion must be none or architectural")

    @classmethod
    def for_profile(cls, profile: str = "default", **overrides) -> "Settings":
        if profile == "default":
            base = cls()
        elif profile == "low-vram":
            base = cls(keyframes=8, resolution=252, gaussian_budget=28_000, voxel_resolution=48)
        elif profile == "high-detail":
            base = cls(
                keyframes=20, resolution=560, gaussian_budget=120_000, voxel_resolution=72,
                optimization_steps=120, device="cuda",
            )
        else:
            raise ValueError(f"Unknown reconstruction profile: {profile}")
        return replace(base, **{key: value for key, value in overrides.items() if value is not None})


def _device(request: str) -> str:
    if request == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if request == "auto":
            return "cpu"
        raise RuntimeError("Install PyTorch with CUDA support") from None
    if torch.cuda.is_available():
        return "cuda"
    if request == "cuda":
        raise RuntimeError("The requested CUDA device is unavailable")
    return "cpu"


def _geometry(
    path: Path, source: Path | PhotoSet, frames: list[Frame], settings: Settings, device: str,
    *, calibration: IntrinsicsCalibration | None = None,
) -> Geometry:
    if isinstance(source, PhotoSet):
        digest = hashlib.sha256(b"outframe-photo-set\0")
        for filename, image in zip(source.filenames, source.paths, strict=True):
            digest.update(filename.encode())
            digest.update(b"\0")
            with image.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        input_digest = digest.hexdigest()
    else:
        with source.open("rb") as stream:
            input_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cache_key = (
        "geometry1", input_digest, DA3_REVISION, settings.resolution, device,
        [frame.timestamp for frame in frames],
    )
    cache_signature = repr(cache_key if calibration is None else (*cache_key, calibration))
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["signature"].item() == cache_signature:
                    cameras = tuple(Camera(k, pose) for k, pose in zip(data["k"], data["w2c"], strict=True))
                    return Geometry(data["depth"], data["confidence"], data["rgb"], cameras, DA3_MODEL, DA3_REVISION)
        except (OSError, ValueError, KeyError):
            pass
    geometry = DepthAnything().infer(frames, settings.resolution, device)
    if calibration is not None:
        # The pinned DA3 input processor resizes equally sized video frames without cropping.
        intrinsics = calibration.matrix(geometry.depth.shape[:0:-1])
        geometry = replace(geometry, cameras=tuple(Camera(intrinsics, c.w2c) for c in geometry.cameras))
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, signature=cache_signature,
            rgb=geometry.rgb, depth=geometry.depth, confidence=geometry.confidence,
            k=np.stack([camera.k for camera in geometry.cameras]),
            w2c=np.stack([camera.w2c for camera in geometry.cameras]),
        )
    temporary.replace(path)
    return geometry


def _no_op(*_args) -> None:
    pass


def reconstruct(
    source: Path | PhotoSet,
    output: Path,
    settings: Settings,
    *,
    calibration: IntrinsicsCalibration | None = None,
    progress: Callable[[str], None] = _no_op,
    check_cancel: Callable[[], None] = _no_op,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".reconstruction.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Reconstruction already active in {output}") from exc
        return _reconstruct(source, output, settings, progress, check_cancel, calibration)


def _reconstruct(
    source: Path | PhotoSet, output: Path, settings: Settings,
    progress: Callable[[str], None], check_cancel: Callable[[], None],
    calibration: IntrinsicsCalibration | None,
) -> dict:
    if (output / "scene.json").exists():
        raise ValueError(f"Scene already exists in {output}")
    started = perf_counter()
    timings: dict[str, float] = {}
    artifacts: dict[str, str] = {}
    metrics: dict = {"stage_seconds": timings}
    cuda = None

    @contextmanager
    def stage(name: str):
        check_cancel()
        progress(name)
        profile_cuda = cuda is not None and name in {"geometry", "gaussians"}
        if profile_cuda:
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
        start = perf_counter()
        yield
        if profile_cuda:
            cuda.synchronize()
            peaks = {
                "allocated": int(cuda.max_memory_allocated()),
                "reserved": int(cuda.max_memory_reserved()),
            }
            metrics.setdefault("cuda_stage_peak_bytes", {})[name] = peaks
            for kind, value in peaks.items():
                key = f"cuda_peak_{kind}_bytes"
                metrics[key] = max(metrics.get(key, 0), value)
        timings[name] = round(perf_counter() - start, 4)

    def artifact(name: str) -> Path:
        artifacts[name] = ARTIFACT_TYPES[name]
        return output / name

    with stage("decode"):
        is_photo_set = isinstance(source, PhotoSet)
        if is_photo_set:
            metadata, frames = decode_photos(source)
            if calibration is not None:
                raise ValueError("Camera calibration is not supported for photo sets")
        else:
            metadata, frames = decode(source)
        if calibration is not None:
            size = (metadata.width, metadata.height)
            if metadata.rotation_degrees % 180:
                size = size[::-1]
            if calibration.image_size != size:
                raise ValueError(f"Calibration image_size must match the display-oriented video size {size}")
    with stage("select"):
        selection = select(frames, settings.keyframes)
    del frames
    warnings: list[str] = []
    manifest: dict = {
        "version": 1,
        "source": source.name,
        "media_type": "photos" if is_photo_set else "video",
        "settings": asdict(settings),
        "scale": "relative",
        "coordinate_system": "right-handed OpenCV cameras; optical-axis depth; world-to-camera matrices",
        "quality": selection.status,
        "warnings": warnings,
        "metrics": metrics,
        "cameras": [],
        "bounds": None,
        "grid": None,
        "planes": [],
        "artifacts": artifacts,
        "keyframes": [frame.timestamp for frame in selection.frames],
        "model": None,
    }
    if is_photo_set:
        manifest["photo_set"] = asdict(metadata)
    else:
        manifest["video"] = asdict(metadata)
    metrics.update(
        overlapping_pairs=selection.pairs_with_overlap,
        parallax_pairs=selection.pairs_with_parallax,
    )

    if selection.status != "supported":
        warnings.append(
            "The selected views lack reliable overlap." if selection.status == "insufficient_overlap"
            else "The selected views lack reliable translational parallax. Geometry is underconstrained."
        )
    else:
        device = _device(settings.device)
        if settings.optimization_steps and device != "cuda":
            raise RuntimeError("Gaussian optimization requires --device cuda")
        if device == "cuda":
            import torch

            cuda = torch.cuda
        with stage("geometry"):
            geometry_args = (artifact("observations.npz"), source, selection.frames, settings, device)
            if calibration is None:
                geometry = _geometry(*geometry_args)
            else:
                geometry = _geometry(*geometry_args, calibration=calibration)
                manifest["intrinsics_calibration"] = asdict(calibration)
            manifest["model"] = {"id": geometry.model, "revision": geometry.revision, "device": device}
            centers = np.stack([camera.center for camera in geometry.cameras])
            baseline = float(np.linalg.norm(centers[:, None] - centers[None, :], axis=-1).max())
            valid_depth = geometry.depth[np.isfinite(geometry.depth) & (geometry.depth > 0)]
            depth_median = float(np.median(valid_depth)) if valid_depth.size else 0.
            relative_baseline = baseline / depth_median if depth_median > 0 else 0.
            metrics["baseline_over_median_depth"] = round(relative_baseline, 6)
        if relative_baseline < .01:
            manifest["quality"] = "insufficient_parallax"
            warnings.append("Estimated translation is too small relative to scene depth.")
        else:
            with stage("fusion"):
                observations = observe(geometry)
                count = sum(map(len, observations.points))
                metrics.update(valid_depth_candidates=observations.candidate_count, supported_samples=count)
                if count >= 150:
                    cloud = downsample(observations, depth_median / max(geometry.depth.shape[1:]) * 1.3,
                                       settings.gaussian_budget)
            if count < 150:
                manifest["quality"] = "insufficient_consistency"
                warnings.append("Too few depth samples agreed across camera views.")
            else:
                warnings.append("Monocular scene units are relative. Depth and pose come from a pretrained estimate.")
                if calibration is not None:
                    warnings.append("Reconstruction uses supplied lens calibration for the video frames.")
                manifest["quality"] = "reconstructed"
                manifest["cameras"] = [
                    {"timestamp": frame.timestamp, "intrinsics": camera.k.tolist(),
                     "world_to_camera": camera.w2c.tolist(), "center": camera.center.tolist()}
                    for frame, camera in zip(selection.frames, geometry.cameras, strict=True)
                ]
                manifest["image_size"] = list(geometry.depth.shape[:0:-1])
                up = -np.median(np.stack([camera.w2c[1, :3] for camera in geometry.cameras]), axis=0)
                norm = np.linalg.norm(up)
                up = up / norm if norm > .1 else np.array([0., -1., 0.])
                manifest["up"] = up.tolist()
                manifest["bounds"] = {"min": cloud.xyz.min(axis=0).tolist(), "max": cloud.xyz.max(axis=0).tolist()}
                with stage("visibility"):
                    grid = Grid.around(np.concatenate((*observations.points, centers)),
                                       settings.voxel_resolution)
                    for center, samples in zip(centers, observations.points, strict=True):
                        check_cancel()
                        integrate(grid, center, samples)
                with stage("completion"):
                    planes = fit_planes(cloud.xyz, grid.cell, up, float(np.median(centers @ up)))
                    manifest["planes"] = [plane.metadata() for plane in planes]
                    if settings.completion == "architectural":
                        vertices, triangles = complete(grid, planes)
                        if len(vertices):
                            write_mesh(artifact("inferred.glb"), vertices, triangles)
                    state = grid.state
                    grid_meta = {"origin": grid.origin.tolist(), "cell": grid.cell, "shape": list(grid.shape)}
                    manifest["grid"] = grid_meta
                    counts = np.bincount(state.ravel(), minlength=4)
                    metrics["voxels"] = dict(zip(("unknown", "free", "surface", "inferred"), counts.tolist()))
                    metrics["free_space_violations"] = int(np.count_nonzero(grid.inferred & (grid.free > 0)))
                    metrics["observed_surface_conflicts"] = int(np.count_nonzero(grid.inferred & (grid.surface > 0)))
                with stage("gaussians"):
                    splats = make_splats(cloud.xyz, cloud.rgb, cloud.cell)
                    if settings.optimization_steps:
                        splats = optimize(splats, geometry, settings.optimization_steps, check_cancel)
                    metrics["gaussians"] = len(splats.xyz)
                    manifest["gaussian_fit"] = "optimized" if settings.optimization_steps else "initialized"
                    write_splats(artifact("observed.gaussian.ply"), splats)
    with stage("export"):
        if manifest["quality"] == "reconstructed":
            write_points(artifact("observed.ply"), cloud.xyz, cloud.rgb)
            state.tofile(artifact("occupancy.bin"))
            cloud.agreement.tofile(artifact("point-support.bin"))
            np.savez_compressed(
                artifact("occupancy.npz"), state=state, observed_surface_count=grid.surface,
                observed_free_count=grid.free, inferred=grid.inferred, origin=grid.origin, cell=grid.cell,
                point_support=cloud.agreement, point_sample_count=cloud.samples,
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics["process_peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    metrics["total_seconds"] = round(perf_counter() - started, 4)
    metrics["artifact_bytes"] = {name: (output / name).stat().st_size for name in artifacts}
    check_cancel()
    write_json(output / "scene.json", manifest)
    return manifest
