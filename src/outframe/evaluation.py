"""Evaluate scene evidence and independently referenced novel views."""

import tomllib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import Camera, project
from .scene import read_scene
from .splats import Splats, read_splats
from .spatial import Grid

DEPTH_ALPHA_THRESHOLD = .25


def render(
    splats: Splats, camera: Camera, width: int, height: int, *, near_plane: float = 1e-6,
) -> tuple[np.ndarray, ...]:
    """Composite projected 3D Gaussian covariance front-to-back on the CPU."""
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    alpha = np.zeros((height, width), dtype=np.float32)
    depth = np.zeros_like(alpha)
    pixels, z = project(camera, splats.xyz)
    r = camera.w2c[:, :3]
    transforms = r @ Rotation.from_quat(splats.quat, scalar_first=True).as_matrix()
    transforms *= np.exp(splats.log_scale)[:, None, :]
    opacity = 1. / (1. + np.exp(-splats.opacity_logit[:, 0]))
    colors = splats.rgb
    size = np.array([width, height])
    # Match gsplat's padded-frustum clamp for the covariance Jacobian.
    # The projected center still uses the original perspective projection.
    offsets = np.clip(pixels, -.15 * size, 1.15 * size) - camera.k[:2, 2]
    k = camera.k[:2, :2]
    for idx in np.argsort(z):
        if z[idx] <= near_plane:
            continue
        x, y = pixels[idx]
        jacobian = np.column_stack((k, -offsets[idx])) / z[idx]
        projected = jacobian @ transforms[idx]
        covariance = projected @ projected.T + .3 * np.eye(2)
        radius = 3. * np.sqrt(covariance.diagonal())
        left, right = max(0, int(np.floor(x - radius[0]))), min(width, int(np.ceil(x + radius[0])) + 1)
        top, bottom = max(0, int(np.floor(y - radius[1]))), min(height, int(np.ceil(y + radius[1])) + 1)
        if right <= left or bottom <= top:
            continue
        yy, xx = np.ogrid[top:bottom, left:right]
        dx, dy = xx - x, yy - y
        inv = np.linalg.inv(covariance)
        q = inv[0, 0] * dx**2 + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy**2
        footprint = np.where(q <= 9., np.minimum(.99, opacity[idx] * np.exp(-.5 * q)), 0.)
        window = np.s_[top:bottom, left:right]
        weight = (1. - alpha[window]) * footprint
        rgb[window] += weight[..., None] * colors[idx]
        depth[window] += weight * z[idx]
        alpha[window] += weight
    depth = np.divide(depth, alpha, out=depth, where=alpha > 0)
    return rgb, alpha, depth


def _ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    def smooth(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    mean_a, mean_b = smooth(a), smooth(b)
    var_a, var_b = smooth(a * a) - mean_a**2, smooth(b * b) - mean_b**2
    covariance = smooth(a * b) - mean_a * mean_b
    numerator = (2 * mean_a * mean_b + .01**2) * (2 * covariance + .03**2)
    denominator = (mean_a**2 + mean_b**2 + .01**2) * (var_a + var_b + .03**2)
    return float((numerator / denominator)[mask].mean())


def _novel_view(
    splats: Splats, reference: Path, timestamps: list[float], delta: float = .01,
    *, render_path: Path | None = None, near_plane: float = 1e-6,
) -> dict:
    with np.load(reference, allow_pickle=False) as data:
        rgb = data["rgb"].astype(np.float32) / 255.
        height, width = rgb.shape[:2]
        timestamp = float(data["timestamp"])
        if not np.isfinite(timestamp) or any(abs(timestamp - used) <= delta for used in timestamps):
            raise ValueError(f"Reference {reference} must have an independent held-out timestamp")
        camera = Camera(data["intrinsics"], data["world_to_camera"][:3])
        rendered, alpha, depth = render(splats, camera, width, height, near_plane=near_plane)
        valid = data["valid"].astype(bool) if "valid" in data else np.ones((height, width), dtype=bool)
        if not valid.any():
            raise ValueError(f"No valid reference pixels in {reference}")
        mask = valid & (alpha >= DEPTH_ALPHA_THRESHOLD)
        # Full valid-reference comparison scores uncovered background as black.
        mse = float(((rendered - rgb)[valid] ** 2).mean())
        scores = {
            "reference": str(reference), "timestamp": timestamp,
            "psnr_db": -10 * np.log10(max(mse, 1e-12)),
            "ssim": _ssim(rendered, rgb, valid),
            "valid_pixel_coverage": float(mask.sum() / valid.sum()),
        }
        if "depth" in data:
            target = data["depth"]
            supported = mask & (target > 0) & np.isfinite(target)
            scores["depth_rmse"] = (
                float(np.sqrt(((depth[supported] - target[supported]) ** 2).mean()))
                if supported.any() else None
            )
        if render_path is not None:
            np.savez_compressed(render_path, rgb=rendered, alpha=alpha, depth=depth)
        return scores


def _occupancy(scene: Path, config: dict, base: Path) -> dict:
    with np.load(scene / "occupancy.npz", allow_pickle=False) as data:
        state = data["state"]
        inferred = data["inferred"].astype(bool)
        free = data["observed_free_count"] > 0
        surfaces = data["observed_surface_count"] > 0
        results: dict = {
            "free_space_violation_rate": float(np.count_nonzero(free & inferred) / max(1, inferred.sum())),
            "reported_surface_retention": float(np.count_nonzero((state == Grid.SURFACE) & surfaces)
                                                / max(1, surfaces.sum())),
            "evidence_conflicts": int(np.count_nonzero(surfaces & inferred)),
        }
        if "occupancy_reference" in config:
            with np.load(base / config["occupancy_reference"], allow_pickle=False) as ref:
                truth, valid = ref["occupied"].astype(bool), ref["valid"].astype(bool)
                if truth.shape != state.shape or valid.shape != state.shape or not (
                    np.allclose(ref["origin"], data["origin"]) and np.allclose(ref["cell"], data["cell"])
                ):
                    raise ValueError("Occupancy reference must be aligned to the scene grid")
                visible = free | surfaces
                pred = surfaces | inferred
                for name, mask in [("observed", valid & visible), ("unobserved", valid & ~visible)]:
                    union = ((pred | truth) & mask).sum()
                    matches = ((pred & truth) & mask).sum()
                    results[f"{name}_iou"] = float(matches / union) if union else None
        return results


def evaluate(config_path: Path) -> dict:
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    base = config_path.parent
    reports: list[dict] = []
    for scene in config.get("scenes", []):
        directory = base / scene["path"]
        manifest = read_scene(directory)
        report = {
            "name": scene["name"], "quality": manifest["quality"], "scale": manifest["scale"],
            "input": manifest["source"], "model": manifest["model"], "settings": manifest["settings"],
            "measured": manifest["metrics"],
        }
        if "occupancy.npz" in manifest["artifacts"]:
            report.update(_occupancy(directory, scene, base))
            splats = read_splats(directory / "observed.gaussian.ply")
            if "points_reference" in scene:
                target = np.load(base / scene["points_reference"], allow_pickle=False)
                if target.ndim != 2 or target.shape[1] != 3 or len(target) == 0:
                    raise ValueError("Point reference must have shape N×3 and use the scene scale")
                distance_a, _ = cKDTree(target).query(splats.xyz)
                distance_b, _ = cKDTree(splats.xyz).query(target)
                report["chamfer_mean_distance"] = float((distance_a.mean() + distance_b.mean()) / 2)
            if scene.get("novel_views"):
                near_plane = float(scene.get("near_plane", 1e-6))
                if not np.isfinite(near_plane) or near_plane <= 0:
                    raise ValueError("Render near_plane must be finite and positive")
                render_dir = base / scene["render_directory"] if "render_directory" in scene else None
                if render_dir is not None:
                    render_dir.mkdir(parents=True, exist_ok=True)
                report["novel_views"] = [
                    _novel_view(
                        splats, base / view, manifest["keyframes"],
                        near_plane=near_plane,
                        render_path=render_dir / f"{index:03d}.npz" if render_dir else None,
                    )
                    for index, view in enumerate(scene["novel_views"])
                ]
        reports.append(report)
    if not reports:
        raise ValueError("Evaluation config requires at least one [[scenes]] entry")
    return {"dataset": config.get("dataset", "unspecified"), "scenes": reports}
