"""Build scene-disjoint completion grids from procedural rooms and pinned RGB-D sources."""

import argparse
import hashlib
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from outframe.geometry import Camera, project, unproject
from outframe.scene import write_json
from outframe.spatial import Grid, integrate
from outframe.training import CAPTURE_PATTERNS, synthetic_scene

SIZE = 16
CELL = .20
VIEW_COUNT = 64
CROPS_PER_SCENE = 32
ROOT = Path("artifacts/training/occupancy15")
TUM = "https://cvg.cit.tum.de/rgbd/dataset"
ICL = "https://www.doc.ic.ac.uk/~ahanda"
PINS = {
    "rgbd_dataset_freiburg1_desk.tgz": (
        f"{TUM}/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        "e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c",
    ),
    "rgbd_dataset_freiburg3_structure_texture_far.tgz": (
        f"{TUM}/freiburg3/rgbd_dataset_freiburg3_structure_texture_far.tgz",
        "3f58c707f54c93b68fecd77293630e96a76d7b0f2703eb8ad9cff45ba4bbb81a",
    ),
    "traj2_frei_png.tar.gz": (
        f"{ICL}/traj2_frei_png.tar.gz", "7dcd2da07d109b715908db2c4c729c40fee746908a5e6f30fbad9c26af7595be",
    ),
    "traj2.gt.freiburg": (
        f"{ICL}/VaFRIC/traj2.gt.freiburg", "99ab342ab16aed281269505ed4e28c5b21cb153df762610c2f4bcdc3b26d959b",
    ),
    "living_room_traj0_frei_png.tar.gz": (
        f"{ICL}/living_room_traj0_frei_png.tar.gz",
        "4eca8c2e9f77c1bd7436c746d22ea6144b8c01fe9bc29a84e734186823f1f1ad",
    ),
    "livingRoom0.gt.freiburg": (
        f"{ICL}/VaFRIC/livingRoom0.gt.freiburg",
        "658bfae1e3118c9f97ad7c99721649e3de65b16e209c1f5271dbc2a84cb67d61",
    ),
}
PROCEDURAL = {
    "train": range(30, 174), "validation": range(174, 198),
    "probe": range(198, 258), "test": range(258, 282),
}


@dataclass(frozen=True)
class View:
    time: float
    camera: Camera
    depth: np.ndarray


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retrieve(root: Path, name: str) -> Path:
    cached = Path("artifacts/icl-nuim/reference") / name
    path = cached if cached.is_file() else root / "sources" / name
    url, checksum = PINS[name]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            download = Path(staging) / name
            subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", str(download)], check=True)
            if digest(download) != checksum:
                raise ValueError(f"Reference checksum failed: {url}")
            download.replace(path)
    elif digest(path) != checksum:
        raise ValueError(f"Reference checksum mismatch: {path}")
    return path


def members(path: Path, names: set[str]) -> dict[str, bytes]:
    pending = set(names)
    result = {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./")
            if name in pending and entry.isfile():
                result[name] = archive.extractfile(entry).read()
                pending.remove(name)
                if not pending:
                    break
    if pending:
        raise ValueError(f"Missing archive members in {path.name}: {sorted(pending)[:4]}")
    return result


def camera(k: np.ndarray, c2w: np.ndarray, center: np.ndarray) -> Camera:
    r = c2w.T
    return Camera(k, np.column_stack((r, -r @ center)))


def read_views(path: Path, entries: list[tuple[float, str, Camera]]) -> list[View]:
    records = [entries[i] for i in np.linspace(0, len(entries) - 1, VIEW_COUNT, dtype=int)]
    if len({name for _, name, _ in records}) < VIEW_COUNT:
        raise ValueError(f"Could not find {VIEW_COUNT} associated depth views in {path.name}")
    images = members(path, {name for _, name, _ in records})
    views = []
    for timestamp, name, calibration in records:
        image = cv2.imdecode(np.frombuffer(images[name], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (480, 640) or image.dtype != np.uint16:
            raise ValueError(f"Invalid registered optical-axis depth: {name}")
        views.append(View(timestamp, calibration, image / 5000.))
    return views


def tum(root: Path, sequence: str, k: np.ndarray) -> list[View]:
    prefix = f"rgbd_dataset_{sequence}"
    path = retrieve(root, f"{prefix}.tgz")
    pose_name, depth_name = f"{prefix}/groundtruth.txt", f"{prefix}/depth.txt"
    metadata = members(path, {pose_name, depth_name})
    rows = np.loadtxt(metadata[pose_name].decode().splitlines())
    times, unique = np.unique(rows[:, 0], return_index=True)
    rows = rows[unique]
    rotations = Slerp(times, Rotation.from_quat(rows[:, 4:]))
    entries = []
    for line in metadata[depth_name].decode().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        time, file = line.split()
        stamp = float(time)
        i = np.searchsorted(times, stamp)
        if i == 0 or i == len(times) or times[i] - times[i - 1] > .08:
            continue
        weight = (stamp - times[i - 1]) / (times[i] - times[i - 1])
        center = (1 - weight) * rows[i - 1, 1:4] + weight * rows[i, 1:4]
        entries.append((stamp, f"{prefix}/{file}", camera(k, rotations(stamp).as_matrix(), center)))
    return read_views(path, entries)


def icl(root: Path, archive: str, poses: str) -> list[View]:
    path = retrieve(root, archive)
    flip_y = np.diag([1., -1., 1.])
    k = np.array([[481.2, 0., 319.5], [0., 480., 239.5], [0., 0., 1.]])
    entries = []
    for row in np.loadtxt(retrieve(root, poses)):
        c2w = flip_y @ Rotation.from_quat(row[4:]).as_matrix() @ flip_y
        entries.append((row[0], f"depth/{int(row[0])}.png", camera(k, c2w, flip_y @ row[1:4])))
    return read_views(path, entries)


def endpoints(view: View) -> np.ndarray:
    stride = 6
    sampled = view.depth[::stride, ::stride]
    y, x = np.nonzero((sampled > .25) & (sampled < 5.))
    return unproject(view.camera, np.column_stack((x * stride, y * stride)), sampled[y, x])


def pose_check(views: list[View], points: list[np.ndarray]) -> float:
    errors = []
    for cloud, view in zip(points[:-1], views[1:], strict=True):
        pixels, z = project(view.camera, cloud)
        width, height = view.depth.shape[::-1]
        good = (z > 0) & (pixels >= 0).all(axis=1) & (pixels < [width - 1, height - 1]).all(axis=1)
        x, y = np.rint(pixels[good]).astype(int).T
        target = view.depth[y, x]
        measured = target > .25
        if measured.sum() >= 128:
            errors.append(float(np.median(abs(z[good][measured] - target[measured]))))
    if len(errors) < VIEW_COUNT // 4 or np.median(errors) > .08:
        raise ValueError(f"Camera/depth reprojection check failed: {len(errors)} pairs, {np.median(errors)} m")
    return float(np.median(errors))


def prepare_scene(views: list[View]) -> tuple[list[dict], float]:
    clouds = [endpoints(view) for view in views]
    reprojection_error = pose_check(views, clouds)
    # Camera-derived up puts the fixed-scale cubes near the procedural grid convention.
    up = -np.median([v.camera.w2c[1, :3] for v in views], axis=0)
    up /= np.linalg.norm(up)
    right = views[0].camera.w2c[0, :3]
    right = right - (right @ up) * up
    right /= np.linalg.norm(right)
    axes = np.stack((right, up, np.cross(right, up)))
    centers = np.stack([v.camera.center for v in views]) @ axes.T
    clouds = [cloud @ axes.T for cloud in clouds]
    bounds = np.concatenate((*clouds, centers))
    low = np.floor(bounds.min(axis=0) / CELL).astype(int) - SIZE
    high = np.ceil(bounds.max(axis=0) / CELL).astype(int) + SIZE
    grid = Grid(low * CELL, CELL, tuple(high - low))
    surfaces, frees = [], []
    for center, cloud in zip(centers, clouds, strict=True):
        grid.surface.fill(0)
        grid.free.fill(0)
        integrate(grid, center, cloud)
        surface = grid.surface > 0
        surfaces.append(surface)
        frees.append((grid.free > 0) & ~surface)
    surface_count = np.sum(surfaces, axis=0, dtype=np.int16)
    free_count = np.sum(frees, axis=0, dtype=np.int16)
    samples = []
    for start in range(VIEW_COUNT - 2):
        selected = list(range(start, start + 1 + start % 3))
        points = np.concatenate([clouds[index] for index in selected])
        if not len(points):
            continue
        center = .5 * (centers[start] + np.median(points, axis=0))
        corner = grid.index(center) - SIZE // 2
        crop = tuple(slice(i, i + SIZE) for i in corner)
        touched = np.stack([surfaces[index][crop] for index in selected])
        traversed = np.stack([frees[index][crop] for index in selected])
        partial = touched.any(axis=0)
        free = traversed.any(axis=0) & ~partial
        unseen = ~(partial | free)
        ref_surface = surface_count[crop] > touched.sum(axis=0)
        ref_free = free_count[crop] > traversed.sum(axis=0)
        confirmed = unseen & (ref_surface ^ ref_free)
        if partial.sum() < 12 or free.sum() < 30 or (confirmed & ref_surface).sum() < 8:
            continue
        samples.append({
            "masks": {"target": (confirmed & ref_surface) | partial, "valid": confirmed | ~unseen,
                      "partial": partial, "free": free},
            "input_times": [views[i].time for i in selected],
            "origin": (grid.origin + corner * CELL).tolist(),
        })
    if len(samples) < CROPS_PER_SCENE:
        raise ValueError(f"Scene provides only {len(samples)} supported crops of {CROPS_PER_SCENE} required")
    return [samples[i] for i in np.linspace(0, len(samples) - 1, CROPS_PER_SCENE, dtype=int)], reprojection_error


def write_sample(root: Path, source: str, scene: str, split: str, index: int, masks: dict, **extra) -> dict:
    relative = f"volumes/{source}-{scene}-{index:03d}.npz"
    path = root / relative
    np.savez_compressed(path, **masks)
    return {"source": source, "scene_id": scene, "split": split, "path": relative,
            "sha256": digest(path), **extra}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    (root / "volumes").mkdir(parents=True, exist_ok=True)
    rows = []
    for split, ids in PROCEDURAL.items():
        for scene in ids:
            pattern = CAPTURE_PATTERNS[scene % len(CAPTURE_PATTERNS)]
            sample = synthetic_scene(SIZE, 73, scene, pattern)
            masks = {name: getattr(sample, name) for name in ("target", "valid", "partial", "free")}
            rows.append(write_sample(root, "procedural", str(scene), split, 0, masks, capture=pattern))
    cases = (
        ("icl-nuim", "office-kt2", "train",
         lambda: icl(root, "traj2_frei_png.tar.gz", "traj2.gt.freiburg")),
        ("icl-nuim", "living-kt0", "test",
         lambda: icl(root, "living_room_traj0_frei_png.tar.gz", "livingRoom0.gt.freiburg")),
        ("tum-rgbd", "freiburg1-desk", "train",
         lambda: tum(root, "freiburg1_desk", np.array([[525., 0., 319.5], [0., 525., 239.5], [0., 0., 1.]]))),
        ("tum-rgbd", "freiburg3-structure-far", "test",
         lambda: tum(root, "freiburg3_structure_texture_far",
                     np.array([[535.4, 0., 320.1], [0., 539.2, 247.6], [0., 0., 1.]]))),
    )
    checks = {}
    for source, scene, split, load in cases:
        views = load()
        samples, error = prepare_scene(views)
        checks[scene] = {"source": source, "split": split, "views": [v.time for v in views],
                         "adjacent_reprojection_median_m": error, "crop_count": len(samples)}
        print(f"{scene}: {len(samples)} {split} crops, reprojection {error:.4f} m", flush=True)
        for i, sample in enumerate(samples):
            rows.append(write_sample(root, source, scene, split, i, **sample))
    write_json(root / "manifest.json", {"schema_version": 2, "source": "mixed", "samples": rows,
                                       "grid_size": SIZE, "external_cell_m": CELL,
                                       "source_pins": PINS, "reference_checks": checks})


if __name__ == "__main__":
    main()
