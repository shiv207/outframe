"""Extend the pinned occupancy corpus with scene-disjoint Hypersim RGB-D crops."""

import argparse
import csv
import io
import json
import os
import runpy
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

import h5py
import numpy as np

from outframe.scene import write_json
from outframe.training import CAPTURE_PATTERNS, synthetic_scene

REVISION = "3463c5c4a75f3cbfc65ed31cfd6e87204b3a2254"
GITHUB = f"https://raw.githubusercontent.com/apple-aiml-research/ml-hypersim/{REVISION}"
SCENES = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"
METADATA = {
    "contrib/mikeroberts3000/metadata_camera_parameters.csv":
        "0b40e0884ba2458e7bdcdbb27de46a4ec6eacbfbbb4ef0d70188d78098cebdc9",
    "evermotion_dataset/analysis/metadata_images_split_scene_v1.csv":
        "47b7cce12f4659ffa31cf05e8fbf2aee3d69e1929d07b5ea25506603b69d5ce6",
}
DATASET = runpy.run_path(str(Path(__file__).with_name("prepare-completion-data.py")))
SIZE = DATASET["SIZE"]
VIEWS = DATASET["VIEW_COUNT"]
QUOTAS = {"train": 24, "validation": 6, "test": 6}
MINIMUM = {"train": 10, "validation": 3, "test": 3}


class RemoteZip(io.RawIOBase):
    """Read just the ZIP members used by the data converter."""

    def __init__(self, url: str):
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0
        self.cache_start = 0
        self.cache = b""

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        self.position = base + offset
        if self.position < 0:
            raise OSError("Cannot seek before the ZIP")
        return self.position

    def read(self, size=-1):
        start = self.position
        end = min(self.size, self.size if size < 0 else start + size)
        if start >= end:
            return b""
        if not self.cache_start <= start <= end <= self.cache_start + len(self.cache):
            fetch_end = min(self.size, max(end, start + 65536)) - 1
            request = Request(self.url, headers={"Range": f"bytes={start}-{fetch_end}"})
            for attempt in range(4):
                try:
                    with urlopen(request, timeout=45) as response:
                        expected = f"bytes {start}-{fetch_end}/{self.size}"
                        if response.status != 206 or response.headers["Content-Range"] != expected:
                            raise OSError(f"Server rejected byte range {expected}")
                        content = response.read()
                    if len(content) != fetch_end - start + 1:
                        raise OSError("Truncated range response")
                    self.cache_start, self.cache = start, content
                    break
                except (OSError, HTTPException):
                    if attempt == 3:
                        raise
                    time.sleep(attempt + 1)
        self.position = end
        return self.cache[start - self.cache_start : end - self.cache_start]


def cached_member(cache: Path, archive: zipfile.ZipFile, name: str) -> Path:
    target = cache / name
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        data = archive.read(name)
        temporary = target.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(target)
    return target


def hdf5(path: Path) -> np.ndarray:
    with h5py.File(path) as stream:
        return stream["dataset"][:]


def scene_task(
    root: Path, scene: str, split: str, frames: list[int], metadata: dict, *, cached_only: bool,
) -> tuple:
    cache = root / "hypersim" / "members"
    prefix = f"{scene}/_detail/cam_00"
    camera_files = [f"{prefix}/camera_keyframe_{kind}.hdf5" for kind in ("positions", "orientations")]
    image_files = [f"{scene}/images/scene_cam_00_geometry_hdf5/frame.{n:04d}.depth_meters.hdf5" for n in frames]
    paths = [cache / name for name in camera_files + image_files]
    if not all(path.is_file() for path in paths):
        if cached_only:
            raise FileNotFoundError("Cached pose or depth members are incomplete")
        with zipfile.ZipFile(RemoteZip(f"{SCENES}/{scene}.zip")) as remote:
            paths = [cached_member(cache, remote, name) for name in camera_files + image_files]

    width = int(float(metadata["settings_output_img_width"]))
    height = int(float(metadata["settings_output_img_height"]))
    scale = float(metadata["settings_units_info_meters_scale"])
    xf, yf, xs, ys = (float(metadata[f"M_proj_{i}"]) for i in ("00", "11", "02", "12"))
    fx, fy = xf * width / 2, yf * height / 2
    cx, cy = (1 - xs) * width / 2 - .5, (1 + ys) * height / 2 - .5
    y, x = np.ogrid[:height:2, :width:2]
    ray_to_z = 1 / np.sqrt(1 + ((x - cx) / fx)**2 + ((y - cy) / fy)**2)
    intrinsics = np.array([[fx / 2, 0., cx / 2], [0., fy / 2, cy / 2], [0., 0., 1.]])
    positions, orientations = (hdf5(path) for path in paths[:2])
    opencv = np.diag([1., -1., -1.])
    views = [
        DATASET["View"](
            float(frame), DATASET["camera"](intrinsics, orientations[frame] @ opencv, positions[frame] * scale),
            hdf5(depth)[::2, ::2] * ray_to_z,
        )
        for frame, depth in zip(frames, paths[2:], strict=True)
    ]
    samples, error = DATASET["prepare_scene"](views)
    files = {name: DATASET["digest"](path) for name, path in zip(camera_files + image_files, paths, strict=True)}
    return scene, split, samples, error, files


def prepare(root: Path, parent_manifest: Path, quotas: dict[str, int], *, cached_only: bool):
    table = {}
    for relative, digest in METADATA.items():
        path = root / "hypersim" / Path(relative).name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            if cached_only:
                raise FileNotFoundError(f"Pinned metadata is not in the cache: {path}")
            with urlopen(f"{GITHUB}/{relative}", timeout=60) as response:
                path.write_bytes(response.read())
        if DATASET["digest"](path) != digest:
            raise ValueError(f"Hypersim metadata checksum mismatch: {path}")
        table[path.name] = list(csv.DictReader(path.read_text().splitlines()))
    calibrations = {row["scene_name"]: row for row in table["metadata_camera_parameters.csv"]}
    scenes: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for item in table["metadata_images_split_scene_v1.csv"]:
        if item["included_in_public_release"] == "True" and item["camera_name"] == "cam_00":
            split = item["split_partition_name"].replace("val", "validation")
            scenes[split][item["scene_name"]].append(int(item["frame_id"]))
    parent = json.loads(parent_manifest.read_text())
    previous_checks = parent.get("hypersim", {}).get("checks", {})
    previous_scenes = set(previous_checks) | {
        row["scene_id"] for row in parent["samples"] if row["source"] == "hypersim"
    }
    previous_procedural = {row["scene_id"] for row in parent["samples"] if row["source"] == "procedural"}
    (root / "volumes").mkdir(parents=True, exist_ok=True)
    rows = []
    for row in parent["samples"]:
        if row["split"] == "probe":
            continue
        destination = root / row["path"]
        source = parent_manifest.parent / row["path"]
        if not destination.exists() or destination.samefile(source):
            staging = destination.with_suffix(".tmp")
            shutil.copyfile(source, staging)
            staging.replace(destination)
        rows.append(row)
    for index in range(1000, 1240):
        if str(index) in previous_procedural:
            continue
        pattern = CAPTURE_PATTERNS[index % len(CAPTURE_PATTERNS)]
        sample = synthetic_scene(SIZE, 73, index, pattern)
        masks = {name: getattr(sample, name) for name in ("target", "valid", "partial", "free")}
        rows.append(DATASET["write_sample"](root, "procedural", str(index), "train", 0, masks, capture=pattern))
    tasks = []
    for split, count in quotas.items():
        eligible = [(key, frames) for key, frames in sorted(scenes[split].items())
                    if key in calibrations and key not in previous_scenes and len(frames) >= VIEWS]
        for scene, frames in eligible[:count]:
            indices = np.linspace(0, len(frames) - 1, VIEWS, dtype=int)
            tasks.append((scene, split, [frames[i] for i in indices], calibrations[scene]))
    print("Pinned task list:", [(scene, split) for scene, split, _, _ in tasks], flush=True)
    checks = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        jobs = [(task, executor.submit(scene_task, root, *task, cached_only=cached_only)) for task in tasks]
        for (scene, split, frames, _), future in jobs:
            try:
                _, _, samples, error, files = future.result()
            except (OSError, HTTPException, KeyError, ValueError, zipfile.BadZipFile, IndexError) as error:
                print(f"{scene} {split}: skipped ({error})", flush=True)
                checks[scene] = {"split": split, "error": str(error)}
                continue
            checks[scene] = {"split": split, "views": frames, "median_reprojection_m": error, "members": files}
            print(f"{scene} {split}: {len(samples)} crops ({error:.4f} m reprojection)", flush=True)
            for index, sample in enumerate(samples):
                rows.append(DATASET["write_sample"](root, "hypersim", scene, split, index, **sample))
    counts = Counter(c["split"] for c in checks.values() if "views" in c)
    if any(counts[split] < needed for split, needed in MINIMUM.items()):
        raise RuntimeError(f"Insufficient registered Hypersim scenes: {dict(counts)}")
    write_json(root / "manifest.json", {
        **parent, "samples": rows, "parent_manifest_sha256": DATASET["digest"](parent_manifest),
        "hypersim": {"revision": REVISION, "scene_url_prefix": SCENES, "metadata": METADATA,
                     "checks": {**previous_checks, **checks}},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--cached-only", action="store_true")
    for split, count in QUOTAS.items():
        parser.add_argument(f"--{split}-scenes", type=int, default=count)
    args = parser.parse_args()
    quotas = {split: getattr(args, f"{split}_scenes") for split in QUOTAS}
    if any(count < MINIMUM[split] for split, count in quotas.items()):
        parser.error(f"Scene quotas must be at least {MINIMUM}")
    prepare(args.root, args.parent_manifest, quotas, cached_only=args.cached_only)
