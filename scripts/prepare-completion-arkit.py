"""Build occupancy crops from the official ARKitScenes raw LiDAR release."""

import argparse
import csv
import io
import json
import runpy
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from outframe.geometry import Camera
from outframe.scene import write_json

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
LICENSE = "https://github.com/apple-aiml-research/ARKitScenes/blob/474aaa83d7b1c9080619d8485de2d7c885c01fc5/LICENSE"
METADATA_SHA256 = "ff4b3d3203525bdf12ebbb3fcaea0b9cf0bda5d584a48d42f21a096135c26621"
DATASET = runpy.run_path(str(Path(__file__).with_name("prepare-completion-data.py")))
VIEWS = DATASET["VIEW_COUNT"]
QUOTAS = {"train": 12, "validation": 4, "test": 6}
MINIMUM = {"train": 6, "validation": 2, "test": 3}
ASSETS = {"intrinsics": "lowres_wide_intrinsics", "depth": "lowres_depth", "confidence": "confidence"}


class RangeArchive(io.RawIOBase):
    """Expose ZIP reads without fetching the unrelated video frames."""

    def __init__(self, url: str):
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=25) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0
        self.start = 0
        self.buffer = b""

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("Cannot seek before start of ZIP")
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(self.size, start + size)
        if start >= end:
            return b""
        if not self.start <= start <= end <= self.start + len(self.buffer):
            last = min(self.size, max(end, start + 65536)) - 1
            request = Request(self.url, headers={"Range": f"bytes={start}-{last}"})
            for retry in range(3):
                try:
                    with urlopen(request, timeout=25) as response:
                        expected = f"bytes {start}-{last}/{self.size}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected:
                            raise OSError(f"Invalid ZIP range {expected} for {self.url}")
                        content = response.read()
                    if len(content) != last + 1 - start:
                        raise OSError(f"Truncated ZIP range for {self.url}")
                    self.start, self.buffer = start, content
                    break
                except OSError:
                    if retry == 2:
                        raise
                    time.sleep(retry + 1)
        self.position = end
        return self.buffer[start - self.start : end - self.start]


def cached_bytes(path: Path, fetch, expected: str | None = None) -> tuple[bytes, str]:
    exists = path.is_file()
    value = path.read_bytes() if exists else fetch()
    digest = sha256(value).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"ARKitScenes checksum mismatch for {path}")
    if not exists:
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(".part")
        staging.write_bytes(value)
        staging.replace(path)
    return value, digest


def download(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def timestamp(name: str) -> int:
    return round(float(Path(name).stem.rsplit("_", 1)[-1]) * 1000)


def neighbor(value: int, mapping: dict, tolerance: int) -> int | None:
    for offset in [0, *(delta for i in range(1, tolerance + 1) for delta in (-i, i))]:
        if value + offset in mapping:
            return value + offset
    return None


def decode_image(content: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def scene(root: Path, record: dict, pins: dict) -> tuple:
    video, fold = record["video_id"], record["fold"]
    url = f"{BASE}/{fold}/{video}"
    cache = root / "sources" / video
    trajectory, digest = cached_bytes(cache / "lowres_wide.traj", lambda: download(f"{url}/lowres_wide.traj"),
                                      pins.get("lowres_wide.traj"))
    hashes = {"lowres_wide.traj": digest}
    poses = {round(row[0] * 1000): row[1:] for row in np.loadtxt(io.BytesIO(trajectory))}
    with ExitStack() as stack:
        archives = {}
        filenames = {}

        def archive(kind):
            if kind not in archives:
                name = ASSETS[kind]
                local = cache / f"{name}.zip"
                source = local if local.is_file() else RangeArchive(f"{url}/{name}.zip")
                archives[kind] = stack.enter_context(zipfile.ZipFile(source))
            return archives[kind]

        for key, name in ASSETS.items():
            names = (file for file in pins if file.startswith(f"{name}/")) if pins else archive(key).namelist()
            prefix = f"{name}/{video}_"
            filenames[key] = {
                timestamp(n): n for n in names
                if n.startswith(prefix) and "/" not in n[len(prefix):] and n.endswith((".pincam", ".png"))
            }
        entries = []
        for clock in sorted(filenames["depth"]):
            matched = (neighbor(clock, poses, 5), neighbor(clock, filenames["intrinsics"], 1),
                       neighbor(clock, filenames["confidence"], 1))
            if all(value is not None for value in matched):
                entries.append((clock, *matched))
        if len(entries) < VIEWS:
            raise ValueError(f"Only {len(entries)} LiDAR frames with matching poses, confidence and intrinsics")

        def member(kind, clock):
            name = filenames[kind][clock]
            value, file_hash = cached_bytes(cache / name, lambda: archive(kind).read(name), pins.get(name))
            hashes[name] = file_hash
            return value

        selected = np.linspace(0, len(entries) - 1, VIEWS, dtype=int)
        views = []
        for index in selected:
            clock, pose_time, intrinsics_time, confidence_time = entries[index]
            depth = decode_image(member("depth", clock))
            confidence = decode_image(member("confidence", confidence_time))
            width, height, fx, fy, cx, cy = np.loadtxt(io.BytesIO(member("intrinsics", intrinsics_time)))
            if (depth is None or depth.dtype != np.uint16 or depth.shape != (height, width)
                    or confidence is None or confidence.dtype != np.uint8 or confidence.shape != depth.shape):
                raise ValueError(f"Unregistered depth, confidence or intrinsics at {clock} ms")
            pose = poses[pose_time]
            k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
            w2c = np.column_stack((Rotation.from_rotvec(pose[:3]).as_matrix(), pose[3:]))
            if not np.isfinite(k).all() or min(fx, fy) <= 0 or not np.isfinite(w2c).all():
                raise ValueError(f"Invalid camera calibration at {clock} ms")
            views.append(DATASET["View"](clock / 1000, Camera(k, w2c), np.where(confidence == 2, depth / 1000., 0)))
        crops, error = DATASET["prepare_scene"](views)
    if pins and hashes != pins:
        raise ValueError(f"Source members changed for pinned ARKitScenes video {video}")
    return crops, {"video_id": video, "official_fold": fold, "source_url": url,
                   "views": [view.time for view in views], "median_reprojection_m": error, "members": hashes}


def prepare(root: Path) -> None:
    body, _ = cached_bytes(root / "sources/metadata.csv", lambda: download(f"{BASE}/metadata.csv"), METADATA_SHA256)
    records = list(csv.DictReader(io.StringIO(body.decode())))
    visits: dict[str, set[str]] = defaultdict(set)
    for row in records:
        visits[row["visit_id"]].add(row["fold"])
    eligible = {}
    for row in sorted(records, key=lambda value: value["video_id"]):
        visit, fold = row["visit_id"], row["fold"]
        if (visit.isdigit() and visits[visit] == {fold} and row["sky_direction"] == "Up"
                and row["is_in_upsampling"] == "True" and row["is_in_threedod"] == "True"):
            eligible.setdefault(visit, row)
    pools = defaultdict(list)
    for visit, row in sorted(eligible.items(), key=lambda item: sha256(item[0].encode()).digest()):
        fold = row["fold"]
        if fold == "Training":
            split = "train"
        elif fold == "Validation":
            split = "validation" if int(visit) % 2 else "test"
        else:
            continue
        pools[split].append(row)

    output = root / "manifest.json"
    archived = json.loads(output.read_text())["arkitscenes"] if output.is_file() else {}
    previous = archived.get("checks", {})
    (root / "volumes").mkdir(parents=True, exist_ok=True)
    checks = {}
    failures = archived.get("skipped", {})
    rows = []
    counts: Counter = Counter()

    def consume(split: str, result: tuple, visit: str) -> None:
        crops, check = result
        checks[visit] = {**check, "split": split}
        print(f"ARKitScenes {split} visit {visit}: {len(crops)} crops, {check['median_reprojection_m']:.4f} m", flush=True)
        for index, crop in enumerate(crops):
            rows.append(DATASET["write_sample"](root, "arkitscenes", f"visit-{visit}", split, index, **crop))
        counts[split] += 1

    started = {split: 0 for split in QUOTAS}
    with ThreadPoolExecutor(max_workers=12) as workers:
        while True:
            jobs = []
            for split, target in QUOTAS.items():
                pool = pools[split]
                if previous:
                    pool = [row for row in pool if row["visit_id"] in previous]
                available = pool[started[split] : started[split] + target - counts[split]]
                started[split] += len(available)
                for row in available:
                    visit = row["visit_id"]
                    pins = previous.get(visit, {}).get("members", {})
                    jobs.append((split, visit, workers.submit(scene, root, row, pins)))
            if not jobs:
                break
            for split, visit, future in jobs:
                try:
                    consume(split, future.result(), visit)
                except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile) as error:
                    if previous:
                        raise
                    print(f"ARKitScenes {split} visit {visit}: skipped ({error})", flush=True)
                    failures[visit] = {"split": split, "error": str(error)}
            if all(counts[split] >= MINIMUM[split] for split in QUOTAS):
                break
            if sum(started.values()) >= 2 * sum(QUOTAS.values()):
                raise RuntimeError(f"Insufficient ARKitScenes visits after fixed retry budget: {dict(counts)}")

    if any(counts[split] < MINIMUM[split] for split in QUOTAS):
        raise RuntimeError(f"Insufficient ARKitScenes visits: {dict(counts)}")
    write_json(output, {"schema_version": 2, "source": "mixed", "samples": rows,
                        "arkitscenes": {"license": LICENSE, "metadata_sha256": METADATA_SHA256,
                                       "checks": checks, "skipped": failures}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    prepare(parser.parse_args().root)
