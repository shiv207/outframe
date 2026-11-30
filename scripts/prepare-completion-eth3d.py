"""Prepare private research occupancy crops from official ETH3D RGB-D archives."""

import argparse
import io
import runpy
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from outframe.scene import write_json

DATASET = runpy.run_path(str(Path(__file__).with_name("prepare-completion-data.py")))
REMOTE = runpy.run_path(str(Path(__file__).with_name("expand-completion-hypersim.py")))["RemoteZip"]
ARCHIVES = "https://eth3d.ethz.ch/data/slam/datasets"
SEQUENCES = {
    "desk_3": ("vicon-area", "train"),
    "sofa_1": ("vicon-area", "train"),
    "plant_scene_1": ("vicon-area", "train"),
    "table_3": ("vicon-area", "train"),
    "sfm_lab_room_1": ("sfm-lab-room", "test"),
    "sfm_lab_room_2": ("sfm-lab-room", "test"),
}


def prepare_sequence(name: str) -> tuple[list[dict], dict]:
    depth_url = f"{ARCHIVES}/{name}_rgbd.zip"
    mono_url = f"{ARCHIVES}/{name}_mono.zip"
    members = {}

    with zipfile.ZipFile(REMOTE(mono_url)) as mono, zipfile.ZipFile(REMOTE(depth_url)) as archive:
        mono_files = {Path(member).name: member for member in mono.namelist() if member.endswith(".txt")}
        frame_index = next(member for member in archive.namelist() if Path(member).name == "depth.txt")

        def read(source: zipfile.ZipFile, member: str) -> bytes:
            content = source.read(member)
            members[member] = sha256(content).hexdigest()
            return content

        fx, fy, cx, cy = np.loadtxt(io.BytesIO(read(mono, mono_files["calibration.txt"])))
        if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
            raise ValueError("Invalid depth intrinsics")
        k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        rows = np.loadtxt(io.BytesIO(read(mono, mono_files["groundtruth.txt"])))
        times, indices = np.unique(rows[:, 0], return_index=True)
        poses = rows[indices]
        rotations = Slerp(times, Rotation.from_quat(poses[:, 4:]))
        entries = []
        for line in read(archive, frame_index).decode().splitlines():
            if not line or line.startswith("#"):
                continue
            time, path = line.split()
            timestamp = float(time)
            index = int(np.searchsorted(times, timestamp))
            if index and index < len(times) and times[index] - times[index - 1] <= .12:
                entries.append((timestamp, str(Path(frame_index).parent / path)))
        count = DATASET["VIEW_COUNT"]
        if len(entries) < count:
            raise ValueError(f"Only {len(entries)} frames have nearby reference poses")
        views = []
        for i in np.linspace(0, len(entries) - 1, count, dtype=int):
            timestamp, member = entries[i]
            depth = cv2.imdecode(np.frombuffer(read(archive, member), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
                raise ValueError(f"Invalid depth image {member}")
            center = np.array([np.interp(timestamp, times, axis) for axis in poses[:, 1:4].T])
            calibration = DATASET["camera"](k, rotations(timestamp).as_matrix(), center)
            views.append(DATASET["View"](timestamp, calibration, depth / 5000.))
    samples, error = DATASET["prepare_scene"](views)
    return samples, {"depth_url": depth_url, "mono_url": mono_url, "members": members,
                     "median_reprojection_m": error}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (args.root / "volumes").mkdir(parents=True, exist_ok=True)
    checks, rows = {}, []
    with ThreadPoolExecutor(max_workers=6) as workers:
        jobs = [(name, workers.submit(prepare_sequence, name)) for name in SEQUENCES]
        for index, (name, job) in enumerate(jobs):
            scene, split = SEQUENCES[name]
            try:
                samples, check = job.result()
            except (OSError, KeyError, ValueError, StopIteration, zipfile.BadZipFile) as error:
                print(f"{name} failed: {error}", flush=True)
                checks[name] = {"scene_id": scene, "split": split, "error": str(error)}
                continue
            checks[name] = {"scene_id": scene, "split": split, **check}
            error = check["median_reprojection_m"]
            print(f"{name} {split}: {len(samples)} crops, {error:.4f} m pose/depth reprojection", flush=True)
            for offset, sample in enumerate(samples):
                rows.append(DATASET["write_sample"](
                    args.root, "eth3d", scene, split, DATASET["CROPS_PER_SCENE"] * index + offset,
                    **sample, sequence=name,
                ))
    if {row["split"] for row in rows} != {"train", "test"}:
        raise RuntimeError("ETH3D needs valid crops from both the Vicon area and the separate SfM lab")
    write_json(args.root / "manifest.json", {
        "schema_version": 2, "source": "mixed", "samples": rows, "eth3d": checks,
    })


if __name__ == "__main__":
    main()
