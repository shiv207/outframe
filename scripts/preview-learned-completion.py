"""Open a checkpoint's occupancy predictions as a separate local viewer job."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from outframe.api import JobStore, _now
from outframe.scene import ARTIFACT_TYPES, read_scene, write_json, write_mesh
from outframe.spatial import Grid
from outframe.training import _structural_prior, load_completion_model

PREDICTION_THRESHOLD = .90
EVIDENCE_RADIUS = 2


def learned_mask(grid: Grid, up: np.ndarray, model, size: int) -> tuple[np.ndarray, dict]:
    """Infer over one Y-up cube and map only positive predictions to unknown cells."""
    up = up / np.linalg.norm(up)
    right = np.eye(3)[np.argmin(abs(up))]
    right -= (right @ up) * up
    right /= np.linalg.norm(right)
    basis = np.stack((right, up, np.cross(right, up)))
    dense_indices = np.indices(grid.shape, dtype=np.int32).reshape(3, -1).T
    xyz = grid.centers(dense_indices) @ basis.T
    step = float(np.ptp(xyz, axis=0).max() / (size - 2))
    low = (xyz.max(axis=0) + xyz.min(axis=0) - size * step) * .5
    indices = np.floor((xyz - low) / step).astype(np.int32)
    keys = np.ravel_multi_index(indices.T, (size,) * 3)
    observed = grid.surface.ravel() > 0
    free = grid.free.ravel() > 0
    sparse_surface = np.zeros(size**3, dtype=bool)
    sparse_free = np.zeros_like(sparse_surface)
    sparse_surface[keys[observed]] = True
    sparse_free[keys[free]] = True
    partial = sparse_surface.reshape((size,) * 3)
    known_free = sparse_free.reshape(partial.shape) & ~partial
    visible = partial | known_free
    inputs = np.stack((partial, known_free, visible, _structural_prior(partial, known_free)))
    with torch.inference_mode():
        probability = model(torch.from_numpy(inputs[None].astype(np.float32)))[0, 0].sigmoid().numpy()
    if not np.isfinite(probability).all():
        raise ValueError("Learned completion returned nonfinite occupancy scores")
    raw = probability >= PREDICTION_THRESHOLD
    allowed = ~visible & (distance_transform_edt(~partial) <= EVIDENCE_RADIUS)
    inferred = (raw & allowed).ravel()[keys] & ~(observed | free)
    return inferred.reshape(grid.shape), {
        "coarse_cell_relative": step, "coarse_grid_size": size,
        "threshold": PREDICTION_THRESHOLD, "evidence_radius_coarse_cells": EVIDENCE_RADIUS,
        "raw_coarse_occupied": int(raw.sum()), "coarse_predictions_kept": int((raw & allowed).sum()),
    }


def exposed_faces(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    filled = grid.inferred.astype(bool)
    vertices = []
    for axis in range(3):
        tangent = [i for i in range(3) if i != axis]
        for direction in (-1, 1):
            neighbor = np.roll(filled, -direction, axis=axis)
            boundary = [slice(None)] * 3
            boundary[axis] = -1 if direction > 0 else 0
            neighbor[tuple(boundary)] = False
            faces = np.argwhere(filled & ~neighbor)
            corners = np.zeros((4, 3), dtype=int)
            corners[:, axis] = int(direction > 0)
            corners[:, tangent] = [[0, 0], [1, 0], [1, 1], [0, 1]]
            vertices.append(grid.origin + (faces[:, None, :] + corners) * grid.cell)
    vertices = np.concatenate(vertices).reshape(-1, 3)
    triangles = np.arange(0, len(vertices), 4)[:, None, None] + np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, triangles.reshape(-1, 3)


def export_preview(source: Path, output: Path, checkpoint: Path) -> dict:
    manifest = read_scene(source)
    if manifest["quality"] != "reconstructed" or manifest["scale"] != "relative":
        raise ValueError("A reconstructed relative-scale scene is required")
    with np.load(source / "occupancy.npz", allow_pickle=False) as archive:
        evidence = dict(archive)
    grid = Grid(evidence["origin"], float(evidence["cell"]), evidence["state"].shape)
    grid.surface = evidence["observed_surface_count"]
    grid.free = evidence["observed_free_count"]
    started = perf_counter()
    model, metadata = load_completion_model(checkpoint)
    size = metadata["configuration"]["grid_size"]
    torch.set_num_threads(min(2, torch.get_num_threads()))
    mask, run = learned_mask(grid, np.asarray(manifest["up"], dtype=float), model, size)
    grid.inferred = mask.astype(np.uint8)
    evidence.update(state=grid.state, inferred=grid.inferred)
    assets = manifest["artifacts"]
    for name in assets:
        if name not in {"occupancy.npz", "occupancy.bin", "inferred.glb"}:
            shutil.copyfile(source / name, output / name)
    np.savez_compressed(output / "occupancy.npz", **evidence)
    evidence["state"].tofile(output / "occupancy.bin")
    assets.pop("inferred.glb", None)
    if mask.any():
        write_mesh(output / "inferred.glb", *exposed_faces(grid))
        assets["inferred.glb"] = ARTIFACT_TYPES["inferred.glb"]
    metrics = manifest["metrics"]
    counts = np.bincount(evidence["state"].ravel(), minlength=4)
    metrics["voxels"] = dict(zip(("unknown", "free", "surface", "inferred"), counts.tolist(), strict=True))
    metrics["free_space_violations"] = int((mask & (grid.free > 0)).sum())
    metrics["observed_surface_conflicts"] = int((mask & (grid.surface > 0)).sum())
    metrics["artifact_bytes"] = {name: (output / name).stat().st_size for name in assets}
    with checkpoint.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    epoch = metadata["completed_epochs"]
    manifest["warnings"].append(
        f"Experimental learned completion, epoch {epoch}. The Inferred layer shows model guesses."
    )
    manifest["learned_completion_preview"] = {
        "epoch": epoch, "checkpoint_sha256": sha, **run, "seconds": round(perf_counter() - started, 3),
    }
    write_json(output / "scene.json", manifest)
    return manifest


def publish(root: Path, source_id: str, checkpoint: Path) -> None:
    store = JobStore(root.resolve())
    job = store.get(source_id)
    if job.state != "completed":
        raise ValueError("Choose a completed reconstruction for the preview")
    job_id = uuid4().hex
    source = store.jobs / source_id
    target = store.jobs / job_id
    with store.connect() as db:
        row = db.execute("SELECT input_name, settings, quality FROM jobs WHERE id = ?", (source_id,)).fetchone()
    with TemporaryDirectory(prefix=".learned-", dir=store.jobs) as temporary:
        staging = Path(temporary) / job_id
        scene = staging / "scene"
        scene.mkdir(parents=True)
        manifest = export_preview(source / "scene", scene, checkpoint)
        shutil.copyfile(source / row["input_name"], staging / row["input_name"])
        staging.rename(target)
        try:
            with store.connect(write=True) as db:
                epoch = manifest["learned_completion_preview"]["epoch"]
                now = _now()
                db.execute("""INSERT INTO jobs
                    (id, filename, input_name, settings, state, quality, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'completed', ?, ?, ?)""",
                    (job_id, f"Room - learned preview (epoch {epoch})", row["input_name"],
                     row["settings"], row["quality"], now, now))
        except Exception:
            shutil.rmtree(target)
            raise
    print(job_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", type=Path, required=True)
    parser.add_argument("--job", required=True, help="Completed source job ID")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    publish(args.server_root, args.job, args.checkpoint)
