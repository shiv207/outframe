"""Synthetic indoor occupancy completion research. Independent of reconstruction."""

from __future__ import annotations

import json
import math
import resource
import sys
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset

CAPTURE_PATTERNS = ("single", "stationary", "rotation", "translation", "handheld", "wide")
SPLITS = ("train", "validation", "test")
SOURCE_DATASETS = {"scannetpp", "hypersim", "hm3d", "structured3d"}
CHECKPOINT_VERSION = 1
INPUT_CHANNELS = ("partial_occupancy", "observed_free", "visible", "structural_prior")

Mask = NDArray[np.bool_]
Vectors = NDArray[np.float64]


@dataclass(frozen=True)
class CompletionSample:
    target: Mask
    valid: Mask
    partial: Mask
    free: Mask
    structural_prior: Mask

    @property
    def unknown(self) -> Mask:
        return ~(self.partial | self.free)


@dataclass(frozen=True)
class TrainConfig:
    grid_size: int = 16
    width: int = 8
    train_scenes: int = 18
    validation_scenes: int = 6
    test_scenes: int = 6
    batch_size: int = 3
    epochs: int = 12
    cpu_threads: int = 2
    seed: int = 73
    device: str = "cpu"
    learning_rate: float = 0.003
    positive_weight: float = 1.8
    occupancy_weight: float = 1.0
    surface_weight: float = 0.15
    free_weight: float = 0.5
    preservation_weight: float = 0.5
    output_dir: str = "artifacts/training/synthetic-smoke"
    manifest: str = ""

    def __post_init__(self) -> None:
        integers = (
            self.grid_size,
            self.width,
            self.train_scenes,
            self.validation_scenes,
            self.test_scenes,
            self.batch_size,
            self.epochs,
            self.cpu_threads,
        )
        if any(type(value) is not int or value <= 0 for value in integers):
            raise ValueError(
                "Grid, width, split sizes, batch size, epochs and threads must be positive integers"
            )
        if self.grid_size < 8 or self.grid_size % 4:
            raise ValueError("grid_size must be a multiple of 4 and at least 8")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if (
            not isinstance(self.output_dir, str)
            or not self.output_dir
            or not isinstance(self.manifest, str)
        ):
            raise ValueError(
                "output_dir and manifest must be paths, with an empty manifest for synthetic data"
            )
        weights = (
            self.occupancy_weight,
            self.surface_weight,
            self.free_weight,
            self.preservation_weight,
        )
        numbers = (*weights, self.learning_rate, self.positive_weight)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
            raise ValueError("learning_rate and loss weights must be finite numbers")
        if min(weights) < 0 or not any(weights) or min(self.learning_rate, self.positive_weight) <= 0:
            raise ValueError(
                "learning_rate and positive_weight must be positive; loss weights must be nonnegative with at least one positive weight"
            )


def ray_observations(
    target: Mask, valid: Mask, origin: Vectors, directions: Vectors
) -> tuple[Mask, Mask]:
    """Traverse XYZ voxels from a shared camera origin to first hit or invalid data."""
    occupied = np.zeros_like(target)
    free = np.zeros_like(target)
    steps = np.sign(directions).astype(int)
    floor = np.floor(origin).astype(int)
    cells = floor - ((steps < 0) & (origin == floor))
    next_boundary = cells + (steps > 0)
    delta = np.divide(1, np.abs(directions), out=np.full_like(directions, np.inf), where=steps != 0)
    distance = np.divide(
        next_boundary - origin, directions, out=np.full_like(directions, np.inf), where=steps != 0
    )
    active = np.any(steps != 0, axis=1)
    bounds = np.array(target.shape)
    while np.any(active):
        active &= ((cells >= 0) & (cells < bounds)).all(axis=1)
        active[active] = valid[tuple(cells[active].T)]
        observed = np.flatnonzero(active)
        hit = target[tuple(cells[observed].T)]
        occupied[tuple(cells[observed[hit]].T)] = True
        free[tuple(cells[observed[~hit]].T)] = True
        active[observed[hit]] = False
        next_step = distance[active]
        advance = np.isclose(next_step, next_step.min(axis=1, keepdims=True), rtol=1e-12, atol=1e-12)
        cells[active] += np.where(advance, steps[active], 0)
        distance[active] += np.where(advance, delta[active], 0)
    return occupied, free


def _structural_prior(partial: Mask, free: Mask) -> Mask:
    prior = np.zeros_like(partial)
    support = max(4, partial.shape[0] ** 2 // 10)
    for axis in range(3):
        planes = np.moveaxis(partial, axis, 0)
        projected = np.moveaxis(prior, axis, 0)
        for index, plane in enumerate(planes):
            if plane.sum() < support:
                continue
            rows, cols = np.nonzero(plane)
            if min(np.ptp(rows), np.ptp(cols)) < 2:
                continue
            projected[index, rows.min() : rows.max() + 1, cols.min() : cols.max() + 1] = True
    return prior & ~free


def _camera_rays(yaw_degrees: float, resolution: int) -> Vectors:
    yaw = math.radians(yaw_degrees)
    pitch = math.radians(-9)
    forward = np.array(
        [math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)]
    )
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    up = np.cross(forward, right)
    horizontal = (2 * (np.arange(resolution) + 0.5) / resolution - 1) * math.tan(math.radians(39))
    plane_x, plane_y = np.meshgrid(horizontal, 0.77 * horizontal)
    return forward + plane_x.reshape(-1, 1) * right + plane_y.reshape(-1, 1) * up


def _capture_offsets(pattern: str) -> tuple[tuple[float, float, float, float], ...]:
    # Relative translation (room width fractions) and yaw in degrees.
    still = (0.0, 0.0, 0.0, 0.0)
    patterns = {
        "single": (still,),
        "stationary": (still,) * 4,
        "rotation": tuple((0.0, 0.0, 0.0, yaw) for yaw in (-24, -12, 0, 12, 24)),
        "translation": ((-0.12, 0.0, -0.1, 0), still, (0.12, 0.0, 0.1, 0)),
        "handheld": (
            (-0.14, 0.03, 0.01, -20),
            (-0.04, -0.02, 0.07, -7),
            still,
            (0.06, 0.05, -0.08, 12),
            (0.1, -0.01, 0.12, 25),
        ),
        "wide": tuple((0.0, 0.0, 0.0, yaw) for yaw in range(0, 360, 45)),
    }
    return patterns[pattern]


def synthetic_scene(grid_size: int, seed: int, scene_id: int, pattern: str) -> CompletionSample:
    rng = np.random.default_rng(np.random.SeedSequence([seed, scene_id]))
    low = np.array([rng.integers(0, grid_size // 6 + 1), 0, rng.integers(1, grid_size // 6 + 1)])
    high = np.array(
        [
            rng.integers(grid_size - grid_size // 6, grid_size),
            rng.integers(grid_size * 3 // 4, grid_size + 1),
            rng.integers(grid_size - grid_size // 6, grid_size + 1),
        ]
    )
    valid = np.zeros((grid_size,) * 3, dtype=bool)
    valid[tuple(slice(start, stop) for start, stop in zip(low, high, strict=True))] = True
    target = valid.copy()
    target[tuple(slice(start + 1, stop - 1) for start, stop in zip(low, high, strict=True))] = False

    # Furniture follows a perimeter row so the camera path stays in the room interior.
    for _ in range(int(rng.integers(2, 5))):
        width, depth = rng.integers(1, max(2, grid_size // 4), size=2)
        height = int(rng.integers(2, max(3, grid_size // 3)))
        x = int(rng.integers(low[0] + 1, high[0] - width))
        z = low[2] + 1 if rng.random() < 0.5 else high[2] - 1 - depth
        top = min(low[1] + 1 + height, high[1] - 1)
        if rng.random() < 0.5 and min(width, depth) > 1:
            target[x : x + width, top - 1, z : z + depth] = True
            for leg_x in (x, x + width - 1):
                for leg_z in (z, z + depth - 1):
                    target[leg_x, low[1] + 1 : top - 1, leg_z] = True
        else:
            target[x : x + width, low[1] + 1 : top, z : z + depth] = True

    center = (low + high) / 2 + 0.03 * (high - low)
    heading = float(rng.uniform(-180, 180))
    partial = np.zeros_like(target)
    free = np.zeros_like(target)
    for dx, dy, dz, yaw in _capture_offsets(pattern):
        origin = center + (high - low) * np.array([dx, dy, dz])
        if target[tuple(origin.astype(int))]:
            origin = center
        observed, traversed = ray_observations(
            target, valid, origin, _camera_rays(heading + yaw, grid_size)
        )
        partial |= observed
        free |= traversed
    return CompletionSample(target, valid, partial, free, _structural_prior(partial, free))


class _SyntheticDataset(Dataset[CompletionSample]):
    def __init__(self, size: int, seed: int, scene_ids: range) -> None:
        self.size = size
        self.seed = seed
        self.scene_ids = scene_ids

    def __len__(self) -> int:
        return len(self.scene_ids)

    def __getitem__(self, index: int) -> CompletionSample:
        scene_id = self.scene_ids[index]
        pattern = CAPTURE_PATTERNS[scene_id % len(CAPTURE_PATTERNS)]
        return synthetic_scene(self.size, self.seed, scene_id, pattern)


class _ManifestDataset(Dataset[CompletionSample]):
    def __init__(self, files: list[Path], grid_size: int) -> None:
        self.files = files
        self.grid_size = grid_size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> CompletionSample:
        file = self.files[index]
        with np.load(file, allow_pickle=False) as archive:
            names = ("target", "valid", "partial", "free")
            if any(name not in archive for name in names):
                raise ValueError(f"{file} must contain target, valid, partial and free")
            target, valid, partial, free = (archive[name] for name in names)
        if any(
            array.shape != (self.grid_size,) * 3 or array.dtype != np.bool_
            for array in (target, valid, partial, free)
        ):
            raise ValueError(f"{file} masks must be boolean XYZ grids matching grid_size")
        if np.any(partial & free) or np.any(valid & ((partial & ~target) | (free & target))):
            raise ValueError(f"{file} contains contradictory observations")
        return CompletionSample(target, valid, partial, free, _structural_prior(partial, free))


def load_manifest(path: Path, grid_size: int) -> dict[str, Dataset[CompletionSample]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("Expected a version 1 occupancy dataset manifest")
    source = document.get("source")
    if not isinstance(source, str) or source not in SOURCE_DATASETS:
        raise ValueError(f"Manifest source must be one of {', '.join(sorted(SOURCE_DATASETS))}")
    if not isinstance(document.get("samples"), list):
        raise ValueError("Manifest samples must be a list")
    files: dict[str, list[Path]] = {split: [] for split in SPLITS}
    scene_splits: dict[str, str] = {}
    file_splits: dict[Path, str] = {}
    directory = path.resolve().parent
    for record in document["samples"]:
        if not isinstance(record, dict):
            raise ValueError("Every manifest sample must specify scene_id, split and path")
        scene, split, name = (record.get(key) for key in ("scene_id", "split", "path"))
        if not isinstance(scene, str) or not scene or split not in SPLITS or not isinstance(name, str):
            raise ValueError("Every manifest sample needs a scene_id, known split and relative path")
        file = (directory / name).resolve()
        if Path(name).is_absolute() or not file.is_relative_to(directory) or file.suffix != ".npz":
            raise ValueError(
                "Sample .npz files must be relative to and stay inside the manifest directory"
            )
        if (
            scene_splits.setdefault(scene, split) != split
            or file_splits.setdefault(file, split) != split
        ):
            raise ValueError(f"Scene or sample appears in multiple splits: {scene}")
        if not file.is_file():
            raise ValueError(f"Sample file does not exist: {file}")
        files[split].append(file)
    return {split: _ManifestDataset(files[split], grid_size) for split in SPLITS}


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(1, out_channels),
        nn.SiLU(),
        nn.Conv3d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(1, out_channels),
        nn.SiLU(),
    )


class CompletionUNet(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.encoder = _conv_block(len(INPUT_CHANNELS), width)
        self.encoder_deep = _conv_block(width, width * 2)
        self.bottleneck = _conv_block(width * 2, width * 4)
        self.up_deep = nn.ConvTranspose3d(width * 4, width * 2, 2, stride=2)
        self.decoder_deep = _conv_block(width * 4, width * 2)
        self.up = nn.ConvTranspose3d(width * 2, width, 2, stride=2)
        self.decoder = _conv_block(width * 2, width)
        self.output = nn.Conv3d(width, 1, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        shallow = self.encoder(inputs)
        deep = self.encoder_deep(F.max_pool3d(shallow, 2))
        center = self.bottleneck(F.max_pool3d(deep, 2))
        decoded_deep = self.decoder_deep(torch.cat((self.up_deep(center), deep), dim=1))
        decoded = self.decoder(torch.cat((self.up(decoded_deep), shallow), dim=1))
        return self.output(decoded)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def completion_loss(
    logits: Tensor, inputs: Tensor, target: Tensor, valid: Tensor, cfg: TrainConfig
) -> Tensor:
    observed, free, visible = (inputs[:, index : index + 1].bool() for index in range(3))
    unknown = valid & ~visible
    neighbor_free = F.max_pool3d((valid & ~target).to(logits.dtype), 3, stride=1, padding=1).bool()
    surface = unknown & target & neighbor_free
    occupancy_bce = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction="none")
    return (
        cfg.occupancy_weight
        * _masked_mean(occupancy_bce * torch.where(target, cfg.positive_weight, 1), unknown)
        + cfg.surface_weight * _masked_mean(F.softplus(-logits), surface)
        + cfg.free_weight * _masked_mean(F.softplus(logits), free)
        + cfg.preservation_weight * _masked_mean(F.softplus(-logits), observed)
    )


def _batch(
    dataset: Dataset[CompletionSample], indices: list[int], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    samples = [dataset[index] for index in indices]
    inputs = np.stack([np.stack((s.partial, s.free, ~s.unknown, s.structural_prior)) for s in samples])
    target = np.stack([s.target for s in samples])[:, None]
    valid = np.stack([s.valid for s in samples])[:, None]
    return (
        torch.as_tensor(inputs, dtype=torch.float32, device=device),
        torch.as_tensor(target, device=device),
        torch.as_tensor(valid, device=device),
    )


@torch.inference_mode()
def _evaluate(
    model: CompletionUNet, dataset: Dataset[CompletionSample], cfg: TrainConfig, device: torch.device
) -> dict[str, float | int | None]:
    model.eval()
    loss_total = brier = 0.0
    intersection = union = free_total = violations = occupied_total = preserved = unknown_total = 0
    for start in range(0, len(dataset), cfg.batch_size):
        indices = list(range(start, min(start + cfg.batch_size, len(dataset))))
        inputs, target, valid = _batch(dataset, indices, device)
        logits = model(inputs)
        loss_total += completion_loss(logits, inputs, target, valid, cfg).item() * len(indices)
        probability = logits.sigmoid()
        predicted = probability >= 0.5
        unknown = valid & ~inputs[:, 2:3].bool()
        free = inputs[:, 1:2].bool()
        observed = inputs[:, 0:1].bool()
        intersection += int((unknown & predicted & target).sum())
        union += int((unknown & (predicted | target)).sum())
        brier += float(((probability - target.to(probability.dtype)).square() * unknown).sum())
        unknown_total += int(unknown.sum())
        violations += int((predicted & free).sum())
        free_total += int(free.sum())
        preserved += int((predicted & observed).sum())
        occupied_total += int(observed.sum())
    return {
        "loss": loss_total / len(dataset),
        "unknown_iou": intersection / union if union else None,
        "unknown_brier": brier / unknown_total if unknown_total else None,
        "unknown_valid_voxels": unknown_total,
        "observed_free_violation_rate": violations / free_total if free_total else None,
        "observed_surface_recall": preserved / occupied_total if occupied_total else None,
    }


def _atomic_write(path: Path, writer: Callable[[Path], object]) -> None:
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (
        checkpoint.get("schema_version") != CHECKPOINT_VERSION
        or tuple(checkpoint["input_channels"]) != INPUT_CHANNELS
    ):
        raise ValueError("Incompatible occupancy completion checkpoint schema")
    return checkpoint


def load_completion_model(path: Path, device: str = "cpu") -> tuple[CompletionUNet, dict[str, Any]]:
    checkpoint = _read_checkpoint(path, device)
    model = CompletionUNet(checkpoint["configuration"]["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    metadata = {
        name: checkpoint[name]
        for name in ("configuration", "completed_epochs", "input_channels", "data", "schema_version")
    }
    return model.eval(), metadata


def _datasets(cfg: TrainConfig) -> tuple[dict[str, Dataset[CompletionSample]], dict[str, Any]]:
    if cfg.manifest:
        manifest = Path(cfg.manifest)
        datasets = load_manifest(manifest, cfg.grid_size)
        if any(not len(dataset) for dataset in datasets.values()):
            raise ValueError("The manifest requires nonempty train, validation and test splits")
        content = manifest.read_bytes()
        return datasets, {
            "kind": "local_manifest",
            "path": str(manifest.resolve()),
            "source": json.loads(content)["source"],
            "manifest_sha256": sha256(content).hexdigest(),
        }
    datasets = {}
    start = 0
    bounds = {}
    for split, count in zip(
        SPLITS, (cfg.train_scenes, cfg.validation_scenes, cfg.test_scenes), strict=True
    ):
        datasets[split] = _SyntheticDataset(cfg.grid_size, cfg.seed, range(start, start + count))
        bounds[split] = [start, start + count]
        start += count
    return datasets, {
        "kind": "synthetic",
        "scene_id_intervals": bounds,
        "capture_patterns": list(CAPTURE_PATTERNS),
    }


def _train(cfg: TrainConfig, resume: Path | None) -> dict[str, Any]:
    device = torch.device(cfg.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA training requested but PyTorch reports no available CUDA device")
        torch.cuda.reset_peak_memory_stats(device)
    torch.random.default_generator.manual_seed(cfg.seed)
    datasets, data = _datasets(cfg)
    setup = asdict(cfg)
    model = CompletionUNet(cfg.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    history: list[dict[str, Any]] = []
    output = Path(cfg.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    if resume is not None:
        checkpoint = _read_checkpoint(resume, device)
        allowed_changes = {"epochs", "output_dir", "cpu_threads"}
        if data != checkpoint["data"] or any(
            value != checkpoint["configuration"].get(key)
            for key, value in setup.items()
            if key not in allowed_changes
        ):
            raise ValueError("Resume configuration differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        if cfg.epochs <= checkpoint["completed_epochs"]:
            raise ValueError("epochs must exceed the checkpoint's completed epoch count")

    training = datasets["train"]
    for epoch in range(len(history), cfg.epochs):
        model.train()
        indices = (
            np.random.default_rng(np.random.SeedSequence([cfg.seed, epoch]))
            .permutation(len(training))
            .tolist()
        )
        total = gradient_total = 0.0
        steps = 0
        for start in range(0, len(indices), cfg.batch_size):
            group = indices[start : start + cfg.batch_size]
            inputs, target, valid = _batch(training, group, device)
            optimizer.zero_grad(set_to_none=True)
            loss = completion_loss(model(inputs), inputs, target, valid, cfg)
            loss.backward()
            norm = nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
            if not torch.isfinite(norm) or not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss or gradient")
            optimizer.step()
            total += loss.item() * len(group)
            gradient_total += norm.item()
            steps += 1
        validation = _evaluate(model, datasets["validation"], cfg, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total / len(training),
                "gradient_l2": gradient_total / steps,
                "validation": validation,
            }
        )
        payload = {
            "schema_version": CHECKPOINT_VERSION,
            "input_channels": list(INPUT_CHANNELS),
            "configuration": setup,
            "data": data,
            "completed_epochs": epoch + 1,
            "history": history,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        _atomic_write(checkpoint_path, lambda path: torch.save(payload, path))

    summary: dict[str, Any] = {
        "configuration": setup,
        "data": data,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "torch_version": str(torch.__version__),
        "completed_epochs": cfg.epochs,
        "history": history,
        "test": _evaluate(model, datasets["test"], cfg, device),
        "memory": {
            "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
        },
        "checkpoint": str(checkpoint_path),
    }
    _atomic_write(
        output / "metrics.json",
        lambda path: path.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        ),
    )
    return summary


def train(config_path: Path, *, resume: Path | None = None) -> dict[str, Any]:
    with config_path.open("rb") as handle:
        table = tomllib.load(handle)
    if set(table) != {"training"} or not isinstance(table["training"], dict):
        raise ValueError("Expected a single [training] TOML table")
    try:
        config = TrainConfig(**table["training"])
    except TypeError as error:
        raise ValueError(f"Unknown training setting: {error}") from error
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(config.cpu_threads)
    try:
        with torch.random.fork_rng(devices=[]):
            return _train(config, resume)
    finally:
        torch.set_num_threads(previous_threads)
