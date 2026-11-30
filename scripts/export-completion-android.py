"""Export a completion checkpoint and verify its ONNX Runtime CPU outputs."""

import argparse
import json
from collections import defaultdict
from hashlib import file_digest
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from outframe.scene import write_json
from outframe.training import (
    INPUT_CHANNELS,
    _batch,
    load_completion_model,
    load_manifest,
    synthetic_scene,
)

OPSET = 17
ORT_VERSION = "1.23.2"
INPUT = "observations"
OUTPUT = "occupancy_logits"
THRESHOLD = 0.90
EVIDENCE_RADIUS = 2
PROBABILITY_ATOL = 5e-4


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verification_samples(dataset, limit: int):
    rows = defaultdict(list)
    for index, sample in enumerate(dataset.samples):
        rows[sample.source].append((index, sample))
    for source_samples in rows.values():
        # Verify more than one layout before taking a second crop of a room.
        seen = set()
        by_scene, repeats = [], []
        for index, sample in source_samples:
            (repeats if sample.scene in seen else by_scene).append((index, sample))
            seen.add(sample.scene)
        yield from (by_scene + repeats)[:limit]


def parity(model, runtime, inputs: torch.Tensor, valid: torch.Tensor) -> tuple[np.ndarray, dict]:
    with torch.inference_mode():
        expected = model(inputs).numpy()
    features = inputs.numpy()
    observed, free, visible = features[0, :3].astype(bool)
    actual = runtime.run([OUTPUT], {INPUT: features})[0]
    if actual.shape != expected.shape or actual.dtype != np.float32:
        raise ValueError(f"Bad runtime output shape or dtype: {actual.shape}, {actual.dtype}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Completion model returned nonfinite logits")
    actual_probability = expit(actual[0, 0])
    expected_probability = expit(expected[0, 0])
    np.testing.assert_allclose(actual_probability, expected_probability, atol=PROBABILITY_ATOL, rtol=0)

    allowed = ~visible & observed.any() & (distance_transform_edt(~observed) <= EVIDENCE_RADIUS)
    threshold_logit = log(THRESHOLD / (1 - THRESHOLD))
    raw = actual[0, 0] >= threshold_logit
    threshold_changes = raw != (expected[0, 0] >= threshold_logit)
    near_threshold = np.abs(expected_probability - THRESHOLD) <= PROBABILITY_ATOL
    if np.any(threshold_changes & allowed & ~near_threshold):
        raise ValueError("Inferred predictions changed outside the probability tolerance")
    inferred = raw & allowed
    surface_overlap = int((inferred & observed).sum())
    free_overlap = int((inferred & free).sum())
    if surface_overlap or free_overlap:
        raise ValueError("Inferred output intersects observed evidence")
    unknown_valid = valid.numpy()[0, 0] & ~visible
    return expected, {
        "max_absolute_logit_error": float(np.max(np.abs(actual - expected))),
        "max_absolute_probability_error": float(
            np.max(np.abs(actual_probability - expected_probability))
        ),
        "valid_unknown_voxels": int(unknown_valid.sum()),
        "valid_unknown_class_changes_at_0_5": int(
            (unknown_valid & ((actual[0, 0] >= 0) != (expected[0, 0] >= 0))).sum()
        ),
        "unknown_class_changes_at_0_9": int((threshold_changes & ~visible).sum()),
        "inferred_class_changes_at_0_9": int((threshold_changes & allowed).sum()),
        "allowed_voxels_within_threshold_tolerance": int((near_threshold & allowed).sum()),
        "inferred_voxels_with_evidence_mask": int(inferred.sum()),
        "inferred_voxels_overlapping_observed_surface": surface_overlap,
        "inferred_voxels_overlapping_observed_free": free_overlap,
    }


def export(checkpoint: Path, manifest: Path, split: str, output: Path, samples_per_source: int) -> dict:
    if ort.__version__ != ORT_VERSION:
        raise ValueError(
            f"Install onnxruntime=={ORT_VERSION} for parity with the pinned Android runtime"
        )
    if output.exists():
        raise ValueError(f"Choose a fresh Android export directory: {output}")
    model, metadata = load_completion_model(checkpoint)
    size = metadata["configuration"]["grid_size"]
    dataset = load_manifest(manifest, size)[split]
    checked = list(verification_samples(dataset, samples_per_source))
    if not checked:
        raise ValueError(f"Android export needs a nonempty {split} split for parity checks")
    model.eval()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    cpu = torch.device("cpu")
    input_shape = [1, len(INPUT_CHANNELS), size, size, size]
    output_shape = [1, 1, size, size, size]
    contract = {
        "schema_version": 1,
        "model": "Outframe CompletionUNet",
        "checkpoint_epoch": metadata["completed_epochs"],
        "checkpoint_sha256": digest(checkpoint),
        "model_file": "completion.onnx",
        "opset": OPSET,
        "android": {
            "maven": f"com.microsoft.onnxruntime:onnxruntime-android:{ORT_VERSION}",
            "execution_provider": "CPUExecutionProvider",
        },
        "layout": "NCXYZ, row-major, Y up",
        "scale": "relative",
        "input": {
            "name": INPUT,
            "shape": input_shape,
            "dtype": "float32",
            "channels": list(INPUT_CHANNELS),
        },
        "output": {"name": OUTPUT, "shape": output_shape, "dtype": "float32", "units": "logits"},
        "preprocessing": {
            "channel_values": [0, 1],
            "visible": "partial_occupancy OR observed_free",
            "structural_prior": "Derive the planar prior with outframe.training._structural_prior.",
        },
        "postprocessing": {
            "probability": "sigmoid(occupancy_logits)",
            "inferred_minimum_probability": THRESHOLD,
            "maximum_distance_from_observed_surface_in_grid_cells": EVIDENCE_RADIUS,
            "distance": "Euclidean distance in the model grid",
            "preserve_visible": True,
            "leave_other_cells_unknown": True,
        },
        "scope": "Occupancy completion from prepared evidence grids",
        "smoke_fixture": {
            "source": "procedural room",
            "input": "smoke-input.f32",
            "expected_logits": "smoke-logits.f32",
            "encoding": "row-major little-endian float32",
            "absolute_probability_tolerance": PROBABILITY_ATOL,
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        destination = staged / "completion.onnx"
        example = torch.zeros(input_shape, dtype=torch.float32)
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (example,),
                destination,
                input_names=[INPUT],
                output_names=[OUTPUT],
                opset_version=OPSET,
                dynamo=False,
                external_data=False,
            )
        graph = onnx.load(destination)
        onnx.helper.set_model_props(graph, {"outframe.completion.contract": json.dumps(contract)})
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, destination)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        runtime = ort.InferenceSession(str(destination), options, providers=["CPUExecutionProvider"])
        if (
            runtime.get_inputs()[0].shape != input_shape
            or runtime.get_outputs()[0].shape != output_shape
        ):
            raise ValueError("Runtime model shapes do not match the Android tensor contract")

        evidence = []
        for index, sample in checked:
            inputs, _, valid = _batch(dataset, [index], cpu)
            _, metrics = parity(model, runtime, inputs, valid)
            evidence.append(
                {"source": sample.source, "scene": sample.scene, "sample": sample.file.name, **metrics}
            )

        fixture = [synthetic_scene(size, 91139, 7, "handheld")]
        inputs, _, valid = _batch(fixture, [0], cpu)
        expected, fixture_metrics = parity(model, runtime, inputs, valid)
        inputs.numpy().astype("<f4").tofile(staged / "smoke-input.f32")
        expected.astype("<f4").tofile(staged / "smoke-logits.f32")

        contract["model_sha256"] = digest(destination)
        report = {
            "checkpoint_epoch": contract["checkpoint_epoch"],
            "model_sha256": contract["model_sha256"],
            "bytes": destination.stat().st_size,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "torch_version": str(torch.__version__),
            "execution_provider": runtime.get_providers()[0],
            "verification_host": "desktop CPU",
            "split": split,
            "manifest_sha256": digest(manifest),
            "samples": evidence,
            "max_absolute_logit_error": max(row["max_absolute_logit_error"] for row in evidence),
            "max_absolute_probability_error": max(
                row["max_absolute_probability_error"] for row in evidence
            ),
            "absolute_probability_tolerance": PROBABILITY_ATOL,
            "smoke_fixture": fixture_metrics,
        }
        write_json(staged / "contract.json", contract)
        write_json(staged / "verification.json", report)
        staged.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--samples-per-source", type=int, default=4)
    args = parser.parse_args()
    if args.samples_per_source < 1:
        parser.error("--samples-per-source must be positive")
    print(
        json.dumps(
            export(args.checkpoint, args.manifest, args.split, args.out, args.samples_per_source),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
