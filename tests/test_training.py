import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from outframe.training import (  # noqa: E402
    CAPTURE_PATTERNS,
    CompletionSample,
    TrainConfig,
    completion_loss,
    evaluate_completion,
    load_completion_model,
    load_manifest,
    ray_observations,
    synthetic_scene,
    train,
)


def test_ray_occlusion_and_validity():
    target = np.zeros((8, 8, 8), dtype=bool)
    valid = np.ones_like(target)
    target[4, 2, 2] = True
    target[6, 2, 2] = True
    target[5, 3, 2] = True
    valid[3, 3, 2] = False
    directions = np.array([[1.0, 0, 0]])
    occupied, free = ray_observations(target, valid, np.array([1.5, 2.5, 2.5]), directions)
    assert np.argwhere(occupied).tolist() == [[4, 2, 2]]
    assert np.argwhere(free).tolist() == [[1, 2, 2], [2, 2, 2], [3, 2, 2]]
    occupied, free = ray_observations(target, valid, np.array([1.5, 3.5, 2.5]), directions)
    assert not occupied.any()
    assert np.argwhere(free).tolist() == [[1, 3, 2], [2, 3, 2]]


def test_ray_on_boundary_ignores_voxel_behind_origin():
    target = np.zeros((8, 8, 8), dtype=bool)
    target[4, 2, 2] = True
    target[1, 2, 2] = True
    occupied, free = ray_observations(
        target, np.ones_like(target), np.array([4.0, 2.5, 2.5]), np.array([[-1.0, 0.0, 0.0]])
    )
    assert np.argwhere(occupied).tolist() == [[1, 2, 2]]
    assert np.argwhere(free).tolist() == [[2, 2, 2], [3, 2, 2]]


@pytest.mark.parametrize("pattern", CAPTURE_PATTERNS)
def test_synthetic_capture_keeps_unknown_space(pattern):
    sample = synthetic_scene(grid_size=16, seed=73, scene_id=8, pattern=pattern)
    assert sample.partial.any()
    assert sample.free.any()
    assert sample.target[sample.partial].all()
    assert not sample.target[sample.free].any()
    assert (sample.unknown & sample.target & sample.valid).any()
    assert (~sample.valid).any()
    assert not (sample.structural_prior & sample.free).any()


def test_wide_coverage_adds_evidence_for_same_scene():
    wide = synthetic_scene(16, 73, 8, "wide")
    single = synthetic_scene(16, 73, 8, "single")
    stationary = synthetic_scene(16, 73, 8, "stationary")
    np.testing.assert_array_equal(single.target, wide.target)
    np.testing.assert_array_equal(single.partial, stationary.partial)
    np.testing.assert_array_equal(single.free, stationary.free)
    assert wide.unknown.sum() < single.unknown.sum()


def test_loss_masks_unknown_ground_truth_and_preserves_evidence():
    target = torch.zeros((1, 1, 4, 4, 4), dtype=torch.bool)
    valid = torch.zeros_like(target)
    inputs = torch.zeros((1, 4, 4, 4, 4))
    for z in range(3):
        valid[0, 0, 0, 0, z] = True
    target[0, 0, 0, 0, 0] = True
    target[0, 0, 0, 0, 2] = True
    inputs[0, 0, 0, 0, 0] = 1
    inputs[0, 1, 0, 0, 1] = 1
    inputs[0, 2, 0, 0, :2] = 1
    logits = torch.zeros(target.shape, requires_grad=True)
    loss = completion_loss(logits, inputs, target, valid, TrainConfig())
    loss.backward()
    assert logits.grad[0, 0, 0, 0, 0] < 0
    assert logits.grad[0, 0, 0, 0, 1] > 0
    assert logits.grad[0, 0, 0, 0, 2] < 0
    assert logits.grad[0, 0, 0, 0, 3] == 0


def test_manifest_keeps_scene_assignments_disjoint(tmp_path):
    sample = synthetic_scene(16, 73, 8, "single")
    np.savez(
        tmp_path / "room.npz",
        target=sample.target,
        valid=sample.valid,
        partial=sample.partial,
        free=sample.free,
    )
    manifest = tmp_path / "manifest.json"
    row = {"scene_id": "room", "split": "train", "path": "room.npz"}
    document = {"schema_version": 1, "source": "hypersim", "samples": [row]}
    manifest.write_text(json.dumps(document))
    loaded = load_manifest(manifest, 16)["train"][0]
    assert isinstance(loaded, CompletionSample)
    np.testing.assert_array_equal(loaded.target, sample.target)
    np.testing.assert_array_equal(loaded.structural_prior, sample.structural_prior)
    document["samples"].append(dict(row, split="validation"))
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="multiple splits"):
        load_manifest(manifest, 16)


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    def config(epochs, output):
        file = tmp_path / f"{output}-{epochs}.toml"
        file.write_text(
            "[training]\n"
            "grid_size = 8\n"
            "width = 4\n"
            "train_scenes = 2\n"
            "validation_scenes = 2\n"
            "test_scenes = 2\n"
            "batch_size = 1\n"
            "cpu_threads = 1\n"
            f"epochs = {epochs}\n"
            f'output_dir = "{tmp_path / output}"\n'
        )
        return file

    uninterrupted = train(config(2, "whole"))
    first = train(config(1, "split"))
    checkpoint = tmp_path / "split/checkpoint.pt"
    resumed = train(config(2, "split"), resume=checkpoint)
    assert first["completed_epochs"] == 1
    assert resumed["history"] == uninterrupted["history"]
    assert resumed["test"] == uninterrupted["test"]
    assert resumed["history"][0]["gradient_l2"] > 0
    assert torch.isfinite(torch.tensor(resumed["test"]["loss"]))
    model, metadata = load_completion_model(checkpoint)
    assert metadata["completed_epochs"] == 2
    assert not model.training
    with torch.inference_mode():
        actual = model(torch.zeros((1, 4, 8, 8, 8)))
    assert actual.shape == (1, 1, 8, 8, 8)
    assert torch.isfinite(actual).all()


def test_mixed_training_rotates_probes_and_reloads_selected_checkpoint(tmp_path):
    manifest = tmp_path / "mixed.json"
    splits = ("train", "train", "validation", "probe", "probe", "test")
    rows = []
    for index, split in enumerate(splits):
        generated = synthetic_scene(8, 73, index, "translation")
        path = tmp_path / f"{index}.npz"
        np.savez(path, **{key: getattr(generated, key) for key in ("target", "valid", "partial", "free")})
        rows.append({"scene_id": str(index), "source": "icl-nuim" if index == 1 else "procedural",
                     "path": path.name, "split": split, "sha256": sha256(path.read_bytes()).hexdigest()})
    document = {"schema_version": 2, "source": "mixed", "samples": rows}
    manifest.write_text(json.dumps(document))
    config = tmp_path / "completion.toml"
    config.write_text(
        '[training]\ngrid_size = 8\nwidth = 4\nbatch_size = 1\nepochs = 2\ncpu_threads = 1\n'
        f'validation_probe_size = 1\nmanifest = "{manifest}"\noutput_dir = "{tmp_path / "run"}"\n'
    )
    result = train(config)
    assert {scene for epoch in result["history"] for scene in epoch["probe"]["scenes"]} == {"3", "4"}
    assert result["best_validation"]["unknown_iou"] == max(
        epoch["validation"]["unknown_iou"] for epoch in result["history"]
    )
    reloaded = evaluate_completion(Path(result["best_checkpoint"]), manifest=manifest)
    assert reloaded["epoch"] == result["best_epoch"]
    assert reloaded["test"] == result["test"]

    copied = tmp_path / "copied.npz"
    copied.write_bytes((tmp_path / rows[0]["path"]).read_bytes())
    rows.append(dict(rows[0], scene_id="separate-id", path=copied.name, split="test"))
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="content appears in multiple splits"):
        load_manifest(manifest, 8)


def test_expired_warm_start_retains_parent_weights_and_defers_holdout(tmp_path):
    settings = '[training]\ngrid_size = 8\nwidth = 4\ntrain_scenes = 2\nvalidation_scenes = 2\ntest_scenes = 2\n'
    config = tmp_path / "training.toml"
    config.write_text(settings + f'epochs = 1\noutput_dir = "{tmp_path / "parent"}"\n')
    parent = Path(train(config)["best_checkpoint"])
    config.write_text(settings + f'epochs = 2\nseed = 11\noutput_dir = "{tmp_path / "next"}"\n')
    result = train(config, initialize_from=parent, deadline=0, defer_test=True)
    assert result["completed_epochs"] == result["best_epoch"] == 0
    assert result["deadline_reached"]
    assert result["test"] is None
    assert result["initialized_from"]["epoch"] == 1
    a, _ = load_completion_model(parent)
    b, _ = load_completion_model(Path(result["best_checkpoint"]))
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
