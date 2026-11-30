# Occupancy completion research

The training command fits a small 3D U-Net to partial indoor occupancy grids. It runs on CPU by default and writes a resumable checkpoint and held-out metrics. Reconstruction uses a separate architectural completion path.

## Run the synthetic experiment

Install dependencies using the [README](../README.md). Run from the repository root.

```sh
.venv/bin/outframe train --config configs/completion.toml
.venv/bin/pytest -q tests/test_training.py
```

The supplied configuration writes `artifacts/training/synthetic-smoke/checkpoint.pt` after each epoch and `metrics.json` after the final test evaluation. Paths in TOML are relative to the working directory. To resume, copy the configuration, increase `epochs` to the desired total, and pass the saved checkpoint.

```sh
.venv/bin/outframe train --config configs/completion-resume.toml \
  --resume artifacts/training/synthetic-smoke/checkpoint.pt
```

The checkpoint records the optimizer, model, completed epochs, channel order, split metadata and training configuration. Within one CPU environment the epoch's scene order is derived from the seed and epoch number. The regression test compares resumed and uninterrupted training and reloads the saved model for a forward pass.

## What the model sees

Each synthetic scene has solid walls, a floor, a ceiling and occluding furniture in a padded grid. A pinhole camera casts rays through the grid. Each ray marks traversed valid voxels as observed free space and its first occupied voxel as observed surface. Voxels behind the hit or beyond the valid interior stay unknown. Capture patterns cover one frame, a stationary sequence, limited rotation, short translation, irregular handheld motion and wide angular coverage.

The generator assigns each scene ID to one split. The default leaves six validation and six test rooms unseen during training. Its grid order is `[X, Y, Z]`, with Y up. The model takes batches of shape `[N, 4, X, Y, Z]`, with channels for partial occupancy, observed free space, visibility and a planar prior derived from occupied evidence. Its output is one occupancy logit per voxel.

Training uses class-weighted binary cross-entropy on unknown voxels with valid targets, a surface term on unknown occupied voxels adjacent to valid empty space, and penalties for predicting occupancy in observed free space or removing observed surfaces. The experiment reports pooled IoU and Brier score in valid unknown voxels, plus violation and preservation rates on observed voxels. Rates use raw model output thresholded at 0.5. A low violation rate is a model measurement, while an evidence mask is needed to enforce geometry preservation for any future inference use.

## Train on a local normalized dataset

Set `manifest = "path/to/manifest.json"` in a copied configuration. Each record identifies a processed sample and the original scene ID. Keep every crop or viewpoint from a scene in the same partition. Training requires all three partitions. The accepted source tags are `scannetpp`, `hypersim`, `hm3d` and `structured3d`.

```json
{
  "schema_version": 1,
  "source": "scannetpp",
  "samples": [
    {"scene_id": "scan-a", "split": "train", "path": "volumes/scan-a-01.npz"},
    {"scene_id": "scan-b", "split": "validation", "path": "volumes/scan-b-01.npz"},
    {"scene_id": "scan-c", "split": "test", "path": "volumes/scan-c-01.npz"}
  ]
}
```

Each archive holds boolean arrays `target`, `valid`, `partial` and `free` in XYZ order, all with shape `(grid_size, grid_size, grid_size)`. Put the target and observations in the same local grid. Use `valid` only where independent target geometry or free-space evidence supports a label. A hole in a scan should stay invalid. The loader derives the visibility and planar-prior channels from observations. Raw dataset conversion to this interchange format requires a separate preprocessing step. The loader has been tested with generated grids.

| Source | Inputs for a converter and access terms |
| --- | --- |
| ScanNet++ | Use the aligned reference scan and iPhone poses with 16-bit millimeter depth. Dataset access requires an approved account and the ScanNet++ research terms. [Documentation](https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation) · [Terms](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf) |
| Hypersim | Use the provided scene split. Depth files store Euclidean ray distance in meters and camera origins use asset units. Use the per-scene scale and camera projection when combining them. The released dataset is CC BY-SA 3.0. Reference triangle meshes are separate assets. [Dataset documentation](https://github.com/apple-aiml-research/ml-hypersim) |
| Habitat-Matterport 3D | Use a scene mesh for occupancy and simulate calibrated partial views. The dataset is for academic, non-commercial use under Matterport's terms. [Release and access](https://github.com/matterport/habitat-matterport-3dresearch) |
| Structured3D | Use available layout annotations and depth with the official scene grouping. Outside supported structural or per-view geometry, labels stay invalid. Dataset access is governed by the Structured3D agreement. [Dataset and agreement](https://structured3d-dataset.org/) · [Toolkit](https://github.com/bertjiazheng/Structured3D) |

## Smoke results

The default 12-epoch configuration ran on an Apple M2 CPU with two PyTorch threads, Python 3.11.15, NumPy 2.2.6 and PyTorch 2.10.0. The 85,985-parameter model trained on 18 rooms and evaluated on six validation and six test rooms.

| Measure | Epoch 1 | Epoch 12 |
| --- | ---: | ---: |
| Training loss | 1.5161 | 0.4953 |
| Validation loss | 1.2392 | 0.5875 |
| Validation IoU in valid unknown voxels | 0.2496 | 0.7089 |
| Mean training gradient L2 norm | 2.1321 | 0.9982 |

Held-out test IoU was 0.6890, with a Brier score of 0.1142 on 11,013 valid unknown voxels. Raw test predictions violated 0.120% of observed free voxels and retained 98.32% of observed surface voxels. Peak process RSS was 333,266,944 bytes for the single run, including baseline Python and PyTorch memory. CUDA was unavailable on the test host.

All 12 focused training tests passed. Real indoor scans, CUDA training and learned completion in the reconstruction pipeline require separate validation.

## Run the 15-epoch mixed-data experiment

Prepare or verify the pinned archives, then train the occupancy model on CUDA. The preparation script saves a scene-disjoint manifest and the normalized grids under ignored artifacts.

```sh
.venv/bin/python scripts/prepare-completion-data.py
.venv/bin/outframe train --config configs/completion-mixed.toml
```

The converter prepares 16×16×16 grids from generated rooms, ICL-NUIM, and TUM RGB-D. A version 2 manifest can mix supported sources. Each sample has a source, original scene ID, split, relative NPZ path, and SHA-256 digest. Loaders reject samples that cross split boundaries by scene, resolved path, or file digest. Keep different captures of the same physical room together.

Every epoch scores the same validation rooms to make checkpoint rankings comparable. It also evaluates two fresh rooms from the separate `probe` split. Probe rooms are drawn without replacement from a seeded order. The probe scores are diagnostic. Checkpoint selection favors higher hidden-occupancy IoU, then fewer observed free-space violations, then lower Brier score. Exact ties keep the earlier epoch. The supervised loss updates model weights. The evaluations determine which checkpoint to keep.

- `checkpoint.pt` holds the latest training state. Use it to resume an interrupted run.
- `best-checkpoint.pt` holds the strongest validation epoch, including its optimizer state. Use it to evaluate or continue from that epoch.
- `metrics.json` records all fixed validation scores, probe scene IDs and scores, the winning epoch, and held-out test results for the winner.

Resume with a larger epoch budget while keeping the same manifest. Budget at least two unused probe rooms for each extra epoch in the supplied configuration. When resuming an older checkpoint that only saved the latest weights, selection can recover that epoch and compare later epochs.

### Replay the winner on another input

Use the manifest for the sealed test split. Use `--sample` for one separately prepared RGB-D occupancy crop with reference labels. The model receives the crop's partial occupancy and free-space masks.

```sh
data=artifacts/training/occupancy15
.venv/bin/outframe evaluate-completion \
  --checkpoint "$data/mixed/best-checkpoint.pt" --manifest "$data/manifest.json"
.venv/bin/outframe evaluate-completion \
  --checkpoint "$data/mixed/best-checkpoint.pt" \
  --sample "$data/volumes/tum-rgbd-freiburg3-structure-far-000.npz"
```

The [mixed-data benchmark](BENCHMARKS.md#mixed-data-occupancy-training) records the scores and which physical scenes the model saw. Reconstruction continues to use architectural completion.

### Continue training with a larger corpus

Use `--initialize-from` to start from a compatible checkpoint when the dataset changes. It imports model weights, starts a fresh optimizer, and scores the parent at epoch zero. Use `--resume` to continue the same dataset and optimizer from the latest completed epoch. When validation spans more than one source, checkpoint selection gives each source equal weight. Setting `generated_validation_probes = true` draws new procedural probes from a separate seed and scene ID range.

## Export a completion checkpoint for Android

Use `scripts/export-completion-android.py` to export the saved validation winner as an ONNX model. The exporter checks the model against PyTorch on labeled grids and writes the input and output contract to `contract.json`. It also writes a small fixture for an Android CPU test. The ONNX input is a prepared four-channel occupancy grid. The app still needs video processing, depth and camera estimates, and 3D rendering to reconstruct a room from video.

```sh
run=artifacts/training/phone-20261130
uv pip install --python .venv/bin/python --target "$run/mobile-dev/deps" \
  onnx==1.19.1 onnxruntime==1.23.2
PYTHONPATH="$run/mobile-dev/deps" .venv/bin/python scripts/export-completion-android.py \
  --checkpoint "$run/model/best-checkpoint.pt" --manifest "$run/corpus/manifest.json" \
  --out "$run/android"
```

Use a fresh export directory for a replay. The Android runtime pin is `com.microsoft.onnxruntime:onnxruntime-android:1.23.2`. Use the matching Python `onnxruntime==1.23.2` and `onnx==1.19.1` for the parity check. [ONNX Runtime for mobile](https://onnxruntime.ai/docs/get-started/with-mobile.html)

For a time-bounded experiment, pass `--stop-at` with a Unix timestamp. The train command stops optimizer updates at the cutoff and discards a partial epoch. It retains the latest completed epoch and the best validation checkpoint. Use `--defer-test` during training stages and score the final checkpoint with `evaluate-completion` after selection.
