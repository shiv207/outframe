# Reconstruction and evaluation

For Linux CUDA verification, run `.venv/bin/outframe doctor` and `.venv/bin/python scripts/verify-cuda.py` with GPU access and a matching CUDA toolkit on `PATH`. The latter executes a Torch kernel and gsplat forward/backward kernels. Keep compilation caches under `artifacts/` with `TORCH_EXTENSIONS_DIR`. Record the actual GPU model; do not assume it matches the planned target.

Run the low-VRAM profile with `--device cuda` into a fresh directory. For a controlled optimization comparison, copy only its `observations.npz` to another fresh output directory and reconstruct there with the same settings plus `--optimization-steps 40`. Run `scripts/verify-scene.py OPTIMIZED --initialized INITIALIZED` to require identical centers, cameras, evidence arrays and inferred mesh while rendering parameters change. `cuda_stage_peak_bytes` separates geometry and Gaussian-stage allocator peaks; reserved memory can include cached blocks from earlier stages. A cached geometry replay is not an inference benchmark.

Fetch the pinned RGB input with `./scripts/fetch-demo.sh`. Reconstruct with `.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cpu --out artifacts/verify-phone`. Choose a fresh output path for every full rerun.

Run `.venv/bin/python scripts/verify-scene.py artifacts/verify-phone`. Read `scene.json` and verify real DA3 identity, relative scale, nonzero camera translation, finite matrices, and a nonempty `observed.gaussian.ply`. Use `outframe.splats.read_splats` to check finite positions, positive activated scales and normalized rotations. Compare `occupancy.npz` to `occupancy.bin`. Require inferred occupancy to have zero intersections with observed surface and free-space counts. Repeat with `--completion none` and compare observed point PLY bytes.

Replay a stationary clip with repeated frames. Its scene should report insufficient overlap or insufficient parallax with no trusted geometry. For image accuracy, supply held-out camera files aligned to the reconstructed coordinate frame to the evaluation command.

Use the [ICL-NUIM replay commands](../../../../docs/BENCHMARKS.md#execution-and-replay) for independent depth, pose, novel-view, and hidden occupancy checks. Keep the RGB-only prepared clip, frozen alignment, cached controls, and score artifacts under `artifacts/icl-nuim/`.

Run `scripts/benchmark-icl-nuim.py camera-control` with a fresh `--run` directory to isolate input camera calibration from DA3 depth. On a clip that returns to a previously seen part of the room, compare the selected timestamps and actual browser coverage with eight and twelve keyframes. Save private inputs and comparison renders under ignored artifacts.

Supported intake is MP4/MOV up to 10 minutes and 1 GiB, or 2–40 JPG/PNG/WebP photos up to 1 GiB total. The browser preflight shows dimensions, duration where applicable, and size. FFmpeg prepares display-oriented video frames; photo sets are read directly. Both routes preserve original media and use sharpness/overlap selection. Video scans up to 160 candidate frames. The `high-detail` profile uses 20 keyframes, 560-pixel DA3 input, and 120 Gaussian fitting steps; it requires CUDA and can use more VRAM. Verify the actual manifest and GPU peaks before describing a quality or performance change.
