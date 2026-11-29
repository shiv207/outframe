# Reconstruction and evaluation

Fetch the pinned RGB input with `./scripts/fetch-demo.sh`. Reconstruct with `.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cpu --out artifacts/verify-phone`. Choose a fresh output path for every full rerun.

Run `.venv/bin/python scripts/verify-scene.py artifacts/verify-phone`. Read `scene.json` and verify real DA3 identity, relative scale, nonzero camera translation, finite matrices, and a nonempty `observed.gaussian.ply`. Use `outframe.splats.read_splats` to check finite positions, positive activated scales and normalized rotations. Compare `occupancy.npz` to `occupancy.bin`. Require inferred occupancy to have zero intersections with observed surface and free-space counts. Repeat with `--completion none` and compare observed point PLY bytes.

Replay a stationary clip with repeated frames. Its scene should report insufficient overlap or insufficient parallax with no trusted geometry. For image accuracy, supply held-out camera files aligned to the reconstructed coordinate frame to the evaluation command.
