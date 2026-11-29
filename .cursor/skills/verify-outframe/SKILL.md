---
name: verify-outframe
description: Drive Outframe's CLI, real DA3 inference, compiled browser viewer, job API, and training with reproducible inputs.
---

# Verify Outframe

## Launch and doctor

Use the pinned environment in the repository README. Run `.venv/bin/outframe doctor` and inspect the hardware, FFmpeg and DA3 availability. Run `.venv/bin/pytest -q`. For the web interface, build with `npm --prefix frontend ci` and `npm --prefix frontend run build`. Start an isolated server with `.venv/bin/outframe serve --root artifacts/verify-server --port 8170`. Verify that `GET /api/v1/reconstructions` returns a job list and `GET /` serves the frontend.

## Drive and capture evidence

Use the [feature map](features/README.md). Save results, logs, and screenshots in `artifacts/verification/`. Every real inference check must use the pinned DA3 checkpoint and validate actual depth, poses and rendered Gaussian assets. A screenshot should show the loaded scene and the verified layer mode. Keep the input and output paths for every run. Stop the isolated server when the session ends.

If a GPU check is unreachable, record device availability, the command attempted, and the missing prerequisite. Update the feature map when commands, artifacts, or viewer controls change.
