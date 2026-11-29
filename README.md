# Outframe

Outframe reconstructs a static indoor scene from one RGB video. It uses Depth Anything 3 Small to estimate relative depth and camera poses, fuses depth that agrees over multiple views, and exports an interactive Gaussian scene. A voxel grid records observed surfaces, observed free space, inferred structure, and unknown space. Architectural completion adds a separate mesh when supported planes border unknown space.

## Install

Install Git, uv, FFmpeg and Node.js 22 or later. Use macOS or Linux. [Install uv](https://docs.astral.sh/uv/). Use an isolated Python 3.12 environment.

```sh
uv sync --locked --python 3.12 --extra dev
./scripts/install-da3.sh
.venv/bin/outframe doctor
npm --prefix frontend ci
npm --prefix frontend run build
```

On Linux with an NVIDIA GPU, run the installer with `--cuda` for the PyTorch CUDA 12.8 builds. The experimental optimizer also requires the CUDA toolkit, a compatible driver, a C++ compiler and `uv pip install --python .venv/bin/python 'gsplat==1.5.3'`. Consult [the benchmark record](docs/BENCHMARKS.md) before using that path. Run the project executable directly after the DA3 install. If you resync the environment, rerun the installer.

The first reconstruction downloads the pinned 137 MB DA3 Small weights. For offline use, set `OUTFRAME_DA3_WEIGHTS` to a local copy of `model.safetensors` with the checksum recorded in [research notes](docs/RESEARCH.md). Reconstruction runs locally.

## Reconstruct

```sh
.venv/bin/outframe reconstruct room.mp4 --profile low-vram --out artifacts/my-room
.venv/bin/outframe inspect artifacts/my-room
.venv/bin/outframe serve
```

Open `http://127.0.0.1:8000` to upload a video and inspect the actual reconstruction. Use a static scene, overlap adjacent views, and move the camera sideways when possible. MP4 and MOV inputs can be up to 120 seconds. The local API upload limit is 256 MiB.

Use `--completion none` for observed-only output. The `low-vram` profile uses eight keyframes, 252-pixel inputs, a 48-cell maximum grid axis, and up to 28,000 Gaussians. `--device cpu` forces CPU inference. Add `--optimization-steps 40 --device cuda` to exercise the experimental gsplat fitting path once you verify the CUDA environment.

`scene.json` lists artifacts and camera calibration. `observed.gaussian.ply` contains Gaussian parameters. `observed.ply` contains colored world points. `occupancy.npz` stores evidence counts and state. `inferred.glb` is available when architectural completion adds surfaces. Monocular scale is relative. The camera-motion check reports stationary, rotation-only, and other underconstrained inputs as degraded scenes.

## Reproduce the checked runs

```sh
.venv/bin/pytest -q
./scripts/fetch-demo.sh
.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cpu --out artifacts/phone-architectural
.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cpu --completion none --out artifacts/phone-observed
.venv/bin/outframe evaluate --config configs/evaluation.toml
.venv/bin/outframe train --config configs/completion.toml
```

To run the Chromium check, build the frontend and start the server on port 8170 in another terminal. Fetch the demo input before running the test.

```sh
.venv/bin/outframe serve --root artifacts/verify-server --port 8170
```

```sh
./scripts/fetch-demo.sh
npm --prefix frontend exec -- playwright install chromium
npm --prefix frontend run test:browser
```

See [architecture and scene format](docs/ARCHITECTURE.md), [research decisions](docs/RESEARCH.md), [synthetic training](docs/TRAINING.md), [results](docs/BENCHMARKS.md), and [current status](PROGRESS.md). Open [coninue.md](coninue.md) for the prompt to resume this work in another Codex session.
