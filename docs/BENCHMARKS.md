# Outframe benchmark record

## Input and method

The real scene is the handheld indoor `video3.mp4` from [SpatialScene3D's pinned capture](https://github.com/Ziro21/SpatialScene3D/tree/64e9e88a39fc6e35930f30e7de88f22361c62720). `scripts/fetch-demo.sh` downloads the 46-second, 1280×720 source and verifies its SHA-256. Only the RGB video was supplied. There is no independent registered reference geometry or held-out pose for this clip.

The verification host was an Apple M2 with 8 GB unified memory, macOS arm64, Python 3.12.13 and PyTorch 2.10.0. DA3 Small executed on the CPU with up to four Torch threads. The low-VRAM configuration selected eight keyframes at 252 pixels, a 48-voxel maximum grid dimension, and a 28,000 Gaussian budget. The published weights were available locally for timed runs.

The CLI measures wall time per stage and process high-water RSS. The geometry stage can reuse a matching cache or include loading, inference and checkpoint serialization. These runs establish completion and evidence preservation. They do not estimate comparative speed or target VRAM.

## Real phone clip

| Result | Observed only | With architectural completion |
| --- | ---: | ---: |
| Cameras | 8 | 8 |
| Cross-view-supported depth samples | 45,338 | 45,338 |
| Exported Gaussians | 22,713 | 22,713 |
| Observed surface voxels | 2,654 | 2,654 |
| Observed free voxels | 8,577 | 8,577 |
| Inferred voxels | 0 | 1,267 |
| Unknown voxels | 38,881 | 37,614 |
| Inferred voxels overlapping observed evidence | 0 | 0 |
| Gaussian file size | 1,544,899 bytes | 1,544,899 bytes |

`scripts/verify-scene.py` parsed the exported PLY and grid files, checked orthonormal rotations, camera centers and Gaussian parameters, and compared both observed exports byte for byte. The files matched. Observed ray-count arrays also matched. The architectural run produced a 92,096-byte triangle mesh. This comparison tests preservation, while geometric accuracy of the extrapolated clip remains unmeasured.

The cold observed-only CLI run completed in 12.78 s with 1,232,322,560 bytes peak process RSS. Geometry took 6.37 s including the local checkpoint and intermediate writes. The architectural replay completed in 6.05 s with a geometry cache. These are single runs on the verification host, with different cache states. No speed comparison follows from them.

A separate direct six-frame CPU inference check at 252 pixels returned finite positive depth, aligned RGB and scores, proper W2C rotations, and 0.81% to 2.54% median adjacent depth reprojection error. That is internal consistency, measured against model estimates in another input view.

## Browser verification

The Chromium test uploads the cited clip to the local worker, waits for the manifest and PLY downloads, and renders 22,713 Gaussians using PlayCanvas. It moves the camera and verifies that the rendered image changes. It switches between points, combined evidence, inferred mesh, occupancy, unknown space, and view support, then downloads and reads the Gaussian PLY header. The rendered scene visibly has holes and blur near occlusion boundaries. This test verifies novel-view rendering and provenance presentation.

## Synthetic and pending measurements

The [synthetic 3D U-Net experiment](TRAINING.md) records held-out occupancy IoU, Brier score, free-space violations, and surface retention. Synthetic scene partitions are disjoint. Real indoor generalization remains untested.

The evaluation CLI computes observed and unobserved occupancy IoU, point-cloud Chamfer distance, held-out RGB PSNR and SSIM, and depth RMSE when independent aligned data is supplied. The real phone test has no aligned reference, so those accuracy results are omitted. LPIPS and real-reference uncertainty calibration remain open. The Apple host has no NVIDIA device; see the Linux verification below for CUDA measurements.

## Linux CUDA verification — 2026-11-29

The existing clean `main` checkout started at `07f3360`. This machine identifies as **NVIDIA GeForce RTX 5060 Laptop GPU**, PCI `10de:2d59`, compute capability **12.0**. It is not the planned RTX 5070 Laptop GPU, so results here must not be attributed to that target. `nvidia-smi` reports **8,151 MiB total VRAM**, **7,798 MiB free** at inventory, driver **615.78.08**, and driver CUDA UMD **13.4**. The CPU is Intel Core Ultra 9 275HX (24 cores), with 30 GiB usable RAM. The host runs Arch Linux x86_64, kernel `7.2.8-9-omarchy`, Python 3.12.15, Node 26.12.0 and FFmpeg 9.0.2.

### Setup and recoverable failures

- Inside the execution sandbox, `nvidia-smi` initially failed with `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.` `/dev/nvidia*` and `/dev/dri` were hidden. The same inventory and a compiled CUDA kernel passed outside the sandbox. No driver reinstall or reboot was needed.
- The initial DA3/gsplat installs failed with `Could not acquire lock` / `Could not create temporary file` / `Read-only file system (os error 30)` in `~/.cache/uv`. Rerunning the installer with approved cache/network access recovered setup.
- `nvcc` was absent. System GCC 16 and Clang 23 exceed the [CUDA 12.8 supported host compiler range](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html#host-compiler-support-policy). Micromamba 2.10.0 installed CUDA **12.8.93**, cudart **12.8.90**, and GCC/G++ **14.4.0** under ignored `artifacts/cuda-toolchain`, without changing system packages. Exact packages are in `artifacts/verification/toolchain-explicit.txt`.
- The first sandboxed pytest invocation produced no test results and remained running. An unsandboxed preliminary run completed in 0.97 s: 15 passed, one training module skipped before Torch installation. Final results below supersede this preliminary run.
- The pinned clip passed `scripts/fetch-demo.sh`. `artifacts/models/da3-small.safetensors` matched SHA-256 `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`. All media, weights, toolchains, local state, logs and rendered scenes stay in ignored artifacts/model caches.

A native CUDA smoke program compiled with `nvcc -arch=sm_120 artifacts/verification/kernel.cu -o artifacts/verification/kernel` and returned `sm_120 CUDA square kernel: 32/32 correct` when executed with device access.

### Runtime and commands

The installed runtime is PyTorch **2.10.0+cu128**, torchvision **0.25.0+cu128**, gsplat **1.5.3**, and Ninja **1.13.2**. The Torch wheel includes `sm_120`. `outframe doctor` reported CUDA available and passed its real CUDA kernel. The driver advertises a newer CUDA API than the wheel; the installed toolkit and wheel both use 12.8.

The toolchain was created with the following command (resolved versions are recorded above):

```sh
MAMBA_ROOT_PREFIX="$PWD/artifacts/mamba" artifacts/verification/bin/micromamba create -y \
  -p "$PWD/artifacts/cuda-toolchain" -c conda-forge -c nvidia/label/cuda-12.8.1 \
  'cuda-nvcc=12.8' 'cuda-cudart-dev=12.8' 'cuda-cccl=12.8' \
  'gcc_linux-64=14' 'gxx_linux-64=14'
./scripts/install-da3.sh --cuda
uv pip install --python .venv/bin/python 'gsplat==1.5.3' 'ninja==1.13.2'
```

The first gsplat JIT attempt failed with `sh: line 1: cicc: command not found`. Setting `CUDA_HOME` to the toolchain root, adding its `nvvm/bin` to `PATH`, and exposing the target headers through `CPATH` fixed it. The initial failed log is `artifacts/verification/cuda-smoke-first.log`. The working environment is saved in `artifacts/verification/cuda-env.sh` and can be recreated with:

```sh
export CUDA_HOME="$PWD/artifacts/cuda-toolchain"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export PATH="$CUDA_HOME/bin:$CUDA_HOME/nvvm/bin:$PWD/.venv/bin:$PATH"
export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4
export TORCH_EXTENSIONS_DIR="$PWD/artifacts/torch-extensions"
export OUTFRAME_DA3_WEIGHTS="$PWD/artifacts/models/da3-small.safetensors"
```

All CUDA commands below ran outside the device-hiding sandbox, sequentially. DA3 source and weights use the existing pins; checkpoints were already local for measured runs. Choose fresh output names when repeating:

```sh
./scripts/fetch-demo.sh
.venv/bin/outframe doctor
.venv/bin/python scripts/verify-cuda.py
.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cuda \
  --out artifacts/cuda-initialized
.venv/bin/python scripts/verify-scene.py artifacts/cuda-initialized
mkdir -p artifacts/cuda-optimized
cp artifacts/cuda-initialized/observations.npz artifacts/cuda-optimized/observations.npz
.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cuda \
  --optimization-steps 40 --out artifacts/cuda-optimized
.venv/bin/python scripts/verify-scene.py artifacts/cuda-optimized --initialized artifacts/cuda-initialized
mkdir -p artifacts/cuda-observed
cp artifacts/cuda-initialized/observations.npz artifacts/cuda-observed/observations.npz
.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cuda \
  --completion none --out artifacts/cuda-observed
.venv/bin/python scripts/verify-scene.py artifacts/cuda-initialized --baseline artifacts/cuda-observed
.venv/bin/outframe reconstruct artifacts/input/phone.mp4 --profile low-vram --device cuda \
  --optimization-steps 40 --out artifacts/cuda-optimized-cold
.venv/bin/python scripts/verify-scene.py artifacts/cuda-optimized-cold --initialized artifacts/cuda-initialized
```

### Smoke checks and reconstruction results

`scripts/verify-cuda.py` passed a Torch square/sum/backward kernel and compared the gradient to `2*x`. gsplat rendered three Gaussians at 64×64, produced finite RGB and positive alpha, and returned finite, nonzero gradients for centers, scales, opacity and color. Loss was **0.0029789421**. The first extension build took **70.31 s**, with **79.4282 s** for the first rasterization/backward check including JIT. A replay with the compiled extension took **1.2114 s** for rasterization/backward, allocating **306,176 bytes** peak and reserving **2,097,152 bytes**. The Torch kernel took **0.1042 s**, allocating **37,376 bytes** peak. These are tiny functionality tests, not throughput benchmarks. Raw cold and warm evidence is in `artifacts/verification/cuda-smoke-cold.txt` and `cuda-smoke.json`.

All CUDA reconstructions used eight cameras at 252-pixel input resolution, a maximum grid axis of 48, a 28,000-Gaussian budget, relative scale, and architectural completion unless explicitly disabled. CUDA inference uses BF16 autocast. Outputs had **45,226 supported samples**, **22,632 Gaussians**, **2,638 observed surface voxels**, **8,671 observed free voxels**, **1,288 inferred voxels**, and **37,515 unknown voxels**. Inferred overlap with both surface and free-space evidence was **zero**. The observed-only control had zero inferred and 38,803 unknown voxels. Counts differ slightly from the M2 CPU result; this is a separate runtime/precision run, not a claim of improved accuracy.

| Wall time, seconds | Initialized, fresh geometry | 40-step fit, cached geometry | Fresh geometry + 40-step fit |
| --- | ---: | ---: | ---: |
| Decode | 1.3585 | 1.2744 | 1.3109 |
| Select | 1.3389 | 1.3521 | 1.5227 |
| Geometry, including load/cache and writes | 15.5130 | 0.0228 | 1.4280 |
| Fusion | 0.1009 | 0.1038 | 0.1016 |
| Visibility | 0.1716 | 0.1693 | 0.1722 |
| Completion | 0.0789 | 0.0937 | 0.0841 |
| Gaussians, including fitting/export | 0.0013 | 5.5251 | 0.7578 |
| Other export | 0.0092 | 0.0113 | 0.0106 |
| Total | **19.2907** | **11.7664** | **8.6989** |

The last directory is named `cuda-optimized-cold` because it had no observation cache; driver/library/filesystem caches were warm. These are single sequential runs, with first-use initialization costs and different cache states. Stage sums exclude device selection/context initialization outside stage scopes. Do not infer optimization speedups or a CPU/GPU speed comparison from these numbers. The cached observed-only control took 3.7151 s.

| CUDA allocator peak, bytes | Initialized | Cached fit | Fresh geometry + fit |
| --- | ---: | ---: | ---: |
| Geometry allocated | 370,908,672 | 0 (cache) | 370,908,672 |
| Geometry reserved | 503,316,480 | 0 (cache) | 503,316,480 |
| Gaussian stage allocated | 9,568,256 | 10,856,448 | 20,424,704 |
| Gaussian stage reserved | 503,316,480 | 12,582,912 | 503,316,480 |
| Process high-water RSS | 2,337,406,976 | 2,049,384,448 | 2,823,884,800 |

The pipeline now synchronizes CUDA and resets allocator peaks independently at geometry and Gaussian stage boundaries, exporting `cuda_stage_peak_bytes` and the maximum across those stages. Reserved memory includes retained blocks from previous stages. These are PyTorch allocator measurements; they exclude driver/context allocations and non-Torch device memory. The fresh optimized run stayed at **353.73 MiB allocated / 480 MiB reserved** peak. The cache-only fit's smaller peak is not the full-pipeline requirement.

Both fitted scenes passed `--initialized`: exported centers and rotations were exactly equal; all camera calibration, grid metadata, every occupancy and observations NPZ array (including RGB, depth and confidence), point support, observed PLY and inferred GLB were unchanged. Rendering parameters changed. The observed-only comparison matched both observed PLY exports byte for byte and both evidence-count arrays. Camera rotations, relative scale, nonzero translation, finite splats, positive scales, normalized rotations and binary/NPZ occupancy agreement passed. The Gaussian PLY is 1,539,391 bytes and the inferred mesh 92,628 bytes. This establishes evidence preservation, not held-out reconstruction accuracy.

### Linux browser and final verification

The scenes were registered as completed jobs in the isolated `artifacts/verify-server` store using `artifacts/verification/register-scenes.py`. The server ran with the CUDA environment above, so a subsequent browser upload also used real CUDA inference. Commands:

```sh
.venv/bin/pytest -q
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/ruff check src/outframe/pipeline.py scripts/verify-cuda.py scripts/verify-scene.py
.venv/bin/outframe serve --root artifacts/verify-server --port 8170
# In another terminal:
OUTFRAME_CHROMIUM=/usr/bin/chromium npm --prefix frontend run test:browser \
  -- --output=../artifacts/verification/browser-upload-rerun
OUTFRAME_CHROMIUM=/usr/bin/chromium OUTFRAME_BROWSER_JOB=cuda-optimized-cold \
  npm --prefix frontend run test:browser -- --output=../artifacts/verification/browser-optimized
```

The Python suite passed **27 tests** (6.96 s initially; 4.63 s in the final run), with one Starlette/AnyIO deprecation warning. The production frontend build and changed-file Ruff checks passed. System Chromium 158.0.8127.88 passed the real-upload workflow (**12.7 s**) and the existing optimized CUDA scene workflow (**7.3 s**), including loading all assets, rendering Gaussians, orbiting to a changed framebuffer, all six other layer modes, relative-scale labeling and downloading/reading the Gaussian PLY. Neither passing browser run reported console/page errors.

The first upload test failed while waiting for the Gaussian download link because it accepted an old scene's ready canvas before the new job finished. The saved DOM snapshot showed the new job still selecting keyframes. The test now waits for its own submitted job to complete and for the selected UI job to show completion. Both affected browser checks then passed; the initial failure remains in `artifacts/verification/browser-upload` and its log.

Screenshots were visually inspected. `workspace.png`, `gaussians.png`, `novel-view.png`, `combined.png` and `inferred.png` are under `artifacts/verification/browser-optimized/workspace-reconstructs-a-p-18a02-nd-renders-its-scene-layers/`, with another set under `browser-upload-rerun`. The rendered room and orbit are visibly distinct; occlusion holes and blur remain. Green observed points and orange inferred structure are separate in the combined diagnostic view. This verifies rendering/provenance presentation, without claiming held-out fidelity or WebGL performance.

After stopping the first server, `artifacts/verification/verify-restart.py` restarted it against the same store, checked five completed jobs, served the frontend and recovered the optimized CUDA manifest with 22,632 Gaussians. It then terminated its server. `restart-check.json` and `server-restart.log` retain evidence. The initial stalled sandbox pytest process was also stopped.

The actual RTX 5060 CUDA path is verified. An **RTX 5070 Laptop GPU is not present on this host**, so hardware-specific timings/VRAM for that requested target remain blocked by unavailable hardware. Independent aligned depth, camera poses and hidden-space reference geometry are still absent for the pinned demo; held-out PSNR/SSIM, geometric accuracy and real completion calibration remain unmeasured.

## Reconstruction quality on ICL-NUIM kt0

The first independent-reference benchmark uses the clean synthetic living room from Handa, Whelan, McDonald, and Davison's ICL-NUIM dataset, with room geometry by Jaime Vives Piqueres. The dataset is licensed under CC BY 3.0. The two scored Gaussian baselines share one reconstruction. The observed-only control isolates the architectural completion layer. [Dataset and license](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html) · [Living room](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/living_room.html)

### Source pins and split

| File | SHA-256 |
| --- | --- |
| [Clean RGB-D archive](https://www.doc.ic.ac.uk/~ahanda/living_room_traj0_frei_png.tar.gz), 711,444,709 bytes | `4eca8c2e9f77c1bd7436c746d22ea6144b8c01fe9bc29a84e734186823f1f1ad` |
| [Freiburg-format poses](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/livingRoom0.gt.freiburg), identical to the bundled pose file | `658bfae1e3118c9f97ad7c99721649e3de65b16e209c1f5271dbc2a84cb67d61` |
| Derived input-only MP4, FFmpeg 9.0.2 | `b1451cccbbdbaf2a76e6001f994aab3413b92f24399536844fc4c272ed83c8d9` |
| DA3 Small weights, revision `e08cab65ca0ec38e7826075418411ab90cab4da3` | `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf` |

- **Reconstruction and fitting RGB** used IDs `431, 461, 491, 521, 551, 581, 611, 641`. The script encoded these eight 640×480 frames losslessly at 5 fps and checked byte equality after Outframe's normal decode. All eight reached DA3. The video contains only the training split's RGB.
- **Held-out render scoring** used IDs `476, 536, 596, 671`. The first three are interleaved and the last follows the input interval. The indices are the RGB/depth filenames, association timestamps, and pose row IDs. The evaluator's timestamps use the derived clip time base, `(id - 431) / 150` seconds.
- **Completion-only scoring** also used depth and poses at IDs `30, 90, 150, 210, 270, 330, 390, 690, 750, 810, 870, 930, 990, 1050, 1110, 1170, 1230, 1290, 1350, 1410, 1470`. The initial four-view mask gave only 16 scorable model-unseen voxels. The wider sweep was added afterward using a fixed 60-frame stride outside the input interval. All these frames were already excluded from reconstruction. The alignment and four render scores are identical between the two scoring passes.

The first split attempted inputs `31, 61, 91, 121, 151, 181, 211, 241` with held-out IDs `76, 136, 196, 271`. It reconstructed 20,267 Gaussians, but the orientation-aligned estimate regressed camera translation to a scale of −0.263447 scene units per meter. The script rejected the fit before any held-out scoring. Independent input-depth reprojection medians of 0.56–1.56 mm supported the reference conventions. The replacement split used a later interval with more reference camera translation. The rejected split and reconstruction are under `artifacts/icl-nuim/pilot/`.

### Alignment and scoring

The reference RGB and depth are registered. Positive depth PNG samples encode optical-axis meters at 5,000 units per meter. The adapter reflects the reference camera and world Y axes together to use positive OpenCV focal lengths with proper rotations. It uses native-resolution intrinsics `fx=481.2, fy=480.0, cx=319.5, cy=239.5`. Independent depth reprojection between adjacent input views gave median absolute residuals of 0.49–1.22 mm across 49,265–58,770 valid projected samples per pair. [ICL-NUIM camera conventions](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/codes.html)

The script computes one similarity `scene = s * R @ reference + t` from input poses. It averages the paired orientation relations and fits a positive scale and translation to the paired camera centers. It saves the transform before opening held-out images. The transform applies to both renders and to all reference depth rays. The scene manifests retain their relative-scale labels. Input center RMSE is **0.280 m** and mean orientation error is **2.139°** after alignment.

```text
s = 0.255514022 scene units per meter
R = [[ 0.987729813,  0.038073034,  0.151460424],
     [-0.027757448,  0.997185335, -0.069648638],
     [-0.153685849,  0.064589881,  0.986006494]]
t = [0.036111879, -0.062026874, 0.624258872]
```

The CPU evaluator rendered the observed Gaussians at 640×480 with the same held-out intrinsics and transformed poses. PSNR and SSIM use every valid reference pixel, with uncovered pixels rendered black. All four references had 307,200 valid pixels. Coverage is the fraction with alpha at least 0.25. Depth is alpha-weighted camera Z. The table compares depth on the intersection of both render masks and converts scene units to meters. The evaluator's individual `depth_rmse` fields use each render's own support and scene units.

| View | PSNR, dB initialized / fit | SSIM initialized / fit | Coverage initialized / fit | Common depth pixels | Common depth RMSE, m initialized / fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 476 | 9.164 / 9.381 | 0.3421 / 0.3654 | 56.0% / 58.7% | 172,160 | 0.4941 / 0.4996 |
| 536 | 11.362 / 11.965 | 0.5388 / 0.5735 | 78.2% / 81.7% | 240,236 | 0.4901 / 0.4915 |
| 596 | 10.354 / 10.510 | 0.3279 / 0.3387 | 56.1% / 57.6% | 172,279 | 0.4740 / 0.4748 |
| 671 | 11.251 / 11.602 | 0.3844 / 0.4100 | 63.5% / 66.2% | 195,155 | 0.5274 / 0.5242 |
| Mean of four views | **10.533 / 10.865** | **0.3983 / 0.4219** | **63.5% / 66.1%** | | **0.4964 / 0.4975** |

RGB improved on all four views. Common-support depth error increased slightly in three views and decreased in one. These are results from one synthetic room and one scored split. The 0.280 m input center residual contributes to uncertainty in geometry and rendering comparisons. In the side-by-side images, the picture frame and cushions have clearer edges after fitting. The doorway and ceiling have holes and the scene has substantial blur and displacement in both versions. The comparison images are in `artifacts/icl-nuim/run/renders/comparison-{476,536,596,671}.png`.

### Architectural completion

The reference occupancy mask uses independent RGB-D poses and depth only. It traces every second pixel in both axes onto the aligned 0.0996 m reconstruction grid. Valid voxels come from held-out ray endpoints or traversed free space, with a one-voxel surface margin. Reference input rays exclude independently visible cells. Also exclude voxels where the model already has evidence when scoring hidden completion. Voxels lacking reference rays remain unscored. The wider sweep produced 8,189 valid reference-hidden cells, including 982 occupied. Model evidence marked 186 of these cells as seen, leaving 8,003 cells and 958 occupied targets in the scoring mask.

| Result | Observed only | Architectural, initialized and fitted |
| --- | ---: | ---: |
| Hidden true positives / false positives / false negatives | 0 / 0 / 958 | 3 / 0 / 955 |
| Hidden occupancy IoU | 0.0000 | 0.0031 |
| Scored hidden cells left unknown | 8,003 | 8,000 |
| Inferred cells outside the hidden reference mask | 0 | 1,267 |
| Inferred cells overlapping independent reference free space across all reference rays | 0 | 292 |
| Inferred conflicts with model surface / free-space evidence | 0 / 0 | 0 / 0 |
| Model observed surface / free voxels retained | 3,011 / 11,974 | 3,011 / 11,974 |
| Unknown cells in the entire model grid | 45,927 | 44,657 |

The architectural run added 1,270 inferred voxels. The hidden score covered only three inferred cells. The 292 broader free-space conflicts include cells visible in the reference inputs. Grid size, input alignment error, and sampled ray coverage limit spatial precision. The inferred mesh is evaluated through the occupancy layer. PSNR, SSIM, and depth scores describe the observed Gaussian layer.

### Execution and replay

The RTX 5060 Laptop GPU ran the low-VRAM profile with DA3 CUDA BF16 inference, Torch 2.10.0+cu128 and gsplat 1.5.3. The run exported 23,062 Gaussians from 70,959 cross-view-supported samples. The two replay runs used the initialized `observations.npz` byte for byte. `verify-scene.py` confirmed that the 40-step fit held centers, rotations, camera calibration, observations, occupancy arrays, point support, and the inferred mesh fixed while changing Gaussian scales, opacities, and colors. The observed-only control preserved the observed point and Gaussian exports and both evidence-count arrays.

| Wall time, seconds | Fresh initialized | Cached 40-step fit | Cached observed-only |
| --- | ---: | ---: | ---: |
| Decode | 0.2008 | 0.2018 | 0.2037 |
| Select | 0.1773 | 0.1801 | 0.1808 |
| Geometry, including model load or cache read | **1.2688** | **0.0253** | **0.0242** |
| Fusion | 0.1591 | 0.1658 | 0.1606 |
| Visibility | 0.3036 | 0.3061 | 0.3040 |
| Completion | 0.0793 | 0.0784 | 0.0142 |
| Gaussian stage, including fit and PLY export | 0.0013 | **1.7085** | 0.0012 |
| Other export | 0.0102 | 0.0113 | 0.0094 |
| Total including startup | **5.4645** | **3.3756** | **1.5965** |

| CUDA allocator peak, bytes | Allocated | Reserved |
| --- | ---: | ---: |
| Geometry, fresh DA3 inference | 433,940,992 | 616,562,688 |
| Geometry, cached replays | 0 | 0 |
| Gaussian stage, cached 40-step fit | 10,035,200 | 12,582,912 |

The timings are one sequential run per variant. Runtime and extension caches were warm. The fresh run performed DA3 inference. The other two read the saved observations and ran downstream stages. Torch peaks exclude driver and context memory. In the CPU scoring pass, reference preparation took 10.81 s, scoring and render export took 8.19 s, and comparisons took 0.20 s.

Run the following from the repository root on the existing CUDA setup. Pick a fresh run directory for each replay.

```sh
source artifacts/verification/cuda-env.sh
.venv/bin/outframe doctor
.venv/bin/python scripts/verify-cuda.py

root=artifacts/icl-nuim
run="$root/run-replay"
.venv/bin/python scripts/benchmark-icl-nuim.py prepare
mkdir "$run"
.venv/bin/outframe reconstruct "$root/inputs.mp4" --profile low-vram --device cuda \
  --out "$run/initialized"
.venv/bin/python scripts/verify-scene.py "$run/initialized"
.venv/bin/python scripts/benchmark-icl-nuim.py align --run "$run"

for variant in optimized observed; do
  mkdir "$run/$variant"
  cp "$run/initialized/observations.npz" "$run/$variant/observations.npz"
done
.venv/bin/outframe reconstruct "$root/inputs.mp4" --profile low-vram --device cuda \
  --optimization-steps 40 --out "$run/optimized"
.venv/bin/outframe reconstruct "$root/inputs.mp4" --profile low-vram --device cuda \
  --completion none --out "$run/observed"
.venv/bin/python scripts/verify-scene.py "$run/optimized" --initialized "$run/initialized"
.venv/bin/python scripts/verify-scene.py "$run/initialized" --baseline "$run/observed"
.venv/bin/python scripts/benchmark-icl-nuim.py score --run "$run"
.venv/bin/outframe evaluate --config "$run/evaluation.toml"
```

The measured run is in `artifacts/icl-nuim/run/`. It contains `alignment.json`, `evaluation.toml`, `metrics.json`, the aligned references, raw rendered RGB/alpha/depth, panels, and per-variant logs. The frozen alignment SHA-256 is `4c01f2026e7e31b223788fc5aae8fa3abe04a70291b4e4a016c445afccc12dd7`. The original four-view occupancy report is in `nearby-reference-metrics.json`.

A second fresh-inference run in `run-replay/` reproduced the alignment values, initialized splats and scores, coverage, and occupancy scores exactly. The CUDA fit produced slightly different rendering parameters across runs. The largest per-view changes were 0.0000062 dB PSNR, 0.00000087 SSIM, and 0.000000060 m common-support depth RMSE. The reported differences between initialized and fitted renders held on replay.

### Viewer and checks

The optimized export was registered as `icl-nuim-optimized` in the isolated `artifacts/icl-nuim/server` job store and served at port 8170. Using `superset-browser` with Paradev CLI 2.0.12, the scene loaded with relative scale, orbited to a changed Gaussian view, and displayed the combined, inferred-only, and unknown layers. The browser console captured no errors. An initial screenshot pass selected the concurrent phone upload and some captures lagged the live layer. The final captures in `artifacts/icl-nuim/browser-pane/` were taken after reselecting the benchmark job and waiting for the new frame.

The production build and all 28 Python tests passed. Playwright with Chromium 158.0.8127.88 checked the optimized benchmark scene, all provenance modes, and the Gaussian PLY download in 5.0 s. A separate pinned phone upload passed in 14.8 s. Restarting the server recovered both completed jobs and served the exact benchmark manifest. The temporary server was stopped. Build, test, browser, and restart logs are under `artifacts/icl-nuim/`.

On a fresh checkout, register a completed optimized replay in the isolated job store before starting the viewer. Run this once for that store.

```sh
.venv/bin/python - "$run" <<'PY'
import shutil
import sys
from pathlib import Path

from outframe.api import JobStore
from outframe.pipeline import Settings
from outframe.scene import read_scene

source = Path(sys.argv[1]) / 'optimized'
manifest = read_scene(source)
store = JobStore(Path('artifacts/icl-nuim/server').resolve())
store.initialize()
job_id = 'icl-nuim-optimized'
job_dir = store.jobs / job_id
shutil.copytree(source, job_dir / 'scene')
shutil.copyfile('artifacts/icl-nuim/inputs.mp4', job_dir / 'source.mp4')
store.enqueue(job_id, 'ICL-NUIM kt0 optimized.mp4', 'source.mp4', Settings(**manifest['settings']))
assert store.claim()['id'] == job_id
store.finish(job_id, 'completed', quality=manifest['quality'])
PY
```

```sh
.venv/bin/pytest -q
npm --prefix frontend run build
.venv/bin/outframe serve --root artifacts/icl-nuim/server --port 8170
# In another terminal
OUTFRAME_CHROMIUM=/usr/bin/chromium OUTFRAME_BROWSER_JOB=icl-nuim-optimized \
  npm --prefix frontend run test:browser -- --output=../artifacts/icl-nuim/browser-optimized
OUTFRAME_CHROMIUM=/usr/bin/chromium \
  npm --prefix frontend run test:browser -- --output=../artifacts/icl-nuim/browser-upload
```

The next quality gate is a preregistered split in a second indoor scene with independent depth and poses. Reduce the input pose alignment residual and check completion against wider independent geometry before using the current scores to tune plane extrapolation.

## Room upload diagnosis and reference-camera control

### Room capture and input coverage

The private room upload is a 16.16 s portrait recording at 1080×1440. Outframe decoded 68 candidate frames. The original eight-view scene used 0.48–7.65 s and kept 39,776 of 83,288 candidate depth samples. The original 12-view selector still ended at 7.88 s. The original Gaussian render shows blur around the desk, a broken cabinet outline, and large holes near the floor. The inferred-only view shows strips of plane extrapolation around the fragmented observed surfaces. The recorded bed and far wall appear in the later half of the clip.

The short-range feature graph split at 8.11 s. Its largest two components held 35 and 26 frames. Matching across the components found views of the same cabinet and curtains after the turn. The selector now checks a bounded set of sharp anchors across the split. It requires corroboration at distinct frame endpoints in both segments, an off-plane motion match, and at least five selected views per segment. It repeats the overlap check on the actual selected frames. It considers one additional segment. An eight-view prototype that rejoined both segments dropped support to 26,325 samples and made the room visibly sparser. The final budget guard preserves the original eight-view result byte for byte on this clip.

| Same private input | Original selection, 12 frames | Rejoined selection, 12 frames |
| --- | ---: | ---: |
| Selected time range | 0.48–7.88 s | 0.48–13.87 s |
| Nearby overlap / parallax pairs | 18 / 9 | 10 / 6 |
| Cross-view supported depth samples | 77,494 | 61,467 |
| Gaussian exports | 22,651 | 23,271 |
| Observed surface / free cells | 3,202 / 6,804 | 1,816 / 3,592 |
| Inferred / unknown cells | 1,780 / 58,390 | 1,285 / 39,003 |
| Inferred overlaps with model surface / free space | 0 / 0 | 0 / 0 |

The occupancy grids adapt to each scene's bounds. Their counts describe each export. The footage has no registered camera or depth reference, so the room comparison checks visible coverage and provenance. The final selected timestamps are `0.482400, 2.170911, 2.667811, 4.756689, 5.962689, 6.203889, 7.648789, 8.849822, 10.055822, 11.250611, 13.148311, 13.871911` s.

In the browser, the rejoined export shows more of the curtain-side floor and furniture on the right. The bed and far wall are still fragmented. The cabinet and desk remain blurred, and large gaps are visible after orbiting. The 40-step fit changed appearance but the gaps persisted. The viewer compares equivalent orbit gestures around each scene's own bounds. The before-and-after captures are `room-comparison-12.png` and `room-comparison-12-fit.png` in the local evidence directory.

### Fixed-depth camera control

The ICL-NUIM control uses the same eight RGB inputs and four held-out views listed above. It changes the input extrinsics and intrinsics together. The DA3 depth, confidence, and RGB arrays are reused byte for byte. The control reruns the existing fusion, completion, and Gaussian initialization. The diagnostic observations have a distinct cache signature.

The scale is the median of eight per-view median ratios between DA3 predicted optical-axis depth and positive registered input depth resized to the prediction raster. The ratios use the normal valid-depth and confidence mask. The fit yielded `0.306756730` scene units per meter. Average paired input orientations and the camera-center centroids set the rotation and translation at that fixed scale. The DA3 input center RMSE under this alignment was **0.242 m** and the mean orientation error was **2.139°**. The predicted horizontal focal length on the 252×196 raster was 278–290 px, while the reference value was 189.47 px. The same frozen transform and scaled reference depth apply to both sides. All calibration uses input references.

Frame 596 exposed an evaluator failure. An off-axis near-camera splat expanded across the entire frame, giving 100% apparent coverage and 2.73 m depth error. A 5 cm near clip alone still left 2.68 m error. The final comparison applies the same 5 cm clip to both variants and uses the padded-frustum covariance clamp also used by the installed gsplat 1.5.3. The clamp bounds the covariance derivative while preserving the projected center. The earlier unclipped and near-clip-only results are retained in the local evidence. The historical benchmark above used the earlier compositor and pose-based scale.

| Held-out view | PSNR, dB DA3 / reference cameras | Coverage DA3 / reference cameras | Common support, pixels | Depth RMSE, m DA3 / reference cameras |
| --- | ---: | ---: | ---: | ---: |
| 476 | 8.953 / 19.526 | 53.6% / 95.8% | 163,974 | 0.4861 / 0.1499 |
| 536 | 11.489 / 18.306 | 79.0% / 96.3% | 233,810 | 0.4720 / 0.1572 |
| 596 | 10.327 / 15.004 | 56.4% / 87.7% | 158,833 | 0.4788 / 0.2139 |
| 671 | 10.987 / 18.081 | 62.0% / 93.0% | 189,237 | 0.3488 / 0.1619 |
| Mean | **10.439 / 17.729** | **62.8% / 93.2%** | | **0.4464 / 0.1707** |

Mean SSIM rose from 0.3951 to 0.7180. Depth RMSE uses only reference-valid pixels with alpha at least 0.25 on both renders. The reported camera-Z value averages contributing splats with alpha weights. The known cameras reduce error on this synthetic split, with the pose and focal-length effects still to be isolated. Blur and holes remain visible even with the known cameras.

The broader independent depth sweep flagged 657 of 1,270 inferred cells as free with DA3 cameras and 272 of 1,296 with reference cameras. It flagged 1,906 of 3,011 and 1,053 of 3,337 observed surface cells, respectively. The comparison is approximate because the grids have different footprints and cell widths, 0.0830 m and 0.1132 m. Zero inferred cells overlap either variant's own surface or free-space evidence.

### Reproduction and checks

```sh
source artifacts/verification/cuda-env.sh
evidence=artifacts/verification/room-quality
.venv/bin/python scripts/benchmark-icl-nuim.py camera-control --run "$evidence/control-replay"

# Use the saved source.mp4 path from the private room job.
video=artifacts/server/jobs/JOB_ID/source.mp4
.venv/bin/outframe reconstruct "$video" --profile low-vram --keyframes 12 \
  --out "$evidence/room-replay"
.venv/bin/python scripts/verify-scene.py "$evidence/room-replay"
```

The room control at 12 views used the original selector from `07f3360` in the same pipeline. Both variants used 252 px, an identical Gaussian budget, and architectural completion. The pinned phone clip and fixed ICL input split reproduced their original keyframes and Gaussian exports. The fixed eight-frame ICL split checks unchanged behavior when extra views cannot be added. It has identical held-out scores under the corrected evaluator.

Playwright uploaded the private video through a fresh local worker with 12 keyframes. The uploaded job's selected times and Gaussian, occupancy, and inferred exports matched the CLI run. Chromium orbited all four 12-view scenes and captured the points, combined, inferred, and unknown modes. The initial browser capture stalled in the desktop pane and the first automation retries failed while reading the upload response. Polling the local API for the submitted job and then opening it in Chromium completed the check. The original server on port 8000 stayed running. The isolated verification server was stopped. All 31 Python tests, the frontend build, Ruff, and the Playwright viewer checks passed.

The reports, alignments, held-out panels, keyframe and depth sheets, browser captures, and decision trail are in ignored `artifacts/verification/room-quality/`. The 12-view reconstructions peaked at 462,484,992 bytes allocated and 660,602,880 bytes reserved in the CUDA geometry stage. A separate 40-step replay used cached geometry and preserved cameras, occupancy, and Gaussian centers exactly within each variant. These are single-run allocator observations. No timing comparison was measured.

The next quality gate is to separate focal-length error from pose error on ICL-NUIM, then test the better camera estimate on a second indoor reference sequence. Rejoining views extends what the scene can cover when the budget allows.

## Mixed-data occupancy training

The completion U-Net trained for 15 epochs on the RTX 5060 Laptop GPU with Torch 2.10.0+cu128. The run used 16³ grids, width 8, batch size 6, and seed 73. Across 15 epochs, training loss fell from 1.0810 to 0.2923 and fixed-validation IoU rose from 0.6792 to 0.7827. Epoch 15 won the fixed validation comparison. The 0.7704 IoU at epoch 14 was below the previous winner at epoch 13, so the checkpoint stayed at epoch 13 until epoch 15 finished. Each epoch also evaluated two different procedural probe rooms. The run used 30 distinct rooms from a reserve of 60.

### Data and labels

| Source | Training | Fixed validation | Probe reserve | Test |
| --- | --- | --- | --- | --- |
| Generated rooms | 144 rooms, IDs 30–173 | 24 rooms, IDs 174–197 | 60 rooms, IDs 198–257 | 24 rooms, IDs 258–281 |
| ICL-NUIM, synthetic RGB-D | 32 crops from office kt2 | | | 32 crops from living room kt0 |
| TUM RGB-D, sensor captures | 32 crops from Freiburg 1 desk | | | 32 crops from Freiburg 3 structure texture far |

The corpus has 208 training samples and 88 test samples. Each external scene contributed 64 registered depth views. The preparation script aligns registrations, samples positive depth rays, and traces them into 0.20 m voxels. Each crop uses one to three frames as input. The other views supply supervision inside that crop. Voxels with conflicting reference evidence or no measured reference stay invalid. The input marks its own observed surface and free space. The external labels measure ray-supported occupancy inside each crop. They cover only the space the source captures can supervise.

The median depth reprojection residual between adjacent sampled views was 0.0012 m for ICL office, 0.0007 m for ICL living room, 0.0096 m for TUM desk, and 0.0103 m for TUM structure. TUM uses the dataset's registered depth scale at 5,000 units per meter and interpolated motion-capture poses. The converter records view timestamps, per-sample digests, and archive pins in `manifest.json`. ICL-NUIM is CC BY 3.0. TUM RGB-D is CC BY 4.0. [ICL-NUIM source and license](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html) · [TUM source and license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [TUM file formats](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

Manifest SHA-256 is `ed2bfeda387b521aa3cdd3529b4e30217fe50c30a01f2501a5ca988ddfd73254`. Source URLs and all six archive and pose checksums are in [scripts/prepare-completion-data.py](../scripts/prepare-completion-data.py). Dataset files and checkpoints stay under ignored artifacts.

### Held-out results

The previous procedural-only smoke configuration was rerun and its epoch-12 weights tested on these same 88 examples. Both checkpoints were reloaded and scored on CPU for this comparison. IoU measures overlap of predicted and reference occupied cells inside the valid unknown mask. The new run changes both data mix and training budget. This comparison measures the combined change.

| Test source | Procedural-only epoch 12 IoU | Mixed-data epoch 15 IoU |
| --- | ---: | ---: |
| Never-seen generated rooms | 0.6752 | 0.8005 |
| ICL-NUIM living room | 0.1934 | 0.2194 |
| TUM Freiburg 3 structure | 0.1341 | 0.2750 |
| All valid unknown voxels pooled | **0.4380** | **0.5600** |

Across the full test set, raw free-space violations fell from 5.71% to 1.18% and observed-surface recall rose from 73.08% to 98.79%. Pooled Brier score fell from 0.1864 to 0.1364. The ICL loss rose from 1.227 to 1.314 despite a higher occupancy IoU. The fixed validation and rotating probes are procedural. Each external test source has one held-out scene, with correlated crops inside that scene. External completion quality remains low.

The single-frame TUM spot check used crop `tum-rgbd-freiburg3-structure-far-000.npz`, the first one-frame crop from that test scene. On its 526 valid hidden voxels, IoU went from 0.1335 to 0.1585. The selected checkpoint still missed much of the hidden structure. `single-image-example.png` shows the corresponding RGB frame, input occupancy, predictions, and reference on one horizontal slice. The RGB image is context for the registered depth input.

Use the [training and evaluation commands](TRAINING.md#run-the-15-epoch-mixed-data-experiment) to reproduce the run. A second CUDA run saved after epoch 7 and resumed through epoch 15. It replayed the same probe IDs and selected epoch 15 again. Its pooled test IoU was 0.5659. The largest difference in fixed-validation IoU between runs was 0.0111. The CPU resume regression check matches uninterrupted training exactly on its fixture. CUDA comparisons should allow for run-to-run variation.

The CUDA allocator peaked at 18,215,424 bytes allocated. This is training allocator memory for this small model. All 32 Python tests and changed-file Ruff checks passed. The retained checkpoint is `artifacts/training/occupancy15/mixed/best-checkpoint.pt`, SHA-256 `f520f1f929fb2b7a308b722b32acd73c942c9b2347ca1a8637a8d95af2e34e3c`. The learned model remains an experiment. A production promotion needs wider validation on external scenes, including partial occupancy built from estimated cameras and depth.

### Local viewer preview of epoch 15

`scripts/preview-learned-completion.py --server-root artifacts/server --job SOURCE_JOB_ID --checkpoint artifacts/training/occupancy15/mixed/best-checkpoint.pt` publishes a separate viewer job from a completed local reconstruction. It resamples saved voxel evidence into one 16³ Y-up cube in relative scene units. It keeps scores at or above 0.90 within two coarse cells of observed surfaces, then masks all observed surface and free-space voxels at the original resolution. The mesh shows exposed faces of the predicted voxels. Scores are model outputs and lack calibration for real rooms.

On the private 20-keyframe room upload, the preview kept 115 coarse predictions and mapped them to 27,336 inferred voxels, compared with 3,894 from architectural completion. It retained 11,551 observed surface and 31,485 observed free voxels with zero inferred overlaps. The 71,316 Gaussians, saved depth and camera arrays, observed points, and point support matched the source exports byte for byte. This was a replay using its saved evidence. The predictions form visible coarse blocks and the room has no independent geometry for an accuracy claim. Chromium verified orbit and provenance modes. The in-app browser opened the new job in the combined view. Screenshots, job ID, and verification output are in ignored `artifacts/verification/learned-preview/`.

### Overnight mixed-data run, 2026-11-30

Warm-started the epoch-15 winner on the local RTX 5060 at 01:08 IST with a fresh AdamW optimizer and learning rate 0.00015. The corpus expanded to 1,184 training samples, 216 validation samples, and 248 test samples. It adds 240 generated rooms and Hypersim crops from 23 training, six validation, and five test scenes. Two planned Hypersim scenes had fewer than 32 valid crops and were excluded by the preparation check. The Hypersim inputs keep the dataset's official splits. Each archive uses registered depth, known poses, and measured validity masks. [Hypersim coordinate conventions and CC BY-SA 3.0 license](https://github.com/apple-aiml-research/ml-hypersim)

The overnight manifest SHA-256 is `0f8d0944c40747a143d6437d04e0a8d4cfad38cfb47ac53f11af7f2d0fa7b4de`. It records the upstream metadata revision, downloaded member digests, scene assignments, and reprojection checks. `scripts/expand-completion-hypersim.py` prepares the corpus using `h5py==3.15.1`. Fixed validation ranks equal weight per source. Generated probes run twice per epoch from a separate seed. The controller defers holdout scoring until after the 06:00 IST training cutoff. It then evaluates the trained winner and the original checkpoint on the same data. The new Hypersim test scenes are the fresh holdout.

The short GPU preflight completed 20 epochs and respected its eight-second cutoff with the test split deferred. It peaked at 19,318,784 bytes of Torch CUDA allocations. The full suite passed 33 tests. The overnight run state, effective config, launcher, and logs are under ignored `artifacts/training/overnight-20261130/`.

The trainer stopped at 06:00 IST after 4 hours and 51 minutes and 14,711 additional epochs. It evaluated 29,422 distinct generated probes and recorded zero trainer retries. The final stage peaked at 35,778,560 bytes of Torch CUDA allocations. The fixed validation score, the mean of procedural and Hypersim IoU, started at 0.4959, peaked at 0.6253 after 200 additional epochs, and ended at 0.5719. Test scoring finished at 06:00:05. Open `morning.md` for the local report.

Both models scored the same 248 held-out crops. The table reports occupancy IoU in valid unknown cells. Hypersim contains five new held-out rooms. The other test sources were scored in the previous experiment.

| Held-out source | Crops | Epoch-15 parent IoU | Overnight winner IoU |
| --- | ---: | ---: | ---: |
| Generated rooms | 24 | 0.8005 | 0.8494 |
| ICL-NUIM | 32 | 0.2194 | 0.4337 |
| TUM RGB-D | 32 | 0.2750 | 0.4718 |
| Hypersim | 160 | 0.1237 | 0.2965 |
| Pooled | 248 | 0.2659 | 0.4599 |

Across the test set, raw free-space violations fell from 1.61% to 0.08%. Observed-surface recall rose from 98.07% to 99.78%. The overnight checkpoint benefited from the combined change in data and training. The benchmark measured occupancy completion from registered depth. Accuracy with phone-video depth and camera estimates remains unmeasured.

The retained checkpoint is `artifacts/training/overnight-20261130/model/best-checkpoint.pt`, SHA-256 `f7468d9ef17568957777f0bbd79f54c88c47eeadd82daa508607d32cd3e6183f`. A CPU replay reproduced both test reports byte for byte. The commands below record the preparation and training invocation and replay the saved test scores. For a new run, use a new output path and a future cutoff. The controller increased the epoch cap by 2,000 each stage and used `--resume` from its latest `checkpoint.pt`.

```bash
run=artifacts/training/overnight-20261130
parent=artifacts/training/occupancy15/mixed/best-checkpoint.pt
PYTHONPATH="$run/deps" .venv/bin/python scripts/expand-completion-hypersim.py \
  --root "$run" --parent-manifest artifacts/training/occupancy15/manifest.json
.venv/bin/outframe train --config "$run/run-config.toml" --initialize-from "$parent" \
  --stop-at "$(date -d '2026-11-30 06:00:00 +0530' +%s)" --defer-test
.venv/bin/outframe evaluate-completion --checkpoint "$parent" --manifest "$run/manifest.json"
.venv/bin/outframe evaluate-completion --checkpoint "$run/model/best-checkpoint.pt" \
  --manifest "$run/manifest.json"
```

## Gaussian detail refinement

The latest private room upload used 20 keyframes at 504 px and exported 68,998 initialized Gaussians. In matched views, the source frames had sharper shelf, picture-frame, and laptop edges than the reconstruction. Initialization gives each fused point an isotropic footprint and averages its colors within the fusion cell. The CUDA fit adjusts color, anisotropic scale, and opacity. The added loss compares RGB gradients between neighboring pixels whose render alpha exceeds 0.25. The UI's **Refined (NVIDIA GPU)** choice runs 120 steps.

With cached geometry, the old RGB-only loss at 120 steps raised mean room input-view PSNR from 16.06 to 18.18 dB. Adding the gradient loss reached 18.21 dB, and SSIM rose from 0.640 to 0.648. These metrics use the same 20 input-view cameras against their decoded 480×640 RGB frames. The high-resolution target and smaller starting splats did not beat that comparison. A separate prototype used 169,777 splats from finer fusion cells. Even with the gradient loss, its SSIM was 0.624 and coverage was 85.1%, compared with 88.4% for the retained fit. Tests and metrics for the discarded variants are local in `prototype-room/` and `prototype-dense-room/`.

The held-out test reuses ICL-NUIM kt0 frames `476, 536, 596, 671` and the frozen input-depth alignment from the reference-camera control. The evaluator scored all valid RGB pixels. Coverage counts pixels with alpha at least 0.25. The 40-step historical fit and a 120-step RGB-only prototype used the same geometry. The table reports means across the four views.

| Fit | PSNR, dB | SSIM | Coverage |
| --- | ---: | ---: | ---: |
| Initialized | 10.439 | 0.3951 | 62.8% |
| RGB-only, 40 steps | 10.763 | 0.4153 | 65.4% |
| RGB-only, 120 steps | 11.143 | 0.4400 | 68.7% |
| RGB and gradient loss, 120 steps | 11.164 | 0.4448 | 68.8% |

Depth RMSE on pixels covered by both initialized and refined renders rose from 0.4498 to 0.4669 m. The results establish a rendering gain for this split. The remaining depth and camera errors limit novel-view detail. The production CLI replay and prototype agreed to within 0.001 dB and SSIM 0.0001. A check for near-identical individual splat parameters failed, so the comparison uses rendered output and exact evidence checks.

The browser comparison showed clearer shelf and furniture outlines in the same view. Small textures and gaps remained visible. The fresh refined upload kept exactly the same cameras, Gaussian centers and rotations, point support, saved observations, occupancy arrays, and inferred mesh as the original. Both have 2,327 inferred voxels with zero overlaps with observed surface or free-space evidence. The private capture lacks independent geometry.

The fresh private upload took 5.2167 s in geometry and 6.0609 s in the Gaussian stage, including fitting and PLY export. The stages peaked at 1,667,792,384 and 53,668,864 bytes of Torch CUDA allocations, respectively. Geometry reserved 2,527,068,160 bytes, and the same reservation remained in the Gaussian stage. The cached ICL-NUIM replay spent 0.0278 s loading geometry and 1.8228 s in the Gaussian stage, which peaked at 12,521,984 bytes allocated and 18,874,368 bytes reserved. These are single runs on the local RTX 5060.

```sh
source artifacts/verification/cuda-env.sh
evidence=artifacts/verification/splat-detail
mkdir -p "$evidence/icl-production"
cp artifacts/icl-nuim/run/initialized/observations.npz "$evidence/icl-production/"
.venv/bin/outframe reconstruct artifacts/icl-nuim/inputs.mp4 --profile low-vram \
  --device cuda --optimization-steps 120 --out "$evidence/icl-production"
.venv/bin/python scripts/verify-scene.py "$evidence/icl-production" \
  --initialized artifacts/icl-nuim/run/initialized
.venv/bin/outframe evaluate --config "$evidence/holdout-final/evaluation.toml"
```

The local evidence directory holds the private upload job ID, matched room renders, the held-out evaluation config and renders, and browser screenshots. The CLI scene check, 33 Python tests, Ruff, and the frontend build passed. Chromium passed both pinned-phone upload paths and the private refined scene's orbit, provenance layers, and PLY download with no page errors. The Paradev pane opened the refined room and showed the new detail control after a fresh navigation. A diagnostic probe against the cached older page raised an error before that navigation.

## Training and Android export, 2026-11-30

The daytime run uses the overnight epoch-200 checkpoint as its starting point. It retains the 85,985-parameter occupancy model and the 16³ evidence grid. It trains with AdamW at 0.00012, batch size 16, and seed 2026113016. Two new generated probes run each epoch. Fixed validation selects the best checkpoint. The controller stops optimizer updates at 16:00 IST and then compares the selected checkpoint with the parent on fresh and previously scored test scenes. It exports the selected checkpoint to ONNX afterward.

The corpus adds 39 Hypersim training scenes, 12 validation scenes, and 10 test scenes to the pinned partitions. A truncated range response left one training scene incomplete. The offline pass recovered the other 61 scenes from the verified cache. ARKitScenes contributes 384 training, 128 validation, and 192 test crops from 22 distinct visits. The per-visit median adjacent depth reprojection errors span 6.4–20.2 mm. The cache regenerated the same ARKitScenes manifest without network access. ETH3D contributes 128 training crops from four Vicon-area sequences and 64 test crops from two tours of a lab outside that capture area. Its median adjacent depth reprojection errors range from 1.3 to 5.5 mm. Dataset assets stay local for this research run. [Hypersim](https://github.com/apple-aiml-research/ml-hypersim) · [ARKitScenes dataset and license](https://github.com/apple-aiml-research/ARKitScenes) · [ETH3D format](https://eth3d.ethz.ch/slam_documentation) · [ETH3D license](https://eth3d.ethz.ch/)

`scripts/combine-completion-data.py` validates checksums and preserves previous split assignments. The frozen corpus contains 2,944 training crops, 728 validation crops, and 824 test crops. Of the test crops, 576 are from scenes unseen by the previous checkpoint. The corpus SHA-256 is `6946822dc07104f8e5eea13420bf621faf592446d76fc318ee1c11e66d026205`. Training started at 09:11:56 IST with 1,000-epoch stages. The controller saves an atomic checkpoint after each epoch and resumes it after retriable failures.

The full cutoff, scoring, export, and report preflight ran on previously scored data. A broader desktop ONNX Runtime CPU preflight covered 216 prior validation crops, 128 ARKitScenes validation crops, and 32 earlier test crops. The largest probability drift from PyTorch was 0.000276. The evidence-masked output had zero 0.90 classification changes and no observed or free-space overlaps in these preflights. Final export verification uses the selected checkpoint. The live logs, data pins, and final `RESULTS.md` are under `artifacts/training/phone-20261130/`. See the [Android export command](TRAINING.md#export-a-completion-checkpoint-for-android).

The deadline controller stopped at 16:00 IST after 8,904 additional epochs and selected additional epoch 22 by the fixed equal-source validation score. Mean validation IoU across sources rose from 0.5275 to 0.5779. On 576 fresh held-out crops, pooled unknown occupancy IoU rose from 0.3516 to 0.4314, while observed-free violations fell from 0.107% to 0.082%. Per-dataset fresh test IoU was 0.4098→0.4458 on Hypersim (320 crops), 0.3373→0.4385 on ARKitScenes (192), and 0.2656→0.3229 on ETH3D (64). These are registered-depth occupancy metrics, not RGB render sharpness or full-room reconstruction accuracy. The 248 previously scored crops rose from 0.4599 to 0.4895 pooled IoU.

The saved winner exported to a 367,781-byte ONNX model with SHA-256 `0ae4375ffdd6827e7700d202197315a6a5bd2588b4df49ac59a91ced557ed751`, tied in `contract.json` to checkpoint SHA-256 `9bf02157ac9518755cc7c9cf441f8530a151d70ec2223e70a42c0018e379f242`. PyTorch and desktop ONNX Runtime CPU differed by at most 0.0001288 in output probability across the 728 validation crops; the fixture and validation checks found no evidence-mask violations or inferred overlaps with observed surface/free space. A signed 43.2 MB APK bundles this exact model for Android CPU. Its prepared-grid fixture passed in an Android 7.0 (API 24) x86_64 emulator with max probability error `3.13e-5`, no threshold changes, and 1.85 ms measured inference. The APK also contains ARM64 ONNX Runtime libraries, but neither an ARM64 device nor the target Nothing Phone (4b) was connected for testing. This app only exercises completion on an already-prepared voxel grid; it does not scan room video or run DA3, camera estimation, fusion, or Gaussian rendering on the phone. APK SHA-256 is `15e2da74814cb5e16eb18786b1298530dc008b0c631f7915bbe1f67b0dee0197`. The first emulator launch failed because its script forced an unreachable ADB socket; removing that override let the same signed APK install and pass. The attempt and replay logs remain under the ignored run directory.

### Apply the daytime winner to the private room clip

The source is `Room (refined detail).mp4` (25.37 s, 1080×1440, SHA-256 `ad33bc1efab7baac82dafccf4ecae6baa4fbfb543dcd6c3dc6c38ba285e74202`), local source job `127265036b434fde92155b6a264e26a5`. It is the same video as `VID_20261130_081420838.mp4`. This check reused its saved reconstructed grid and cameras, so it tests completion on the actual room evidence without rerunning depth/pose inference or Gaussian fitting. The input did not include an independent room scan or registered reference geometry.

The daytime winner (additional epoch 22, checkpoint SHA-256 `9bf02157ac9518755cc7c9cf441f8530a151d70ec2223e70a42c0018e379f242`) and its overnight epoch-200 parent were each applied to that same grid with `scripts/preview-learned-completion.py`. The winner marks 38,030 voxels inferred, compared with 28,964 for the parent; 24,824 are shared, 13,206 appear only in the winner, and 4,140 appear only in the parent. Both previews preserve the source observed surface/free-space arrays, grid origin and cell size, point support, depth/camera observations, point PLY, and Gaussian PLY exactly. Both report zero overlap with observed surface and free-space masks. Those masks are explicitly enforced by the preview, so this is an evidence-preservation check, not a real-room accuracy measure.

In the browser, the winner fills more of the large gaps with broad, blocky surfaces. It adds no fine texture or Gaussian detail, and its larger filled volume cannot be called more accurate without a reference scan. The source room job remains unchanged. The two local preview job IDs are `1b950277c0b24f7ba1ab01168e480953` (parent) and `88e1e01ffabd495cbfa31f7aaafb061e` (winner). Browser captures and exact array/hash comparisons are under ignored `artifacts/verification/learned-phone-test/`.

The exported ONNX model also ran on Android Runtime in an API 24 x86_64 emulator with the room's actual prepared 16³ tensor bundled as its fixture. It returned 261 allowed inferred cells, zero observed-surface/free-space overlaps, zero threshold changes against PyTorch, and maximum probability error `4.13e-6`. Two emulator runs measured 2.81–4.90 ms for the single model forward pass; this is not a Nothing Phone performance measurement. The room-fixture APK is `artifacts/verification/learned-phone-test/android-room-smoke.apk`, SHA-256 `866584360e0ba0a26133faead35bcb5e7c6f40c1014356defffb92994c65e685`; the exact tensor and desktop parity report are alongside it. The [Android result screen](../artifacts/verification/learned-phone-test/android-room-emulator/device-screen.png) shows the room fixture output.

```sh
room=127265036b434fde92155b6a264e26a5
.venv/bin/python scripts/preview-learned-completion.py --server-root artifacts/server \
  --job "$room" --checkpoint artifacts/training/overnight-20261130/model/best-checkpoint.pt
.venv/bin/python scripts/preview-learned-completion.py --server-root artifacts/server \
  --job "$room" --checkpoint artifacts/training/phone-20261130/model/best-checkpoint.pt
```

These commands prepare the corpus. The pinned `h5py==3.15.1` sits in the overnight run's ignored dependencies. For the exact Hypersim replay, use its saved source cache and add `--cached-only`.

```sh
run=artifacts/training/phone-20261130
parent=artifacts/training/overnight-20261130
PYTHONPATH="$parent/deps" OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/expand-completion-hypersim.py --root "$run/expanded" \
  --parent-manifest "$parent/manifest.json" --train-scenes 40 --validation-scenes 12 --test-scenes 10
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/prepare-completion-arkit.py --root "$run/arkit"
PYTHONPATH="$parent/deps" OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/prepare-completion-eth3d.py --root "$run/eth3d"
.venv/bin/python scripts/combine-completion-data.py --output "$run/corpus" \
  --previous "$parent/manifest.json" "$run/expanded/manifest.json" \
  "$run/arkit/manifest.json" "$run/eth3d/manifest.json"
```

## Final Gaussian detail extraction experiment, 2026-11-30

This experiment kept the room's geometry fixed and tested whether the final Gaussian appearance fit can recover the table-cloth pattern and laptop details from original video RGB. Source: `Room (refined detail).mp4`, job `127265036b434fde92155b6a264e26a5`, SHA-256 `ad33bc1efab7baac82dafccf4ecae6baa4fbfb543dcd6c3dc6c38ba285e74202`. The source frames are 1080×1440; saved DA3 observations are 504×378. Native frames were decoded at the exact saved timestamps (maximum timestamp delta 0 s). The full-resolution RGB archive SHA-256 is `50fdd42984b1b33b910966636c96bd4a94cc9314af5c1f92e9f9ecb7505831cd`.

The fixed split held out views `[0,5,10,15]` and fit appearance only on `[1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19]`. The held-out RGB was excluded from fitting and train-only color initialization. All 20 saved depth maps and camera poses still define the frozen scene geometry, so the numbers below measure appearance, not independent reconstruction accuracy. The existing all-view production PLY includes the held-out RGB and is shown only as a non-blind visual reference.

The experiment initialized colors by projecting the frozen centers into the 16 training views, sampling original-size RGB where the saved low-resolution depth and confidence agreed, and averaging supported training-view colors. 68,930 of 68,998 centers got a training-view color. The low-RGB and native-RGB fits reused this same native-RGB color initialization, so that comparison isolates the resolution of the fitting targets; it is not a replay of the original low-resolution color-initialization path. The optimizer only changed RGB, opacity and scale; centers and rotations stayed fixed, and no camera or evidence file was written. The scripts compared the source and initial observations and splat geometry; saved hashes also confirm byte-identical observed point PLY, inferred mesh, occupancy arrays, and point support between those scenes (`artifacts/verification/final-extraction/run-01/invariant-hashes.json`). `src/outframe/splats.py::optimize` now accepts optional `gradient_weight` (default 0.75) to reproduce the loss ablation.

| Fit (same 16 training views) | Steps | Gradient weight | Held-out PSNR, dB | PSNR on intersection of all render supports, dB | SSIM | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low RGB, 504×378 | 120 | 0.75 | 16.866 | 18.833 | 0.7090 | 90.93% |
| Native RGB, 1080×1440 | 120 | 0.75 | 16.809 | 18.775 | 0.7104 | 90.90% |
| Native RGB, 1080×1440 | 400 | 0.75 | 16.818 | 18.651 | 0.7088 | 91.42% |
| Native RGB, 1080×1440 | 120 | 4.0 | 16.844 | 18.831 | 0.7140 | 90.99% |

The shared-support region covered 87.14% of each held-out image. On that exact common support, low-120, native-120, native-400, and edge-weight-4 SSIM were 0.7751, 0.7771, 0.7718, and 0.7803. The preregistered native-RGB success gate was +0.25 dB PSNR and +0.01 SSIM over low-120, with coverage loss no greater than one percentage point. No candidate passed it. More pixels alone did not materially change sharpness; 400 steps did not improve over 120; stronger edge loss made only a small SSIM change. The table pattern, laptop screen and keyboard remain visibly blurred in the contact sheets under `artifacts/verification/final-extraction/run-01/heldout-*/contact.jpg`.

The frozen source PLY has uniform initial isotropic scale 0.021554 scene units. Fitting's median scale remained about 0.0216; it did not shrink splats enough to restore high-frequency patterns. This supports a next hypothesis of final-only adaptive footprint splitting or a detail/texture layer, using training views only. It does not establish that this will help, and no candidate was promoted to production. Generative sharpening would not count as recovered measured detail.

Reproduction (from repository root, after the local CUDA environment is available):

```sh
source artifacts/verification/cuda-env.sh
PYTHONPATH=src .venv/bin/python artifacts/verification/final-extraction/extract-native-views.py
PYTHONPATH=src .venv/bin/python artifacts/verification/final-extraction/train-final-splats.py --preflight
PYTHONPATH=src .venv/bin/python artifacts/verification/final-extraction/train-final-splats.py
.venv/bin/pytest -q
```

One-step full-resolution preflight took 1.21 s and peaked at 238,255,104 allocated / 266,338,304 reserved CUDA bytes. Fits ran on the RTX 5060 Laptop GPU: low-120 1.62 s (42,802,688 / 65,011,712 bytes), native-120 2.22 s (246,830,080 / 293,601,280), native-400 7.53 s (247,188,480 / 293,601,280), and native edge-weight-4 2.25 s (246,461,440 / 293,601,280). Each pair is peak allocated / reserved during that fit; these are fitting memory figures, separate from inference. Python verification passed: 33 tests. No UI changed and no browser verification was needed because the candidate did not pass the promotion gate.

### Rejected inferred detail-point layer

A second final-stage diagnostic sampled original RGB every four pixels in the four closest fitting views for each held-out camera, unprojected those samples with the existing low-resolution DA3 depths and fixed cameras, and stored the resulting points in a separate inferred-detail PLY. It did not modify the observed scene PLY. This is a per-target-view diagnostic assembled from four source views, not a single static scene layer suitable for the viewer. The detail layer added 332,373–352,846 points per target. The side-by-side files are `artifacts/verification/final-extraction/run-01/detail-layer-{00,05,10,15}/reference-vs-detail.jpg`.

| Held-out view | Base PSNR | Detail PSNR | Base/detail PSNR on paired common support | Base/detail SSIM on paired common support | Coverage: base → detail |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15.197 | 16.550 | 17.920 / 17.795 | 0.7265 / 0.7173 | 92.0% → 97.2% |
| 5 | 19.927 | 20.036 | 19.894 / 19.980 | 0.7909 / 0.7828 | 93.7% → 94.3% |
| 10 | 12.997 | 16.309 | 17.997 / 17.108 | 0.7638 / 0.7166 | 86.4% → 99.7% |
| 15 | 19.114 | 19.341 | 18.986 / 19.089 | 0.8067 / 0.8044 | 91.6% → 99.2% |

On paired common support, mean PSNR fell from 18.699 to 18.493 dB and mean SSIM fell from 0.7720 to 0.7553. The larger full-image PSNR is mostly a coverage effect, not sharper texture. Side-by-side inspection shows dotted/ghosted surfaces and no clear recovery of the table pattern or laptop detail. Reject this construction and keep it separate from production. This does not rule out a texture system with stronger depth/pose alignment and multiview consistency checks.

The four target renders took 0.17–0.56 s each on the RTX 5060. Peak CUDA allocation was 66.6–84.9 MB and reservation was 90.2–109.1 MB per render. These are rasterization measurements, not inference or fitting timing. Detail point extraction and PLY writing ran on CPU and are not included. Full evidence and per-view reports are in `artifacts/verification/final-extraction/run-01/detail-layer-summary.json`.

### Browser check of the current room scene

At the user's request, reopened `http://localhost:8000/` in a fresh Paradev browser tab and selected production room job `127265036b434fde92155b6a264e26a5` in workspace `45459b8f-9cfc-4da0-9234-0e18330df552`. The page loaded 20 cameras, 68,998 Gaussians, 544,743 depth samples, 2,327 inferred voxels, and 241,564 unknown voxels. I orbited to a new viewpoint and toggled the `Observed + inferred`, `Inferred`, and `Unknown` modes. The page reported the room job as selected, the matching buttons became active, and the browser console had no captured errors. Screenshots are in `artifacts/verification/final-extraction/browser/` (`room-default.png`, `room-new-view.png`, `room-observed-inferred.png`, `room-inferred-only.png`, and `room-unknown.png`).

The new viewpoint remains visibly blurry, especially on the laptop and small surface details. This browser check covered the current production scene only. The rejected per-target detail-point PLY was not loaded into the viewer because the UI has no separate inferred appearance-detail layer; presenting it through the observed layer would misstate its provenance. No product or viewer code changed.

### Depth-anchored Gaussian splitting prototype, 2026-11-30

This throwaway final-stage prototype tested whether splitting coarse Gaussians could recover detail in the private room. It reused the fixed scene and train/holdout split from the final-detail experiment above. Training used views `[1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19]`; held-out RGB views `[0,5,10,15]` were only scored. The saved DA3 depths, confidences, and cameras define the fixed geometry for all 20 views, so this is an appearance test, not independent geometry accuracy.

The script measured absolute projected-center gradients on all 16 training views and selected 2,048 parent splats visible in at least two views. With seed `20261130`, it generated two children per parent inside a half-scale 3D box around each parent. It compared two ways to use them: a separate 4,096-splat overlay that keeps the coarse parents, and a 71,046-splat candidate that replaces each selected parent with two children, then fits appearance parameters for 160 training-only steps. Source depth, poses, point support, occupancy, observed points, and inferred geometry stayed fixed. This is a small controlled prototype, not a complete implementation of gsplat's `DefaultStrategy`.

| Held-out mean across four views | Base | Overlay, 4,096 children | Replacement, seed 20261130 | Replacement rerun, seed 20261201 |
| --- | ---: | ---: | ---: | ---: |
| PSNR, dB | 16.8089 | 16.8112 | 17.2751 | 17.2616 |
| SSIM | 0.71036 | 0.71067 | 0.73675 | 0.73615 |
| Coverage | 90.896% | 90.907% | 94.181% | 94.163% |
| Paired common-support PSNR, dB | 18.7008 | 18.7019 | 18.6915 | 18.6745 |
| Paired common-support SSIM | 0.77206 | 0.77231 | 0.77616 | 0.77534 |

The overlay barely changed the render and did not sharpen it. Both parent-replacement runs filled about 3.3 percentage points more of the held-out images and raised full-image PSNR by about 0.45–0.47 dB. That gain comes from coverage. On pixels both renders covered, PSNR fell by 0.009 dB in the first run and 0.026 dB in the rerun; SSIM rose by 0.0041 and 0.0033. The visual contact sheets and both browser orbits still show blur and stretched surfaces. This is repeatable evidence for a coverage gain, not recovered detail; the candidate is not suitable to promote. The rerun used a new random seed but the same four held-out views. Two runs on one clip are not enough to establish general performance, and there is no independent room scan. The evidence points to camera/depth/fusion alignment as the next bottleneck before densification, not a stronger appearance pass.

The prototype reused cached inference outputs and did not run DA3. For the first replacement run, gradient selection took 0.759 s and peaked at 144,652,288 allocated / 188,743,680 reserved CUDA bytes; fitting took 3.388 s and peaked at 257,293,312 / 306,184,192 bytes. In the rerun, selection took 0.951 s and fitting took 3.393 s; fitting peaked at 256,937,984 / 306,184,192 bytes. The overlay fit took 2.104 s and peaked at 232,257,536 / 266,338,304 bytes. These ran on the RTX 5060 Laptop GPU, with selection and fitting peaks reported separately. Held-out render/scoring time is excluded. The initial replacement run stopped before scoring with an opacity-array shape assertion; the prototype was corrected and rerun. All 33 Python tests passed.

The Paradev browser previews used local jobs `23f080bf004044c4a04e927f3bbd400a` and `fdb996e0e6234e95ac55f8edd1898b00`. Both showed the candidate Gaussian render; the first also opened the `Observed + inferred`, `Inferred`, and `Unknown` modes. Each was orbited to another viewpoint and showed warped surfaces. The browser console had no captured errors. Screenshots are in ignored `artifacts/verification/detail-split-prototype/browser/`. The candidates remain local test scenes, not product updates.

Reproduce from the repository root using the existing local room assets:

```sh
source artifacts/verification/cuda-env.sh
PYTHONPATH=src .venv/bin/python artifacts/verification/detail-split-prototype/run.py \
  --parents 2048 --steps 160 --initial-opacity-logit -2.5 --max-opacity-logit -0.7 \
  --output artifacts/verification/detail-split-prototype/run-02
.venv/bin/python artifacts/verification/detail-split-prototype/run.py \
  --parents 2048 --steps 160 --replace-parents \
  --output artifacts/verification/detail-split-prototype/run-03-replace
.venv/bin/python artifacts/verification/detail-split-prototype/run.py \
  --parents 2048 --steps 160 --replace-parents --seed 20261201 \
  --output artifacts/verification/detail-split-prototype/run-04-repeat
.venv/bin/pytest -q
```

Metrics and four reference/base/candidate panels are in ignored `artifacts/verification/detail-split-prototype/run-02/`, `run-03-replace/`, and `run-04-repeat/`. The browser jobs and screenshots also remain under ignored `artifacts/`.

### Lens calibration and pose refinement

The ICL-NUIM kt0 replay used the existing eight input IDs (431, 461, 491, 521, 551, 581, 611, 641) and four held-out IDs (476, 536, 596, 671). Input RGB, DA3 optical depth and confidence, fusion settings, and the Gaussian budget matched. The reference pose and intrinsics controls each substituted one camera component and used the same frozen input-depth alignment and held-out reference cameras as the baseline. The video-only candidates used input feature matches and DA3 depth. Each scored scene was aligned to reference using input cameras and depths before reading the holdout. The results are from one synthetic room and one fixed split.

| Initialized variant | Full PSNR (dB) | SSIM | Coverage | Common-pixel PSNR, baseline / candidate (dB) | Common-pixel depth RMSE, baseline / candidate (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DA3 baseline | 10.44 | 0.395 | 62.8% | | |
| Video-only pose refinement | 10.45 | 0.396 | 62.6% | 14.73 / 14.69 | 0.433 / 0.435 |
| Video-only pose refinement with depth agreement | 10.49 | 0.402 | 62.8% | 14.72 / 14.73 | 0.432 / 0.421 |
| Video-only pose and shared focal length | 12.56 | 0.527 | 76.5% | 14.59 / 17.19 | 0.448 / 0.284 |
| Reference input poses, DA3 lens | 9.37 | 0.293 | 50.0% | 15.66 / 15.48 | 0.413 / 0.300 |
| DA3 poses, reference input lens | 13.82 | 0.566 | 82.5% | 14.60 / 17.49 | 0.444 / 0.208 |

Common pixels meet alpha ≥ 0.25 in both renders and have valid reference depth. The pair uses the same pixels within a row. The mask can differ across rows. The shared focal fit moved the pooled focal estimate from 291.8 to 239.4 px on the processed grid. Reference focal lengths on that grid are 189.5 and 196.0 px. The fit uses mutual SIFT matches, a robust epipolar filter, and a joint least squares objective for reprojection and cross-view depth. It anchors one pose per connected group. Pose refinement alone reduced withheld-match median reprojection error from 3.79 to 0.84 px while input center RMSE improved from 0.242 to 0.107 m and mean orientation error rose from 2.14° to 5.04°. The independent held-out scores explain why feature error alone is insufficient.

With 40 Gaussian fitting steps in both scenes, the calibrated lens raised full-image PSNR from 10.78 to 15.02 dB, SSIM from 0.420 to 0.629, and coverage from 65.4% to 86.2%. On shared pixels, PSNR rose from 14.66 to 18.53 dB and depth RMSE fell from 0.462 to 0.218 m. The inferred occupancy had zero intersections with its own observed surface and free-space masks. Independent reference free-space conflicts fell from 657 of 1,270 inferred cells to 483 of 1,221 with the calibrated lens. Observed surface conflicts fell from 1,906 of 3,011 to 1,455 of 3,215. The independently scored grids have different cell sizes, so these counts describe each export and do not compare the same set of voxels.

The normal CLI now accepts a measured lens matrix. The fresh ICL run reproduced the cached lens control byte for byte in the Gaussian PLY. Depth, confidence, RGB, and DA3 poses also matched the existing input cache exactly. On the RTX 5060 Laptop GPU, fresh DA3 inference and cache serialization took 2.489 s, with 433,940,992 allocated and 616,562,688 reserved CUDA bytes. The separate 40-step calibrated fit took 0.078 s and peaked at 14,369,280 allocated and 20,971,520 reserved bytes. The baseline fit ran first and included first-use overhead. These single runs do not support a speed comparison. The video-only experiments reused DA3 observations. The room pose and focal fit took 13.63 s on CPU, and its 120-step Gaussian stage took 1.487 s and peaked at 49,340,928 allocated and 77,594,624 reserved CUDA bytes.

The private room clip had match groups of 10, 6, 1, and 3 cameras. Joint refinement reduced median reprojection error on withheld feature matches from 6.27 px with the original cameras to 1.38 px with the refined cameras on the same observations. The lens estimate moved from about 280 to 236 px on the saved depth grid. Fitting used all 20 selected views, so the input-frame comparison is visual diagnosis. The laptop outline and some edges look clearer in the comparison for input index 4, and the keyboard and table texture remain soft. A browser orbit still showed gaps and stretched surfaces. Paradev opened local job `5db15af830ff47ee82842e07e5d03af1`, switched among the evidence layers, and captured the orbit. The browser console had no captured errors. Both room previews are experimental. The room clip lacks measured camera calibration and independent geometry.

From the repository root, use fresh output paths:

```sh
source artifacts/verification/cuda-env.sh
printf '%s\n' '{"image_size":[640,480],"fx":481.2,"fy":480.0,"cx":319.5,"cy":239.5}' > artifacts/icl-nuim/intrinsics.json
.venv/bin/outframe reconstruct artifacts/icl-nuim/inputs.mp4 --profile low-vram --device cuda \
  --intrinsics artifacts/icl-nuim/intrinsics.json --out artifacts/icl-nuim/calibrated
.venv/bin/python scripts/verify-scene.py artifacts/icl-nuim/calibrated
```

Copying the calibrated run's observation cache to a fresh output directory and rerunning the same CLI command reproduced the Gaussian PLY byte for byte. The geometry cache read took 0.0344 s with zero CUDA allocations.

The local replay script, frozen alignments, per-view scores, stage logs, reference panels, and browser screenshots are under `artifacts/verification/camera-refinement/`. Run `experiment.py --help` in that directory for the cached controls and video-only prototype. The 33 Python tests passed. The next check is a measured calibration from the phone at its actual video crop, or a second independent sequence to test the automatic focal fit before adding it as a production option.

### Camera and depth controls on ICL-NUIM and TUM (2026-11-30)

This follow-up isolates camera and depth errors on two independent indoor RGB-D datasets. It reuses the fixed ICL living-room inputs and adds the official TUM RGB-D Freiburg 1 desk sequence, whose dataset page documents CC BY 4.0. [TUM dataset and license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

The three matched variants are (1) DA3 estimated cameras with DA3 depth, (2) reference input cameras with the exact same DA3 depth predictions, and (3) reference input cameras with registered sensor depth on input views. All variants use the same RGB, fusion, Gaussian budget, and 0/40 fitting-step setting. Held-out RGB/depth/cameras were not used for reconstruction, fitting, or alignment. Alignment and DA3 depth scale were frozen from input-view references before holdout scoring. ICL input IDs are `431,461,491,521,551,581,611,641`; held-out IDs are `476,536,596,671`. TUM uses eight adjacent starting views and held-out positions `8,16,24,32`; the earlier TUM split had no overlap and was rejected before scoring. These controls use independent camera poses and depth; they do not use DA3 estimates as ground truth.

Mean held-out metrics on the intersection of valid reference depth and alpha ≥ 0.25 in all three variants:

| Dataset / fit | Cameras + depth | Common PSNR (dB) | Common SSIM | Common depth RMSE (m) | Mean common pixels |
| --- | --- | ---: | ---: | ---: | ---: |
| ICL initialized | estimated + DA3 | 14.521 | 0.6122 | 0.44584 | 186,390 |
| ICL initialized | reference + DA3 | 20.450 | 0.7322 | 0.17051 | 186,390 |
| ICL initialized | reference + sensor | 21.129 | 0.7514 | 0.13960 | 186,390 |
| ICL 40 steps | estimated + DA3 | 14.622 | 0.6250 | 0.46354 | 195,809 |
| ICL 40 steps | reference + DA3 | 24.663 | 0.8101 | 0.17489 | 195,809 |
| ICL 40 steps | reference + sensor | 26.329 | 0.8377 | 0.13877 | 195,809 |
| TUM initialized | estimated + DA3 | 12.001 | 0.4869 | 0.1099 | 146,244 |
| TUM initialized | reference + DA3 | 12.918 | 0.5140 | 0.1091 | 146,244 |
| TUM initialized | reference + sensor | 14.293 | 0.5307 | 0.0808 | 146,244 |
| TUM 40 steps | estimated + DA3 | 12.068 | 0.4966 | 0.1149 | 149,400 |
| TUM 40 steps | reference + DA3 | 12.939 | 0.5317 | 0.1150 | 149,400 |
| TUM 40 steps | reference + sensor | 13.988 | 0.5381 | 0.0822 | 149,400 |

The support size is reported per fit because splat fitting changes alpha coverage. These are common-support metrics; the existing evaluator's all-valid-reference metrics and coverage are also retained in each `scoring/metrics.json`. The frozen ICL alignment uses 0.3067567 scene units/m; the TUM alignment uses 0.793403 scene units/m and has 0.041861 m input-camera center RMSE. Fitting is not a consistent geometric improvement: ICL reference-camera DA3 depth RMSE worsened from 0.17051 to 0.17489 m, while TUM reference-camera DA3 RMSE worsened from 0.1091 to 0.1150 m. Sensor-depth fitting also slightly worsened TUM RMSE (0.0808 to 0.0822 m). RGB fitting helped some ICL scores but did not reliably help TUM.

The independent ICL architecture comparison is separate from image quality. For the reference-camera/sensor-depth candidate, the 0.11765 m grid had 900 occupied valid hidden cells: 70 true positives, 9 false positives, 829 false negatives (IoU 0.0771). It left 5,285 valid hidden cells unknown. Of 993 inferred cells, 40 fell in independent reference free space; 12 observed surface cells also fell there. No inferred cell overlapped the model's own observed surface or free-space evidence. The camera/depth variants use different grid cell sizes, so their voxel counts and IoUs are not directly comparable.

The scene renders are still visibly soft even with reference cameras and sensor depth; corrected geometry does not restore fine table/laptop texture. The private room browser recheck likewise still shows wall tears and severe orbit warping, with observed/inferred/unknown views available. The Playwright browser workflow passed scene load, new orbit, provenance mode switches, PLY download, and zero page/console errors. Paradev's screenshot command timed out in this session; do not count that as a successful Paradev browser run. Browser screenshots and the room capture are under `artifacts/verification/quality-investigation/browser-room-main/`.

Timing and memory are local single-run observations, not speed claims. Fresh TUM DA3 geometry inference took 1.4814 s, peaking at 433,940,992 allocated / 616,562,688 reserved CUDA bytes. Forty-step fitting took 1.184 s for estimated-camera DA3, 0.1713 s for reference-camera DA3, and 0.1281 s for reference-camera sensor depth; peak allocations were 11.84, 12.05, and 11.87 MB respectively, with 16 MB reserved. Cached geometry controls took about 0.05–0.11 s and performed no inference. Keep those cached timings distinct from fresh model inference.

Replay commands (fresh output directories required):

```sh
source artifacts/verification/cuda-env.sh
.venv/bin/python scripts/benchmark-icl-depth-control.py --help
.venv/bin/python scripts/benchmark-icl-depth-control.py --output artifacts/verification/quality-investigation/icl-replay
.venv/bin/python scripts/benchmark-tum-quality.py --help
.venv/bin/python scripts/benchmark-tum-quality.py --output artifacts/verification/quality-investigation/tum-replay
.venv/bin/pytest -q
```

Inputs, archive digests, setup JSON, per-view and aggregate metrics, stage reports, architecture check, and side-by-side renders are retained under `artifacts/verification/quality-investigation/icl-controls-rerun/` and `tum-controls-rerun2/`. ICL source archive SHA-256 is `4eca8c2e9f77c1bd7436c746d22ea6144b8c01fe9bc29a84e734186823f1f1ad`; TUM Freiburg1 desk archive SHA-256 is `e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c`. The TUM split first failed its overlap gate and the first scoring attempt used an incorrect reference path; both were corrected and the accepted run completed. The practical next experiment is multi-view, depth-consistent high-resolution color projection over frozen geometry, scored on the same held-out views. Do not integrate it unless both appearance and geometry gates pass; keep inferred detail separate from observations.

### Fresh rerun of the private room clip (2026-11-30)

Re-uploaded the original private phone video through the running local app as job `5bfb3f38f8a6427da05b3bfb5f4e692f`, using the original job's settings: 20 keyframes, 504 px geometry, 90,000 Gaussian budget, 72 voxel resolution, architectural completion, and 120 fitting steps. Source SHA-256 remains `ad33bc1efab7baac82dafccf4ecae6baa4fbfb543dcd6c3dc6c38ba285e74202`. The fresh run completed in 11.13 s: geometry inference 1.817 s (1,667,690,496 allocated / 2,527,068,160 reserved CUDA bytes), fitting 0.412 s (53,668,864 allocated; same 2,527,068,160 reservation). Do not compare these single timing results to earlier runs as a speedup claim.

The rerun exported 20 cameras, 68,998 Gaussians, and 2,327 inferred voxels. It exactly reproduced the previous cameras, grid, observations, occupancy/evidence arrays, observed point mesh, point support, inferred mesh, Gaussian centers and rotations. Optimized Gaussian appearance parameters differed. Observed surface/free-space conflicts remained zero. The browser check passed scene load, a changed orbit view, layer switches, and PLY download without console or page errors. The captured default and orbit views still show severe blur and warped/disconnected surfaces; this rerun does not pass the visual quality gate. Screenshots are in `artifacts/verification/quality-investigation/browser-room-rerun/`; API job status/settings and scene manifest are available from the local job store under `artifacts/server/jobs/5bfb3f38f8a6427da05b3bfb5f4e692f/`.

### Longer-video support and visible video preflight

The supported input bound is now 10 minutes and 1 GiB. The web form reads browser media metadata before upload and shows duration, display dimensions, and size. After upload, FFprobe validates the file and FFmpeg prepares display-oriented, scaled candidate frames, then sharpness/overlap selection chooses the views passed to DA3. The source file is retained unchanged; this preparation does not apply AI denoising, sharpening, or synthetic detail. Candidate analysis uses 72 frames through two minutes, grows at roughly one candidate per 3.75 seconds, and caps at 160. Frame dimensions used for candidate selection are capped at 640 px. High detail is a separate CUDA profile using 20 keyframes, 560-pixel DA3 processing, 120,000 Gaussian budget, and 120 fitting steps.

The added long-video integration check decoded a generated 600-second clip and confirmed the frame scan returned more than the former 72-frame cap without exceeding the 160-frame ceiling. FFmpeg time-based selection returns fewer than its nominal budget when source timestamps are coarse, so the test checks bounded behavior rather than requiring an exact count.

The saved room capture was submitted through the web UI at high-detail settings to an isolated local server. Chromium showed preflight metadata `25s · 1080 × 1440 · 60.1 MiB`, accepted the high-detail profile, and passed reconstruction, orbit, layer, download, and browser-error checks. The run completed in 17.59 s, with 20 cameras, 99,755 Gaussians, 677,112 supported samples, and 2,317 inferred voxels. Geometry inference took 4.63 s and peaked at 2,003,465,216 allocated / 2,994,733,056 reserved CUDA bytes. Fitting took 2.09 s and peaked at 66,041,856 allocated bytes; its reservation includes cached geometry blocks. This is one warm local run, not a speed comparison. Own observed surface/free-space conflicts were zero. The initial browser attempt timed out because its test still expected the old submit-button text; after updating the test to the new label, the rerun passed.

The high-detail starting view has somewhat clearer cabinet edges, but fine objects remain smeared and the new orbit remains severely warped/blurred. There is no independent scan for this room, so no accuracy improvement is established. Screenshots and the isolated job remain under `artifacts/verification/long-video/browser-high-detail-rerun/` and `artifacts/verification/long-video/server/`. A bounded preflight improves transparency and long-clip coverage, but does not make ten minutes of arbitrary footage geometrically well-conditioned. Use clips with visible camera translation and overlapping sharp views.

The existing port-8000 app was restarted against the same `artifacts/server` store, retaining its 18 prior jobs. The room was then run again there as job `e7342802ac4f460994a12ecb85167b31` so the result is available in the normal job list. It completed in 19.88 s on that run; geometry inference took 3.43 s, allocated 2,003,465,216 CUDA bytes / reserved 2,994,733,056, and fitting took 3.35 s with 66,041,856 allocated bytes. These timings differ from the isolated run and are single observations. The uploaded source SHA-256 exactly matches the original. Chromium reopened the live job, orbited, switched layers, and downloaded the Gaussian PLY without browser errors. The orbit remains blurry and warped. Screenshots are under `artifacts/verification/long-video/browser-high-detail-live/`.

### Photo-set input (2026-11-30)

The web app now accepts 2–40 JPG, PNG, or WebP photos as one capture. It checks the image metadata before upload, preserves the originals under the job directory, records the input filenames and display sizes in `scene.json`, then applies the same sharpness/overlap/parallax selector and DA3 geometry pipeline used for video. A single photo is rejected because this pipeline needs camera motion for a 3D scene. Mixed photo/video uploads, unsupported image formats, corrupt photos, and photo sets outside the count/size limits are rejected at the API boundary.

For a real integration check, eight sharp 1080×1440 stills were extracted from one overlapping camera path in the saved Nothing Phone room clip. They yielded 18 overlapping and 13 parallax pairs. Job `efe596d8780f4a3db1c42f49f9c6667f` completed through the main app using the high-detail CUDA profile. It produced eight cameras, 114,672 Gaussians, 350,223 supported samples, 2,909 inferred voxels, and zero conflicts with the model's own observed surface/free-space evidence. Total measured time was 7.49 s; DA3 geometry took 2.01 s and peaked at 1,584,802,816 allocated / 2,575,302,656 reserved CUDA bytes. The fit took 1.20 s and allocated 70,956,032 bytes; reserved memory includes cached blocks. These are single-run timings, not a comparison. `scripts/verify-scene.py` passed and Chromium verified photo preflight, scene load, orbit, provenance layers and Gaussian download.

The continuous photo path produced a recognizable room view, though blur, holes and orbit warping remain. A second set sampled from widely separated parts of the same clip produced disconnected fragments. This confirms that photo ordering and view overlap matter; it does not establish independent room accuracy. Images and screenshots remain under ignored `artifacts/verification/photo-support/`.
