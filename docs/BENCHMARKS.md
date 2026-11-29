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

The evaluation CLI computes observed and unobserved occupancy IoU, point-cloud Chamfer distance, held-out RGB PSNR and SSIM, and depth RMSE when independent aligned data is supplied. The real phone test has no aligned reference, so those accuracy results are omitted. LPIPS and real-reference uncertainty calibration remain open. The host has no NVIDIA device, so CUDA, gsplat optimization, and RTX 5070 peak memory remain unverified.
