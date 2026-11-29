# Outframe architecture

The geometry adapter owns the model boundary. It returns processed RGB, optical-axis depth, intrinsics, world-to-camera matrices and model scores in one aligned batch. Keyframe selection and evidence checks use the original decoded candidates. The scene owns the relative world frame and the metric grid spacing in those relative units.

A frame maps world coordinates to right-handed OpenCV camera coordinates using `Xc = R Xw + t`. Image x grows right, image y grows down, and camera z grows forward. Camera centers use `-Rᵀt`. Raster coordinates refer to the processed model image.

The pipeline stages are decode, select, geometry, fusion, visibility, completion and export. The local worker owns one active reconstruction. SQLite records job lifecycle and the worker publishes a versioned manifest after its artifacts are complete.

Occupancy derives from surface and free-space observation counts. Completion receives the occupancy grid and can populate only unknown voxels. The observed PLY and its corresponding Gaussian PLY come from the fused point cloud. The inferred geometry has its own export.

## Scene format v1

| Asset | Format |
| --- | --- |
| `scene.json` | Version, source metadata, processed W×H, keyframe timestamps, K and W2C per camera, world bounds and up estimate, relative scale, settings, model revision, planes, grid metadata, per-stage timings and artifact names |
| `observations.npz` | Aligned RGB, camera-Z depth, uncalibrated model score, camera matrices, and a cache key derived from clip SHA-256, checkpoint, input resolution, frame times, and device |
| `observed.ply` | Binary little-endian PLY with XYZ float32 and RGB uint8 |
| `observed.gaussian.ply` | Binary little-endian 3DGS PLY with float32 centers and degree-zero spherical harmonics, log scales, logit opacity, and WXYZ quaternions |
| `occupancy.npz` | Origin, isotropic cell size, XYZ state array, separate observed ray counts, inferred mask, and point support aligned to the PLY order |
| `occupancy.bin` | Raw C-order `uint8` array in XYZ dimension order. Values 0, 1, 2, and 3 are unknown, observed free, observed surface, and inferred occupancy |
| `point-support.bin` | One byte per observed point, in point PLY order. Each value is the number of agreeing views including the source view |
| `inferred.glb` | Optional triangle mesh clipped to selected unknown voxels |

An underconstrained run publishes a manifest with its quality reason and no trusted scene. Incomplete runs may reuse successfully cached geometry when settings and input content match. The final scene manifest is published atomically.

Gaussian PLY stores captured appearance. The viewer uses green for observed evidence, amber for inference, and gray for unknown space in diagnostic modes. Scene units are relative, and the model score is uncalibrated. Plane labels come from geometry and a camera-derived up estimate.

## Evaluation references

Use `[[scenes]]` entries in `configs/evaluation.toml`. Optional `points_reference` is an aligned N×3 NumPy array. Optional `occupancy_reference` is an NPZ with boolean `occupied` and `valid` arrays, plus the same `origin` and `cell` as the reconstructed grid. Occupancy IoU reports visible and unknown regions separately.

Set `novel_views` to a list of independently calibrated reference NPZ files with `intrinsics`, `world_to_camera`, a held-out capture `timestamp`, and `rgb` uint8. Optional `valid` and camera-Z `depth` arrays select supported pixels. Provide references in the reconstructed scene frame and scale. The CPU compositor uses projected Gaussian covariance and front-to-back alpha to evaluate PSNR, SSIM, coverage, and depth RMSE. It evaluates the observed Gaussian layer.
