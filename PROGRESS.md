# Outframe progress

- Restored the research specification from the original checkout. The linked worktree started at an empty commit.
- Verified DA3 Small on Apple M2 CPU through the pinned internal network API. The upstream public API loaded conflicting OpenMP runtimes on macOS.
- Ran a real handheld phone clip through eight keyframes, learned depth and camera poses, multiview fusion, visibility, Gaussian initialization, and architectural completion.
- Verified that both observed exports and observed evidence counts match between observed-only and architectural runs. The inferred mesh adds 1,267 unknown voxels and overlaps zero observed voxels.
- Mapped available data sources and recorded the output conventions, model and dependency pins, and reproducible commands. Measured results are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- Ran a reproducible 12-epoch synthetic 3D U-Net training experiment with train, validation and test scene splits. The held-out synthetic IoU was 0.6890. Production reconstruction uses architectural completion.
- Verified local SQLite jobs, validation, cancellation, and recovery after an interruption between manifest publication and the database status update.
- Verified the browser with a real RGB upload, PlayCanvas Gaussian rendering, an orbit to a new viewpoint, all layer switches, and a Gaussian PLY download.
- Verified the pinned installer on macOS and the production frontend build. The final local suite includes 27 Python tests and a Chromium end-to-end check.

## Remaining research

1. Measure target Linux CUDA and gsplat forward, backward, fitting, and peak memory on an RTX 5070 Laptop GPU.
2. Compare additional phone clips with independent depth, poses and hidden-space reference geometry. Validate coverage and plane labels under mirrors, dynamic scenes, and low texture.
3. Convert authorized dataset assets to the normalized training format. Validate learned completion on real held-out scenes before connecting it to reconstruction.
4. Evaluate geometry-guided generative appearance after the reference experiments.
