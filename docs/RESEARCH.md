# Outframe research decisions

## Depth and pose

DA3 Small is the first geometry backend. Its freely downloadable Apache-2.0 checkpoint estimates optical-axis depth, model confidence, pixel intrinsics, and world-to-camera pose from an unposed RGB batch. The pinned weight file is 137,248,940 bytes. The source revision is `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`, the weight revision is `e08cab65ca0ec38e7826075418411ab90cab4da3`, and the weight SHA-256 is `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`. The small checkpoint has no Gaussian head. Larger DA3 1.1 checkpoints add Gaussian prediction and use noncommercial weight terms. The nested model adds a metric-scale component. [DA3 source](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) · [Pinned weights](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3)

| Candidate | Output and comparison |
| --- | --- |
| DA3 Base | Joint relative depth and poses, with Apache-2.0 weights. The higher-cost model merits a paired comparison after a second real scene is available. [Model cards](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) |
| VGGT | Predicts cameras, point maps, depth and tracks. Public original weights have noncommercial terms. The gated commercial weights have separate terms. [VGGT source and updates](https://github.com/facebookresearch/vggt) |
| VGGT-Omega | Predicts depth and poses from unposed images. Its approval-gated weights use the FAIR Noncommercial Research License. Upstream reports 6.67 GB for ten 624×416 views on an A100. Target-laptop memory remains unmeasured. [Source and runtime](https://github.com/facebookresearch/vggt-omega#runtime-and-gpu-memory) · [License](https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE) |
| PyCOLMAP + Depth Anything V2 Small | CPU SfM supplies sparse bundle-adjusted camera poses and inliers. Per-image relative depth would require a robust inverse-depth alignment to each camera's sparse tracks. PyCOLMAP 4.0.3 imported on Apple arm64. Joint DA3 avoids the alignment step. [COLMAP](https://colmap.github.io/) · [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) |
| SHARP | Predicts Gaussians from a single image in camera coordinates. CPU and MPS support prediction, while the upstream renderer needs CUDA. The weight terms limit the model to noncommercial scientific research. [SHARP](https://github.com/apple/ml-sharp) · [Model terms](https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL) |
| ZipSplat | Predicts Gaussians and camera-to-world matrices directly from unposed images or video. Upstream documents a feed-forward CPU mode with bundle adjustment disabled. Its weights are CC BY-NC 4.0. [ZipSplat](https://github.com/cvg/ZipSplat) |

Independent candidates agreed on a joint depth-and-pose baseline subject to CPU execution, an independent image-motion gate, and an evidence layer outside the Gaussian scene. The selected adapter uses DA3 Small. The classical candidate contributed the fallback experiment and the fixed-center CUDA fitting policy. A model baseline cannot establish translation on its own, which is why the gate compares image homography and epipolar support before constructing the scene.

The public DA3 API imported export modules with a second OpenMP runtime on macOS. The adapter calls the pinned DA3 network and upstream input/output processors directly. It validates the state-dict match except for six known missing tensors in an unused auxiliary ray-pose head. The separate trained camera decoder supplies poses. Local input and output keep one pixel grid.

## Gaussian reconstruction and structure

Outframe initializes centers from fused points, covariances from the sampling size, opacity from a fixed logit, and degree-zero appearance from observed RGB. PlayCanvas can composite this representation in a browser. CUDA gsplat fitting can refine opacity, scale and color subject to a scale bound and fixed evidence centers. Test the optimizer on actual Blackwell hardware before depending on it. [Canonical 3DGS PLY format](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py) · [gsplat](https://github.com/nerfstudio-project/gsplat) · [PlayCanvas SuperSplat Viewer](https://github.com/playcanvas/supersplat-viewer)

Open3D supports RANSAC segmentation and offers arm64 wheels for Python 3.12. The baseline uses NumPy RANSAC and SciPy spatial searches to avoid one optional native package. Planes have local support and bounded extrapolation. Room labels depend on approximate up and camera height. [Open3D plane segmentation](https://www.open3d.org/docs/release/tutorial/geometry/pointcloud.html#plane-segmentation) · [Open3D wheels](https://pypi.org/project/open3d/0.19.0/)

| Completion method | Research status |
| --- | --- |
| G4Splat | Geometry-conditioned inpainting and Gaussian optimization from unposed video. The repository describes an efficient training path for 24 GB GPUs. Feasibility on 8 GB needs measurement. [Paper](https://arxiv.org/abs/2510.12099) · [Code](https://github.com/DaLi-Jack/G4Splat) |
| VidSplat | Uses geometry-guided video diffusion and fuses generated views into the Gaussian scene. The official repository lists code as forthcoming. [Paper](https://arxiv.org/abs/2605.11424) · [Code status](https://github.com/tangjm24/VidSplat) |
| CompleteSplat | Samples possible Gaussian scenes from a single image. It uses calibrated views for supervision and reports A100 training. A comparable public checkpoint was not identified. [Paper](https://arxiv.org/abs/2508.21542) · [Project](https://nianticspatial.github.io/completesplat/) |

Dataset access, alignment and supported normalized formats are documented in [training](TRAINING.md). Build independent real-scene benchmarks with valid reference masks before comparing hidden-region accuracy. [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2-7/) · [NVIDIA laptop specifications](https://www.nvidia.com/en-us/geforce/laptops/50-series/)
