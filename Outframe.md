---
name: Outframe
aliases:
  - Project Outframe
  - Predictive 3D Scene Reconstruction
  - Sparse Monocular World Modeling
type: research-project
organization: Datum Collective
status: exploration
created: 2026-11-29
tags:
  - research
  - computer-vision
  - gaussian-splatting
  - world-models
  - spatial-ai
  - robotics
---

# Outframe

> **Reconstruct what is visible. Infer what lies beyond.**

**Research title:** Uncertainty-Aware Predictive 3D Scene Reconstruction from Sparse Monocular Video

**Organization:** Datum Collective\
**Status:** Research and feasibility assessment; not yet experimentally validated.

## 01 · Abstract

Outframe is a proposed spatial reconstruction system that turns a short, ordinary smartphone video into an explorable three-dimensional indoor environment. Unlike conventional 3D scanners, it does not require a complete 360° scan, LiDAR, multiple synchronized cameras or a prescribed capture trajectory.

The system combines pretrained visual geometry models, 3D Gaussian splatting, architectural priors and learned scene completion. It reconstructs visible surfaces from camera evidence and predicts plausible geometry in partially observed or entirely unobserved regions. Each region retains its provenance and uncertainty so inferred geometry is never silently presented as measured reality.

The long-term goal is an updateable spatial world model that can generate digital twins and approximate simulation environments from casual video.

> [!important] Core limitation
> No model can uniquely recover the actual contents of a region that was never observed. Outframe should make calibrated predictions, support multiple plausible completions where appropriate, and preserve unknown regions rather than fabricate certainty.

## 02 · Problem statement

Traditional photogrammetry, NeRF and Gaussian splatting typically rely on sufficient overlapping observations and camera baselines. Sparse, poorly positioned or incomplete captures produce missing surfaces, floating artifacts and inaccurate geometry in novel views.

**Research question:** Can a hybrid reconstruction and scene-completion system generate a geometrically consistent indoor world from a single limited-angle monocular video, while explicitly distinguishing observed structure from inferred structure?

### Input and output contract

| Input | Output |
| --- | --- |
| One short RGB smartphone video or 2–40 ordered room photos | Navigable Gaussian scene |
| Casual handheld movement | Approximate room layout |
| Limited viewing angles | Completed or explicitly unknown geometry |
| Optional camera intrinsics or IMU data | Surface provenance and confidence |
| Optional scale reference | Metric-scale estimate where supported |

**MVP scope:** static indoor rooms, offline processing, 5–15 second videos, a modest amount of camera translation where possible. A stationary video or pure rotation is accepted as a harder, less constrained case rather than a guarantee of accurate whole-room recovery.

### Inspiration

- Tesla's reported Reality View concept: rendering a surrounding environment from camera observations at novel viewpoints.
- [DashSplat](https://github.com/R44VC0RP/dashsplat): an independent multi-camera reconstruction experiment.
- [World Labs Marble](https://worldlabs.ai/): a commercial example of generative, explorable 3D worlds.

Tesla's internal architecture is not established by these references. Outframe does not depend on it using Gaussian splatting.

## 03 · Research hypotheses

- Geometry-conditioned completion can reduce sparse-view reconstruction errors relative to an observed-only baseline.
- Indoor architectural priors can improve inferred wall, floor and ceiling continuity without changing verified geometry.
- Explicit visibility masks and provenance can reduce contradictions between captured observations and generated surfaces.
- Calibrated uncertainty can identify unreliable predictions in hidden regions better than raw model confidence alone.
- Additional observations can correct previous predictions without rebuilding the entire world from scratch (future extension).

These are hypotheses, not established results. The overall idea of generative 3D world reconstruction is already well represented in the literature; the potential contribution is evidence-preserving, uncertainty-aware completion under restricted monocular capture.

## 04 · Literature review

> [!note] Reading status
> This bibliography is carried forward from the initial research discussion. Links and publication metadata have not been independently rechecked for this note. Verify paper versions, code availability, model licenses and reported results before formal citation or implementation. No repository has yet been reproduced by Outframe.

### Priority papers

| Priority | Paper | Relevance | Links |
| --- | --- | --- | --- |
| 1 | G4Splat: Geometry-Guided Gaussian Splatting with Generative Prior (2025/2026) | Planar geometry, sparse capture, geometry-guided generative completion | [Paper](https://arxiv.org/abs/2510.12099) · [Code](https://github.com/DaLi-Jack/G4Splat) · [Demo](https://dali-jack.github.io/g4splat-web/) |
| 2 | VidSplat: Gaussian Splatting Reconstruction with Geometry-Guided Video Diffusion Priors (2026) | Novel-view generation and integration of missing regions | [Paper](https://arxiv.org/abs/2605.11424) · [Code](https://github.com/tangjm24/VidSplat) · [Demo](https://tangjm24.github.io/VidSplat/) |
| 3 | Complete Gaussian Splats from a Single Image with Denoising Diffusion Models (2025) | Probabilistic generation directly in a Gaussian representation | [Paper](https://arxiv.org/abs/2508.21542) · [Project](https://nianticspatial.github.io/completesplat/) |
| 4 | Depth Anything 3: Recovering the Visual Space from Any Views (2025) | Pretrained depth, pose and supported Gaussian prediction models | [Paper](https://arxiv.org/abs/2511.10647) · [Code](https://github.com/ByteDance-Seed/Depth-Anything-3) |
| 5 | VGGT-Ω: Visual Geometry Grounded Transformer (2026) | Feed-forward multi-view geometry and camera estimation | [Paper](https://arxiv.org/abs/2605.15195) · [Code](https://github.com/facebookresearch/vggt-omega) |
| 6 | SHARP: Monocular View Synthesis in Less Than a Second (2025) | Fast single-image Gaussian prediction and novel-view baseline | [Paper](https://arxiv.org/abs/2512.10685) · [Code](https://github.com/apple/ml-sharp) |
| 7 | Gen3R: 3D Scene Generation Meets Feed-Forward Reconstruction (2026) | Joint generative and geometric representations | [Paper](https://arxiv.org/abs/2601.04090) · [Project](https://xdimlab.github.io/Gen3R/) |
| 8 | Diorama: Unleashing Zero-shot Single-view 3D Indoor Scene Modeling (2025) | Structured indoor layout and object relationships | [Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Wu_Diorama_Unleashing_Zero-shot_Single-view_3D_Indoor_Scene_Modeling_ICCV_2025_paper.pdf) |

### Additional foundations

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://github.com/graphdeco-inria/gaussian-splatting) — representation, rasterization and optimization.
- [Unposed Sparse Views Room Layout Reconstruction](https://arxiv.org/abs/2502.16779) — architectural constraints under limited observations.
- [VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM) — sequential geometry and global consistency.
- [OVGGT](https://github.com/VAISR/OVGGT) — online reconstruction and memory constraints.
- [VG3R](https://arxiv.org/abs/2611.28520) — candidate recent work on video generation priors for reconstruction; verify metadata.

### Reading checklist

- [ ] Read G4Splat and document its actual conditioning signals and failure modes.
- [ ] Read VidSplat and identify novel-view selection and fusion strategy.
- [ ] Read CompleteSplat and study how it represents uncertainty and samples hypotheses.
- [ ] Compare DA3, VGGT and SHARP inference requirements and coordinate conventions.
- [ ] Review semantic scene completion literature, probabilistic occupancy mapping, uncertainty calibration and active view planning.
- [ ] Run a novelty search specifically for uncertainty-aware sparse-view Gaussian completion before claiming a research contribution.

## 05 · Proposed architecture

```mermaid
flowchart TD
    A[Phone RGB video] --> B[Keyframes and image preprocessing]
    B --> C[Geometry foundation model]
    C --> D[Depth and camera poses]
    D --> E[Observed geometry and visibility]
    E --> F[Observed Gaussian reconstruction]
    E --> G[Room layout and semantic priors]
    G --> H[Learned scene completion]
    E --> H
    H --> I[Optional geometry-guided appearance generation]
    F --> J[Evidence-preserving fusion]
    I --> J
    E --> J
    J --> K[Persistent spatial representation]
    K --> L[Gaussian viewer]
    K --> M[Confidence and provenance map]
    K --> N[Mesh and semantic export]
```

### 5.1 Video ingestion

- Decode video with FFmpeg; normalize image orientation and account for camera intrinsics, distortion and rolling shutter where practical.
- Select diverse, sharp keyframes with sufficient overlap and translation. Start with 8–16 frames as an unbenchmarked engineering default.
- Flag blur, low parallax, moving objects, reflections and exposure changes.

### 5.2 Geometry backbone

Use Depth Anything 3 as the initial pretrained candidate. Test VGGT-family models as an alternative and PyCOLMAP as a classical reference or pose-refinement option. Recover depth, intrinsics/extrinsics and point maps in a shared frame. Check depth/pose conventions, align scale, and reject inconsistent measurements.

Estimate metric scale only when supported by a metric model, known object size, camera metadata or another physical reference. Report the scale assumption.

### 5.3 Observed Gaussian representation

Initialize Gaussians from reliable fused points or use a supported pretrained Gaussian output. Optimize on observed camera views using gsplat. Each Gaussian has a center, covariance (or scale and rotation), opacity and color/appearance parameters. Store provenance and visibility support separately from rendering parameters.

For a Gaussian centered at $\mu_i$:

$$
G_i(x)=\exp\left(-\frac{1}{2}(x-\mu_i)^T\Sigma_i^{-1}(x-\mu_i)\right)
$$

Gaussian splats primarily provide a renderable representation, not a guaranteed watertight or physically correct surface. Maintain a separate geometry/occupancy representation for completion and collision export.

### 5.4 Layout and semantic understanding

- Extract dominant planes using Open3D/RANSAC and estimate floor, ceiling and wall boundaries.
- Use a Manhattan-world prior when supported by evidence; do not force irregular rooms to be rectangular.
- Use SAM 2 for temporally consistent masks where useful. Semantic class labels require a separate classifier or semantic model.
- Produce an occupancy or TSDF representation with observed surfaces, observed free space and unknown space using depth-ray integration.

### 5.5 Predictive completion

Start with a deterministic, lightweight 3D occupancy network conditioned on partial geometry, visibility, layout and optionally RGB features. Predict occupancy only where evidence is missing or weak. Later, investigate geometry-guided diffusion for plausible textures, additional views or multiple 3D hypotheses.

Never overwrite high-confidence observed surfaces or place inferred solids inside reliably observed free space. Treat synthetic views as model-generated supervision, not new camera measurements.

### 5.6 Persistent map and uncertainty

| State | Meaning |
| --- | --- |
| Observed surface | Supported by actual image/depth evidence; still subject to sensor/model errors |
| Observed free space | Space traversed by reliable depth rays |
| Inferred | Predicted by layout or learned priors |
| Unknown | Insufficient information or unreliable completion |

Track observation count, geometric residuals, depth confidence, prediction probabilities and source IDs. Do not interpret raw occupancy probability as calibrated correctness without testing. Keep observed and generated layers independently editable.

> [!tip] Future extension
> When a new capture arrives, align it to the existing scene and reconcile predictions with new observations. Use versioned maps and record corrections to inferred regions.

## 06 · Technology stack

| Layer | Initial choice | Alternative / later |
| --- | --- | --- |
| Core | Python, PyTorch, CUDA | — |
| Video | FFmpeg, OpenCV | PyAV |
| Depth / poses | Depth Anything 3 | VGGT, PyCOLMAP |
| Gaussian rendering | [gsplat](https://github.com/nerfstudio-project/gsplat) | Original 3DGS implementation |
| Geometry | Open3D, NumPy, trimesh | Sparse voxel libraries |
| Segmentation | SAM 2 | Dedicated semantic model |
| Completion | Small 3D U-Net | Sparse transformer, diffusion |
| Generative priors | Research implementations, optional | Custom conditional diffusion |
| API | FastAPI, background job worker | Local CLI first |
| UI | React, TypeScript | Minimal static viewer first |
| Viewer | [SuperSplat](https://github.com/playcanvas/supersplat-viewer) | PlayCanvas engine |
| Export | PLY, GLB, JSON | USD / simulator-specific assets |
| Experiments | Git, YAML configs, TensorBoard | W&B or MLflow |

### Hardware constraints

Development target: RTX 5070 laptop GPU (assumed 8 GB VRAM; verify using `nvidia-smi`).

- Locally feasible candidates: keyframe selection, smaller depth models, reduced-resolution reconstruction, modest Gaussian optimization and small completion networks.
- Reduce batch size, frame count, voxel resolution and Gaussian budget as necessary. Use mixed precision only when the selected model supports it reliably.
- Large video diffusion pipelines and foundation model training may require rented high-VRAM GPUs. Do not make them dependencies of the first milestone.
- Confirm CUDA/PyTorch/gsplat compatibility and record actual peak memory and latency before selecting a production model.

## 07 · Datasets

| Dataset | Use | Link |
| --- | --- | --- |
| ScanNet++ | Real indoor geometry, RGB frames and held-out reconstruction evaluation | [Website](https://scannetpp.mlsg.cit.tum.de/scannetpp/) |
| Hypersim | Synthetic indoor RGB, depth and labels | [Repository](https://github.com/apple/ml-hypersim) |
| HM3D | Indoor scanned environments and simulated camera trajectories | [Website](https://aihabitat.org/datasets/hm3d/) |
| Structured3D | Room layout and structural geometry supervision | [Website](https://structured3d-dataset.org/) |

Verify dataset access, redistribution and commercial-use licenses individually. Respect privacy when recording real rooms. Scanned geometry can itself be incomplete; use validity masks rather than treating unmeasured regions as ground-truth free space.

## 08 · Training strategy

### Phase A — no custom training

Establish a pretrained reconstruction baseline. First prove that an ordinary video can produce a coherent observed-only Gaussian scene and that camera poses, scale and renderer conventions are correct.

### Phase B — supervised geometric completion

Generate paired samples from indoor 3D environments. Simulate short camera trajectories, render depth and RGB, and integrate only surfaces actually visible to the sampled cameras. Produce complete target occupancy where ground truth is available.

```mermaid
flowchart LR
    A[Reference 3D environment] --> B[Sample limited camera trajectory]
    B --> C[Render partial RGB and depth]
    C --> D[Partial occupancy and visibility]
    A --> E[Valid target occupancy]
    D --> F[Completion network]
    F --> G[Predicted occupancy]
    E --> H[Masked supervised loss]
    G --> H
```

Vary field of view, sweep angle, translation, capture length, depth noise, lighting and occlusion. Include pure-rotation and near-stationary inputs as difficult test subsets. Split by physical scene before generating trajectories to prevent train/test leakage.

**Suggested first model:** compact 3D U-Net on a coarse occupancy grid with observed-occupied, observed-free, unknown and optional layout channels. A 64³ grid is a starting experiment, not a fixed resolution. Use sparse or multiscale representations for larger rooms if necessary.

### Phase C — learned appearance and uncertainty

Train or calibrate a confidence head on held-out validation scenes. Compare simple ensembles, occupancy entropy and empirical calibration. Once geometric completion is reliable, experiment with geometry-conditioned diffusion or generative Gaussian representations for appearance and alternative completions.

### Objective functions

For the initial occupancy model:

$$
\mathcal{L}_{\text{occ}} = \frac{\sum_{v\in U} m_v\,\operatorname{BCE}(p_v,y_v)}{\max(1,\sum_{v\in U}m_v)}
$$

$U$ is the set of unobserved voxels, $m_v$ is the ground-truth validity mask, $p_v$ is predicted occupancy and $y_v$ is target occupancy. Consider class balancing for sparse surfaces. Apply a free-space consistency penalty or a hard constraint to reliable observed free space.

For later joint geometry and appearance optimization, a candidate objective is:

$$
\mathcal L = \lambda_r\mathcal L_{\text{RGB}} + \lambda_d\mathcal L_{\text{depth}} + \lambda_o\mathcal L_{\text{occ}} + \lambda_f\mathcal L_{\text{free}} + \lambda_g\mathcal L_{\text{geometry}} + \lambda_c\mathcal L_{\text{consistency}}
$$

RGB and depth losses must be masked to valid observations or explicitly identified supervised training targets. Loss definitions, weights and calibration methods must be ablated rather than assumed correct. Add diffusion training only after establishing simpler baselines.

## 09 · Experimental design

Capture or simulate a restricted input video and a much more complete reference of the same environment. Keep reference geometry and held-out views inaccessible to the inference pipeline. Evaluate observed and unobserved regions separately, within an explicitly defined room volume and valid reference mask.

### Baselines

| ID | System |
| --- | --- |
| B0 | Pretrained geometry + observed-only Gaussian splats |
| B1 | B0 + simple plane/layout extrapolation |
| B2 | B1 + learned occupancy completion |
| B3 | B2 + geometry-conditioned appearance generation |
| B4 | B3 + uncertainty-aware selective fusion |

Include an existing sparse-view completion system as an external baseline if reproducible on compatible hardware. Compare at matched input coverage and comparable output resolution.

### Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Occupancy IoU / precision / recall | Completion accuracy in valid hidden regions |
| Chamfer distance / surface F-score | Geometric similarity to reference |
| Depth RMSE | Depth accuracy at valid reference pixels |
| PSNR / SSIM / LPIPS | Novel-view image fidelity |
| Free-space violation rate | Physical contradictions with observed rays |
| Brier score / ECE | Probability calibration on held-out voxels |
| Risk–coverage curve | Error when retaining only confident predictions |
| Inference time / peak VRAM | Practicality on target hardware |

Report per-scene results, aggregate results and failures. For unobserved content with multiple plausible answers, distinguish actual reference accuracy from visual plausibility. Do not rely exclusively on RGB similarity or cherry-picked demos.

### Research success criteria

- [ ] Observed-only reconstruction produces a navigable scene with consistent coordinates.
- [ ] Learned completion improves held-out-region geometry over simple layout extrapolation on unseen scenes.
- [ ] Completion does not materially degrade observed-view fidelity or increase free-space contradictions.
- [ ] Confidence meaningfully separates reliable from unreliable inferred geometry.
- [ ] At least one pipeline configuration runs within verified local VRAM limits.

Quantitative thresholds will be established after baseline measurements, not invented in advance of benchmarking.

## 10 · Implementation roadmap

### M0 — literature and environment

- [ ] Verify papers, licenses, dependencies and checkpoint downloads.
- [ ] Confirm GPU VRAM, driver and CUDA environment.
- [ ] Create reproducible Python environment and experiment configs.

### M1 — reconstruction baseline (first deliverable)

- [ ] Accept an MP4 from a phone.
- [ ] Extract and select keyframes.
- [ ] Run geometry backbone and export depth/poses/points.
- [ ] Initialize or predict Gaussians and render held-out views.
- [ ] Export PLY and open in a browser viewer.
- [ ] Profile runtime and peak VRAM.

### M2 — structured geometry

- [ ] Implement depth-ray visibility and occupancy fusion.
- [ ] Extract room planes and optional object masks.
- [ ] Implement deterministic wall/floor extrapolation baseline.
- [ ] Export evidence labels and visualize unknown regions.

### M3 — predictive model

- [ ] Build dataset generator with restricted camera trajectories.
- [ ] Train small 3D completion model.
- [ ] Add free-space consistency and calibrated uncertainty.
- [ ] Evaluate against observed-only and geometric baselines.

### M4 — photorealistic completion

- [ ] Test pretrained geometry-conditioned generative approach.
- [ ] Separate synthetic and measured supervision.
- [ ] Integrate consistent predicted appearance into inferred Gaussian layer.
- [ ] Test multiple plausible completion hypotheses.

### M5 — research release

- [ ] Run held-out experiments and ablations.
- [ ] Document known failure cases and hardware requirements.
- [ ] Publish reproducible code, benchmark configs and permitted sample scenes.
- [ ] Prepare a technical report and interactive demo.

## 11 · Proposed repository layout

```text
outframe/
├── configs/
├── outframe/
│   ├── ingest/
│   ├── geometry/
│   ├── splats/
│   ├── layout/
│   ├── visibility/
│   ├── completion/
│   ├── uncertainty/
│   └── export/
├── training/
├── datasets/
├── evaluation/
├── viewer/
├── tests/
├── scripts/
├── docs/
└── README.md
```

## 12 · Failure modes and open questions

| Risk | Mitigation / experiment |
| --- | --- |
| Insufficient parallax | Flag weak evidence, compare monocular priors and request optional additional motion |
| Scale ambiguity | Estimate scale with a metric model or physical reference; report uncertainty |
| Mirrors, glass, textureless walls | Detect unreliable regions and mask or use structural priors |
| Moving objects | Filter inconsistent observations; scope first version to static scenes |
| Hallucinated hidden furniture | Maintain separate generated layer and unknown state |
| Inconsistent generated views | Geometry conditioning, visibility checks and reprojection tests |
| Gaussian render looks good but geometry is wrong | Evaluate independent occupancy/mesh accuracy |
| GPU OOM | Reduce model/frame/grid size; profile before adopting cloud-dependent stages |
| Dataset domain shift | Evaluate real held-out phone captures and simulated noise |
| Research novelty | Review uncertainty-aware and probabilistic scene completion literature thoroughly |

Open research questions:

- What is the minimum useful camera translation and view coverage for stable geometry?
- Is a structural layout prior more effective than a generic occupancy network in sparse regimes?
- How should uncertainty propagate from depth and pose errors into scene completion?
- How can generated appearance be prevented from contaminating the evidence-backed map?
- Can the system reliably revise a world when a new capture contradicts an earlier prediction?

## 13 · Long-term applications

- **Robotics:** rapid creation of approximate digital twins and simulation environments for embodied AI, VLA testing and robot navigation.
- **Spatial computing:** room-scale visualization, virtual walkthroughs and AR.
- **Interior design:** plausible layout generation from incomplete captures.
- **Research:** probabilistic scene representations, active perception and spatial memory.

For robotics, visual splats alone are insufficient. Export separate collision geometry, semantic labels and appropriate physics properties. Inferred regions must not be treated as verified safe free space by a real robot.

## 14 · Decision log

| Decision | Rationale | Status |
| --- | --- | --- |
| Name: Outframe | The world beyond the captured frame | Working name; not trademark-cleared |
| Modular hybrid architecture | Easier to reproduce, profile and ablate than an end-to-end world model | Proposed |
| Static indoor rooms first | Constrains geometry and motion complexity | Proposed |
| DA3 as initial geometry candidate | Pretrained reconstruction avoids foundation-model training | Pending benchmark |
| Occupancy completion before diffusion | Cheaper and easier to evaluate geometrically | Proposed |
| Separate evidence and inference | Prevents generated surfaces from masquerading as measurements | Core design requirement |
| Local-first development | Matches available hardware and reduces experiment cost | Pending hardware verification |

## 15 · Next concrete action

> [!todo] Experiment 000 — One video, observed geometry only
> Record a short video of a room with modest sideways motion and overlapping views. Extract 8–16 keyframes, run a pretrained geometry model, reconstruct and export a Gaussian scene, and open it in a viewer. Record runtime, peak VRAM, pose failures and render artifacts. Do not attempt generative completion until this baseline works.

---

*Outframe is an exploratory research project. A plausible reconstruction is not necessarily an accurate reconstruction.*
