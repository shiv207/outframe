# Outframe: a reproducible study of sparse-view indoor reconstruction

**Datum Collective** · Research and engineering report · 30 November 2026
**Status:** Not peer reviewed. Outframe is an experimental system, not a validated room scanner.

## Abstract

Outframe is a local pipeline that turns a handheld video or an ordered set of room photos into an interactive 3D Gaussian scene. It uses Depth Anything 3 (DA3) for depth and camera estimates, fuses multi-view observations, initializes Gaussian splats, and tracks observed surfaces, observed free space, inferred structure, and unknown space separately. We report controlled tests on ICL-NUIM and TUM RGB-D, occupancy-completion training, and browser reconstruction checks on a private phone capture. On one ICL-NUIM living-room split, 40 steps of Gaussian fitting raised mean held-out PSNR from 10.533 to 10.865 dB and SSIM from 0.3983 to 0.4219, while common-support depth RMSE changed from 0.4964 to 0.4975 m. In matched camera controls, reference poses improved held-out geometry scores, while fitting did not consistently lower depth error. Architectural completion matched only 3 of 958 hidden occupied voxels in the first ICL-NUIM completion test. A separate learned occupancy model raised unknown-voxel IoU from 0.3516 to 0.4314 on 576 held-out crops, relative to its parent checkpoint. This is not a video-reconstruction or image-detail score. The private room render remains blurry and warped, and has no independent scan for accuracy scoring. These results characterize a working prototype and its limits. They do not show that Outframe outperforms existing methods.

**Keywords:** monocular reconstruction, indoor scenes, Gaussian splatting, depth estimation, occupancy completion, provenance

## 1. Introduction

A monocular video records color and camera motion, but it does not directly reveal absolute scale or surfaces hidden from every frame. Sparse motion, blur, incorrect camera poses, and uncertain depth can produce holes and displaced surfaces in novel views. Gaussian splatting offers an efficient scene representation for rendering, but a visually plausible render does not by itself establish geometric accuracy [Kerbl et al., 2023]. Scene-completion methods can predict unobserved occupancy, but those predictions must remain distinct from measured evidence [Dai et al., 2018].

Outframe combines pretrained multi-view geometry with an evidence-aware voxel grid and a Gaussian viewer. This report asks three practical questions:

1. How do estimated cameras, reference cameras, and registered sensor depth affect held-out rendering and depth scores?
2. Does short Gaussian fitting improve held-out image quality without harming geometry?
3. Does the learned occupancy model improve hidden-space occupancy on held-out scenes, and does that result transfer to room video?

This is a system characterization. It does not introduce a new depth model, Gaussian representation, or scene-completion architecture. We do not claim a state-of-the-art result or a measured advantage over other reconstruction systems. The closest geometry models in this study are DA3 and VGGT; VGGT was not run as a baseline [Lin et al., 2025; Wang et al., 2025].

The report makes three evidence-backed contributions. It documents an end-to-end local reconstruction implementation with separate observed, inferred, and unknown layers. It provides held-out camera and depth controls on two indoor RGB-D sequences. It reports occupancy-completion results separately from Gaussian image quality and shows where those results do not transfer.

## 2. Related work

### 2.1. Multi-view geometry

Depth Anything 3 predicts spatially consistent geometry from one or more views with or without known camera poses [Lin et al., 2025]. Outframe uses DA3 Small for depth and camera estimates. The camera-control experiments replace only the estimated cameras with independent reference poses, then separately replace DA3 input depth with registered sensor depth. VGGT predicts camera parameters, point maps, depth maps, and tracks from multiple views, but it was not evaluated here [Wang et al., 2025].

### 2.2. Gaussian rendering

3D Gaussian Splatting represents a scene with anisotropic Gaussians and optimizes their appearance and geometry for novel-view rendering [Kerbl et al., 2023]. Outframe initializes splats from fused, cross-view-supported depth and renders them in its browser viewer. The reported 40-step fitting controls keep centers and cameras fixed. They do not test the full geometric optimization used by the original method.

### 2.3. Scene completion

ScanComplete predicts complete geometry and semantic labels from partial 3D scans [Dai et al., 2018]. Outframe’s learned completion model is smaller and operates on a 16×16×16 occupancy grid. It is trained with registered-depth labels and produces occupancy logits. It is a separate research path: the default reconstruction pipeline currently uses architectural completion, not the learned model. Neither completion result can recover the unique true contents of areas that were never observed.

## 3. System

### 3.1. Input preparation and view selection

The application accepts an MP4 or MOV video up to 10 minutes and 1 GiB, or an ordered set of 2–40 JPG, PNG, or WebP photos. Photo originals remain unchanged. For video, FFmpeg corrects display rotation, scales candidate images to at most 640 pixels on the long side, and extracts a bounded set of at most 160 candidates. A sharpness and overlap selector chooses views for geometry inference. The high-detail profile uses up to 20 views. A photo set uses the same view-selection checks.

The ten-minute check covered candidate-frame decoding and selection on a generated clip. It did not run a ten-minute capture through full reconstruction. A single photo is rejected because this pipeline relies on camera motion and multi-view support.

### 3.2. Geometry and evidence

DA3 Small predicts depth, confidence, and camera parameters for selected frames. Outframe fuses compatible observations into a shared relative-scale scene. The voxel grid records observed surface cells and observed free-space cells separately. Architectural completion can add inferred cells where its plane constraints support a continuation. Cells with no evidence remain unknown. Inferred geometry is not counted as observed evidence.

For independent evaluation, the reference-to-scene similarity transform and relative depth scale are fit from input-view references only. The transform is frozen before held-out scoring. Held-out RGB, depth, and poses are not used for reconstruction, fitting, or alignment.

### 3.3. Gaussian scene and fitting

Outframe initializes a Gaussian set from cross-view-supported depth. The optional gsplat fitting step adjusts rendering parameters against input RGB. The controlled 40-step runs preserve Gaussian centers, rotations, camera calibration, observations, occupancy evidence, point support, and inferred mesh while changing appearance parameters. This isolates a limited appearance fit. It does not establish that the scene geometry is correct.

### 3.4. Learned occupancy completion

The separate completion model is an 85,985-parameter 3D U-Net. It takes a four-channel 16³ grid containing partial occupancy, observed free space, visibility, and a structural prior. It predicts one occupancy logit per cell. Training uses labeled grids derived from procedural scenes and registered-depth datasets. The trainer uses supervised occupancy losses with penalties for free-space violations and loss of observed surfaces. It uses fixed validation for checkpoint selection and fresh validation probes. This is supervised learning, not reinforcement learning.

The Android ONNX export uses a 0.9 probability threshold, preserves visible cells, limits inferred cells to two grid cells from observed surfaces, and leaves other cells unknown. It accepts a prepared grid. It does not process video, estimate poses, infer image depth, fuse RGB frames, or render a Gaussian scene on the phone.

## 4. Experimental setup

### 4.1. Hardware and software

CUDA runs used an NVIDIA RTX 5060 Laptop GPU with compute capability 12.0 and 8,151 MiB of VRAM. The runtime used PyTorch 2.10.0+cu128, CUDA toolkit 12.8, and gsplat 1.5.3. DA3 Small was pinned to revision `e08cab65ca0ec38e7826075418411ab90cab4da3`; the local weight file SHA-256 was `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`. CUDA builds and browser checks require the local setup described in [the benchmark record](docs/BENCHMARKS.md).

### 4.2. Independent reference sequences and splits

| Dataset | Reconstruction inputs | Held-out views | Independent reference | Source pin |
| --- | --- | --- | --- | --- |
| ICL-NUIM living room `kt0` | RGB IDs 431, 461, 491, 521, 551, 581, 611, 641 | RGB-D IDs 476, 536, 596, 671 | Registered RGB-D and reference poses | RGB-D archive SHA-256 `4eca8c2e9f77c1bd7436c746d22ea6144b8c01fe9bc29a84e734186823f1f1ad`; pose SHA-256 `658bfae1e3118c9f97ad7c99721649e3de65b16e209c1f5271dbc2a84cb67d61` |
| TUM RGB-D Freiburg 1 desk | Eight adjacent starting views | Positions 8, 16, 24, 32 | Registered sensor depth and reference poses | Archive SHA-256 `e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c` |

ICL-NUIM provides synthetic RGB-D trajectories for reconstruction evaluation [Handa et al., 2014]. TUM RGB-D provides real sensor sequences with reference trajectories [Sturm et al., 2012]. For both datasets, all alignment used input-view references. Held-out references were opened only after the alignment and split were frozen. One early ICL split produced a negative fitted scale and was rejected before scoring. An early TUM split failed the overlap check and was also rejected before scoring. The accepted split IDs and exact replay commands are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 4.3. Metrics

- **PSNR** measures pixelwise RGB error against held-out reference images. In the first ICL table, all valid reference pixels are scored; uncovered render pixels count as black.
- **SSIM** is computed over valid reference pixels using an 11×11 Gaussian window and the standard constants from the implementation [Wang et al., 2004].
- **Coverage** is the fraction of valid pixels with rendered alpha at least 0.25.
- **Depth RMSE** compares rendered camera-Z depth with registered reference depth. The first ICL table uses pixels supported by both renders. Camera-control rows use the intersection of valid reference depth and alpha support in all three camera/depth variants for the same fit setting.
- **Unknown-occupancy IoU** uses only voxels with valid independent labels that the model did not observe. IoU is TP / (TP + FP + FN). Cells with no reference ray coverage are unscored.
- **Free-space conflicts** count inferred cells intersecting independent reference rays that show free space. They are reported separately from conflicts with Outframe’s own evidence.

The two image protocols use different masks and alignments. Their absolute scores must not be compared as if they were one experiment. The reported dataset experiments cover one sequence per dataset and one held-out split each. The paper reports no confidence intervals or statistical significance.

### 4.4. Occupancy training split

The selected checkpoint’s mixed corpus contains 4,496 crops: 432 procedural, 64 ICL-NUIM, 64 TUM RGB-D, 3,040 Hypersim, 704 ARKitScenes, and 192 ETH3D. Scene-level partitions contain 2,944 training, 728 validation, and 824 test crops. The 576 fresh test crops come from scenes that the parent checkpoint had not seen. The corpus manifest, archive digests, per-source results, and training logs are local under ignored `artifacts/` and are summarized in the [training benchmark](docs/BENCHMARKS.md#training-and-android-export-2026-11-30).

## 5. Results

### 5.1. ICL-NUIM Gaussian baseline

The first ICL experiment renders at 640×480. It aligns estimated scene cameras to the reference using input poses only. Input-camera center RMSE after alignment is 0.280 m, and mean orientation error is 2.139°. The output scene remains labeled relative scale. RGB metrics score all 307,200 valid pixels per reference, including uncovered pixels as black. Depth RMSE uses common alpha support between the initialized and fitted renders.

| Held-out view | PSNR, dB, initialized / fit | SSIM, initialized / fit | Coverage, initialized / fit | Common depth pixels | Depth RMSE, m, initialized / fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 476 | 9.164 / 9.381 | 0.3421 / 0.3654 | 56.0% / 58.7% | 172,160 | 0.4941 / 0.4996 |
| 536 | 11.362 / 11.965 | 0.5388 / 0.5735 | 78.2% / 81.7% | 240,236 | 0.4901 / 0.4915 |
| 596 | 10.354 / 10.510 | 0.3279 / 0.3387 | 56.1% / 57.6% | 172,279 | 0.4740 / 0.4748 |
| 671 | 11.251 / 11.602 | 0.3844 / 0.4100 | 63.5% / 66.2% | 195,155 | 0.5274 / 0.5242 |
| Mean | **10.533 / 10.865** | **0.3983 / 0.4219** | **63.5% / 66.1%** | — | **0.4964 / 0.4975** |

The 40-step fit improved PSNR and SSIM on all four views and raised mean coverage by 2.6 percentage points. Common-support depth RMSE worsened slightly overall, from 0.4964 m to 0.4975 m. Both scene versions still had visible holes, blur, and displacement. The fit is therefore a modest RGB result on one synthetic sequence, not a general quality improvement.

### 5.2. Camera and depth controls

The matched controls use the same input RGB, fusion settings, Gaussian budget, and held-out references. They compare DA3 estimated cameras and depth, reference cameras with the same DA3 depth, and reference cameras with sensor depth from input views. The table reports common-support PSNR, SSIM, and depth RMSE. Support counts are shown to make the pixel masks explicit.

| Dataset / fit | Cameras + depth | PSNR (dB) | SSIM | Depth RMSE (m) | Common pixels |
| --- | --- | ---: | ---: | ---: | ---: |
| ICL initialized | Estimated + DA3 | 14.521 | 0.6122 | 0.44584 | 186,390 |
| ICL initialized | Reference + DA3 | 20.450 | 0.7322 | 0.17051 | 186,390 |
| ICL initialized | Reference + sensor | 21.129 | 0.7514 | 0.13960 | 186,390 |
| ICL 40 steps | Estimated + DA3 | 14.622 | 0.6250 | 0.46354 | 195,809 |
| ICL 40 steps | Reference + DA3 | 24.663 | 0.8101 | 0.17489 | 195,809 |
| ICL 40 steps | Reference + sensor | 26.329 | 0.8377 | 0.13877 | 195,809 |
| TUM initialized | Estimated + DA3 | 12.001 | 0.4869 | 0.1099 | 146,244 |
| TUM initialized | Reference + DA3 | 12.918 | 0.5140 | 0.1091 | 146,244 |
| TUM initialized | Reference + sensor | 14.293 | 0.5307 | 0.0808 | 146,244 |
| TUM 40 steps | Estimated + DA3 | 12.068 | 0.4966 | 0.1149 | 149,400 |
| TUM 40 steps | Reference + DA3 | 12.939 | 0.5317 | 0.1150 | 149,400 |
| TUM 40 steps | Reference + sensor | 13.988 | 0.5381 | 0.0822 | 149,400 |

Reference cameras reduced initialized common-support depth RMSE on ICL from 0.44584 m to 0.17051 m with the same DA3 depth. On TUM, reference cameras reduced it from 0.1099 m to 0.1091 m. Replacing DA3 input depth with registered sensor depth reduced it further on both datasets. Forty-step fitting raised depth RMSE in five of six comparisons and slightly reduced it in one. RGB fitting improved some scores but did not improve depth consistently.

This control indicates that camera and depth quality are major error sources in the tested sequences. It does not show that reference-pose reconstruction is available for an ordinary phone video. The reference poses and sensor depth are evaluation controls, not production inputs.

### 5.3. Architectural completion against hidden geometry

The first ICL completion test uses a wider, held-out depth sweep. It scores only 8,003 valid model-unseen cells, including 958 occupied targets. The model had reference ray labels for these cells and was not given their held-out depth during reconstruction.

| Measure | Observed-only | Architectural completion |
| --- | ---: | ---: |
| Hidden true positives | 0 | 3 |
| Hidden false positives | 0 | 0 |
| Hidden false negatives | 958 | 955 |
| Hidden occupancy IoU | 0.0000 | 0.0031 |
| Scored hidden cells left unknown | 8,003 | 8,000 |
| Inferred cells conflicting with model surface/free-space evidence | 0 / 0 | 0 / 0 |
| Inferred cells intersecting independent reference free space | 0 | 292 |
| Unknown cells in the full grid | 45,927 | 44,657 |

The model preserves its own evidence but predicts almost none of the reference-hidden occupied cells. The 292 independent free-space conflicts are counted across all reference rays and include cells visible in reference input views; they are not limited to the hidden-only scoring mask. This result does not support a claim that architectural completion improves true hidden geometry.

A separate reference-camera and sensor-depth control used a different voxel size and alignment. It scored 70 true positives, 9 false positives, and 829 false negatives among 900 hidden occupied targets, for IoU 0.0771. It left 5,285 valid hidden cells unknown. Forty of 993 inferred cells intersected independent reference free space, and 12 observed surface cells did as well. The grid differs from the first test, so these voxel counts and IoUs are not directly comparable. Both tests show substantial missed or conflicting geometry.

### 5.4. Learned occupancy model

Training was supervised rather than reinforcement learning. The stages changed both data and training budget, so parent-to-winner comparisons measure the combined change.

| Stage | Training budget | Train / validation / test data | Held-out result |
| --- | ---: | ---: | --- |
| Mixed-data baseline | 15 epochs | 208 crops / 24 procedural rooms plus rotating probes / 88 crops | Pooled unknown IoU 0.4380 → 0.5600; free-space violations 5.71% → 1.18% versus procedural-only epoch 12 |
| Overnight extension | 14,711 epochs | 1,184 / 216 / 248 | Pooled unknown IoU 0.2659 → 0.4599; free-space violations 1.61% → 0.08%; new Hypersim rooms 0.1237 → 0.2965 |
| Daytime extension | 8,904 epochs | 2,944 / 728 / 824 | On 576 fresh crops, pooled unknown IoU 0.3516 → 0.4314; free-space violations 0.107% → 0.082% |

The first comparison combines new data and a larger training budget. The overnight comparison uses the same 248 test crops for its parent and winner. The daytime comparison uses the same 576 fresh crops for its parent and winner. It also raises IoU on the 248 previously scored crops from 0.4599 to 0.4895. The overnight validation score peaked at 0.6253 after 200 additional epochs, then ended at 0.5719. The daytime mean validation IoU across sources rose from 0.5275 to 0.5779.

For the 15-epoch run, training loss fell from 1.0810 to 0.2923 and fixed-validation IoU rose from 0.6792 to 0.7827. Its test comparison changed both the data mix and training budget. The external ICL-NUIM and TUM tests each contain crops from one held-out scene, so those crops are correlated.

The final daytime run added Hypersim, ARKitScenes, and ETH3D crops. On 576 fresh held-out crops, pooled unknown occupancy IoU increased from 0.3516 for the overnight parent to 0.4314 for the selected checkpoint. The measured observed-free violation rate fell from 0.107% to 0.082%. Per-source fresh test results were:

| Held-out source | Crops | Parent IoU | Selected IoU | Parent free-space violations | Selected free-space violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hypersim | 320 | 0.4098 | 0.4458 | 0.06% | 0.06% |
| ARKitScenes | 192 | 0.3373 | 0.4385 | 0.25% | 0.15% |
| ETH3D | 64 | 0.2656 | 0.3229 | 0.46% | 0.34% |
| Pooled | 576 | 0.3516 | 0.4314 | 0.107% | 0.082% |

These scores measure occupancy prediction from registered depth on prepared crops. They do not measure camera estimation, Gaussian rendering, image sharpness, or whole-room accuracy. The 16³ model is not integrated into the default reconstruction pipeline. On a saved private room grid, its output added more inferred cells than its parent, but no independent scan exists to say whether those cells are correct.

The ONNX export is 367,781 bytes and contains 85,985 model parameters. On an Android API 24 x86_64 emulator, its procedural fixture had 1.85 ms measured forward-pass time. On a separate emulator run with the private room's prepared grid, two runs took 2.81–4.90 ms and maximum output probability drift from PyTorch was 4.13×10⁻⁶. This is not a measurement on a Nothing Phone or ARM64 hardware. The model accepts an already prepared grid and does not reconstruct a room from video.

### 5.5. Phone-video and photo integration

The private phone capture has no registered scan, so it supports only integration and visual checks. In one high-detail video run, 20 cameras produced 99,755 Gaussians, 677,112 supported samples, and 2,317 inferred voxels. The render showed somewhat clearer cabinet edges in the starting view, but fine objects stayed soft and the orbit remained warped. No accuracy score is available.

An eight-photo set extracted from the same capture completed with eight cameras, 114,672 Gaussians, 350,223 supported samples, and 2,909 inferred voxels. It took 7.49 s in one local CUDA run. A set sampled from widely separated parts of the video produced disconnected fragments. Photo upload and rendering work, but these checks do not establish reconstruction quality.

A generated 600-second clip passed bounded candidate-frame decoding and selection. Full inference and reconstruction were not run for that clip. The supported ten-minute upload bound is an ingestion limit, not a demonstrated ten-minute reconstruction result.

### 5.6. Runtime and memory

The following are individual local runs, not throughput comparisons. Geometry inference and Gaussian fitting are reported separately. CUDA reserved memory includes cached allocator blocks.

| Run | Total time | Geometry inference | Geometry peak allocated / reserved | Gaussian fitting | Fit peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| High-detail phone video, one warm run | 17.59 s | 4.63 s | 2,003,465,216 / 2,994,733,056 bytes | 2.09 s | 66,041,856 bytes |
| Eight-photo set, one run | 7.49 s | 2.01 s | 1,584,802,816 / 2,575,302,656 bytes | 1.20 s | 70,956,032 bytes |
| Fresh TUM DA3 control | Not reported as an end-to-end comparison | 1.4814 s | 433,940,992 / 616,562,688 bytes | 1.184 s | 11.84 MiB |

The timings differ in settings, cache state, and inputs. Do not use them to claim one input type or profile is faster. Full stage timings, CUDA peaks, and replay commands are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## 6. Discussion

The clearest result is diagnostic: when Outframe receives reference cameras, the controlled ICL and TUM results improve, even though DA3 depth is unchanged. Registered sensor depth improves them further. This points to estimated cameras and depth scale as important sources of error in these runs.

Short Gaussian fitting makes the first ICL render score better in RGB, but it slightly worsens common-support depth RMSE. Across the camera and depth controls, fitting does not consistently improve geometry. The table and laptop in the private capture remain blurry. Extra splats, longer fitting, and higher input resolution have not been shown to restore fine detail reliably.

The completion model’s held-out crop scores improve over its parent, but the architectural completion test on independent hidden geometry remains weak. These are different tasks and metrics. Neither number establishes better complete-room reconstruction. The occupancy model also has not been compared head-to-head with a current completion model under identical inputs, splits, and evaluation masks.

Outframe currently demonstrates a working local pipeline, photo and video intake, interactive Gaussian rendering, and explicit evidence layers. It does not yet demonstrate reliable whole-room accuracy from ordinary phone video, recovery of unseen object detail, metric scale without an external anchor, or full on-device reconstruction.

## 7. Limitations and threats to validity

- The geometry evaluation covers one ICL-NUIM synthetic living room and one TUM RGB-D sequence. It does not establish generalization across rooms, phones, lighting, or motion patterns.
- Each geometry sequence uses one fixed input/holdout split. There are no confidence intervals or tests across random seeds.
- The ICL first-baseline alignment has 0.280 m input-camera center RMSE. Alignment uncertainty can affect depth and RGB comparisons.
- The initial Gaussian fit and camera-control experiments use different metrics masks and alignments. Their absolute scores must remain separate.
- The private phone video has no independent room scan. Visual inspection cannot establish metric accuracy.
- PSNR and SSIM do not fully measure perceived detail or geometry. The report does not include LPIPS or human preference testing.
- The occupancy model is trained on small prepared grids. Its test results do not imply pixel-level appearance quality or reliable completion from DA3-estimated phone geometry.
- The Android runtime checks used an x86_64 emulator. Performance on the target Nothing Phone (4b) is unmeasured.
- The published research corpus combines datasets with different terms. The model remains in a private Hugging Face repository while derived-weight distribution terms are reviewed. The paper does not grant rights to the source data.
- Several proposed methods in Outframe.md remain hypotheses. No generative appearance model or competing full pipeline was reproduced for this report.

## 8. Conclusion

Outframe can turn overlapping phone video or photo views into a browsable Gaussian scene while keeping observed, inferred, and unknown geometry separate. The independent tests show that camera and depth quality strongly affect reconstruction. A short Gaussian fit can improve RGB scores without improving depth. The architectural completion baseline missed nearly all hidden occupied voxels in the first ICL test. The learned occupancy model improved its held-out crop score over its parent, but it has not been shown to improve complete-room reconstruction or visual detail.

The next research gate is a multi-scene comparison using frozen input-only alignments, independent reference geometry, and matched baselines. The real phone capture needs an independent scan before anyone can claim accurate room reconstruction. The Nothing Phone needs a full pipeline test before Outframe can claim on-device reconstruction.

## 9. Reproducibility and artifacts

All source media, reference archives, weights, generated scenes, screenshots, and local job state remain under ignored `artifacts/` or model caches. The data split definitions, checksums, stage logs, per-view metrics, failure cases, and exact commands are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The training procedure and export command are in [docs/TRAINING.md](docs/TRAINING.md). The verified feature map is in [PROGRESS.md](PROGRESS.md).

The following commands summarize the accepted evaluation workflow. Use fresh output directories for each replay. The preparation scripts fetch pinned references and write their files under `artifacts/`.

```sh
source artifacts/verification/cuda-env.sh
.venv/bin/outframe doctor
.venv/bin/python scripts/verify-cuda.py
.venv/bin/python scripts/benchmark-icl-nuim.py prepare
.venv/bin/python scripts/benchmark-icl-depth-control.py --output artifacts/verification/quality-investigation/icl-replay
.venv/bin/python scripts/benchmark-tum-quality.py --output artifacts/verification/quality-investigation/tum-replay
.venv/bin/pytest -q
npm --prefix frontend run build
```

The Python suite passed all 38 tests. The production frontend build passed. The real eight-photo upload, scene load, orbit, provenance layers, and Gaussian download passed in Chromium. These checks verify software behavior, not reconstruction accuracy.

For a room capture, install the pinned dependencies, download DA3 Small on first use, and start the local viewer:

```sh
uv sync --locked --python 3.12 --extra dev
./scripts/install-da3.sh
.venv/bin/outframe doctor
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/outframe reconstruct room.mp4 --profile high-detail --out artifacts/my-room
.venv/bin/outframe serve
```

Open `http://127.0.0.1:8000` to upload video or 2–40 ordered room photos. The standard pipeline runs locally. The Android ONNX model runs only on a prepared occupancy grid.

## 10. References

1. Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. “3D Gaussian Splatting for Real-Time Radiance Field Rendering.” *ACM Transactions on Graphics* 42(4), 2023. [Project page](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), [arXiv:2308.04079](https://arxiv.org/abs/2308.04079).
2. Haotong Lin, Sili Chen, Junhao Liew, Donny Y. Chen, Zhenyu Li, Guang Shi, Jiashi Feng, and Bingyi Kang. “Depth Anything 3: Recovering the Visual Space from Any Views.” arXiv:2511.10647, 2025. [Paper](https://arxiv.org/abs/2511.10647).
3. Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. “VGGT: Visual Geometry Grounded Transformer.” *Proceedings of CVPR*, 2025, pp. 5294–5306. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html).
4. Angela Dai, Daniel Ritchie, Martin Bokeloh, Scott Reed, Jürgen Sturm, and Matthias Nießner. “ScanComplete: Large-Scale Scene Completion and Semantic Segmentation for 3D Scans.” *Proceedings of CVPR*, 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Dai_ScanComplete_Large-Scale_Scene_CVPR_2018_paper.html).
5. Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. “Image Quality Assessment: From Error Visibility to Structural Similarity.” *IEEE Transactions on Image Processing* 13(4), 2004, pp. 600–612. [DOI: 10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861).
6. Ankur Handa, Thomas Whelan, John McDonald, and Andrew J. Davison. “A Benchmark for RGB-D Visual Odometry, 3D Reconstruction and SLAM.” *Proceedings of ICRA*, 2014, pp. 1524–1531. [DOI: 10.1109/ICRA.2014.6907054](https://doi.org/10.1109/ICRA.2014.6907054), [dataset page and license](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html).
7. Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard, and Daniel Cremers. “A Benchmark for the Evaluation of RGB-D SLAM Systems.” *Proceedings of IROS*, 2012, pp. 573–580. [DOI: 10.1109/IROS.2012.6385773](https://doi.org/10.1109/IROS.2012.6385773), [dataset page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).
8. Mike Roberts, Jason Ramapuram, Anurag Ranjan, Atulit Kumar, Miguel Angel Bautista, Nathan Paczan, Russ Webb, and Joshua M. Susskind. “Hypersim: A Photorealistic Synthetic Dataset for Holistic Indoor Scene Understanding.” *Proceedings of ICCV*, 2021, pp. 10912–10922. [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Roberts_Hypersim_A_Photorealistic_Synthetic_Dataset_for_Holistic_Indoor_Scene_Understanding_ICCV_2021_paper.html), [dataset and license](https://github.com/apple-aiml-research/ml-hypersim).
9. Gilad Baruch, Zhuoyuan Chen, Afshin Dehghan, Tal Dimry, Yuri Feigin, Peter Fu, Thomas Gebauer, Brandon Joffe, Daniel Kurz, Arik Schwartz, and Elad Shulman. “ARKitScenes: A Diverse Real-World Dataset for 3D Indoor Scene Understanding Using Mobile RGB-D Data.” *NeurIPS Datasets and Benchmarks*, 2021. [Paper](https://arxiv.org/abs/2111.08897), [dataset and license](https://github.com/apple-aiml-research/ARKitScenes).
10. Thomas Schöps, Johannes L. Schönberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, and Andreas Geiger. “A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos.” *Proceedings of CVPR*, 2017, pp. 3260–3269. [Paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Schops_A_Multi-View_Stereo_CVPR_2017_paper.html), [ETH3D data and license](https://eth3d.ethz.ch/).
