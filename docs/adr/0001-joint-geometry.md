# ADR 0001. Estimate relative cameras and depth jointly

Use pinned DA3 Small with bounded input size and an explicit geometry result. Carry K, world-to-camera transforms, Z depth, aligned RGB and raw confidence together. Treat world scale as relative.

A separate SfM and monocular-depth stack would give independently optimized camera poses, but requires per-frame depth alignment and has another failure point on sparse footage. Keep it available for an independent comparison. Gate reconstruction on image evidence for translation and cross-view depth consistency even when the model returns plausible values.

See [the research comparison](../RESEARCH.md) and [measured runs](../BENCHMARKS.md).
