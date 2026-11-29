# ADR 0002. Store evidence before generating completion

Record observed free-space and surface counts independently of the inferred mask. Surface takes precedence when discretized ray votes collide. The grid defaults to unknown. Clip the inferred plane mesh to nearby unknown cells and cap extension distance by local plane support.

The alternative is one fused probability map and an appearance model shared by all geometry. That makes it hard to see whether a visual surface has camera support. Keep observed points and Gaussians immutable under architectural completion. An update can integrate more observations, invalidate the inferred mask locally, and regenerate the separate mesh.
