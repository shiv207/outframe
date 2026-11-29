# coninue

Continue development of Outframe from this checkout. Start by reading `AGENTS.md`, `PROGRESS.md`, `Outframe.md`, and `docs/BENCHMARKS.md`. Check the current branch, working-tree status, last commits, host RAM, and GPU before changing dependencies. The original session used an Apple M2 with 8 GB unified memory. The target is an RTX 5070 Laptop GPU on Linux.

Reproduce the baseline before changing it. Follow `README.md` to install the pinned environment. Run `.venv/bin/pytest -q` and `npm --prefix frontend run build`. Then follow `.cursor/skills/verify-outframe/SKILL.md` to fetch the cited phone clip, run the actual DA3 checkpoint, inspect the scene assets, and exercise upload and the viewer. Treat each check as unverified until the current session runs it. Use `PROGRESS.md` to pick the highest-priority unfinished verification or implementation gate.

On the Linux target, verify the driver, compute capability, PyTorch CUDA kernel, and gsplat forward and backward pass. Run the low-VRAM profile on a real indoor clip. Record separate inference and fitting memory peaks and check that initialized and optimized splats retain identical centers. Compare held-out renders with independently aligned camera references when available. Keep architectural and learned completion subject to the observed surface and free-space masks. Keep unvalidated trained weights out of the reconstruction path.

Make the smallest change that closes a verified gap. Update `PROGRESS.md`, benchmark evidence, and this prompt only when the next session’s starting point changes. Keep media, weights, job state, and generated binary scenes out of version control. Preserve existing user changes and use the session's instructions for publishing commits.
