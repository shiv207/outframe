# Outframe contributor instructions

Read `Outframe.md` and `PROGRESS.md` before changing the pipeline. The repository targets local monocular reconstruction. Preserve captured evidence and inferred geometry as independent layers. Keep uncertain regions unknown and label relative scale.

Run `.venv/bin/pytest -q` for Python changes and `npm --prefix frontend run build` for UI changes. Use `.cursor/skills/verify-outframe/SKILL.md` to verify real model inference and the viewer. Record execution evidence in `PROGRESS.md` and `docs/BENCHMARKS.md`.

Keep model weights, dataset media, generated scenes, and local job state under ignored `artifacts/` or in the model cache. Use the pinned sample retrieval script to reproduce the real video run.
