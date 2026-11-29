# Synthetic completion training

Run `.venv/bin/outframe train --config configs/completion.toml`. Inspect the saved metrics and checkpoint paths. Verify disjoint scene-level splits, nonzero gradient flow, declining loss in the smoke run, and held-out synthetic IoU. Resume into a longer run with `--resume` and an increased epoch budget. Use `tests/test_training.py` to check validity masking and checkpoint behavior.
