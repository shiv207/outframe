# Synthetic completion training

Run `.venv/bin/outframe train --config configs/completion.toml`. Inspect the saved metrics and checkpoint paths. Verify disjoint scene-level splits, nonzero gradient flow, declining loss in the smoke run, and held-out synthetic IoU. Resume into a longer run with `--resume` and an increased epoch budget. Use `tests/test_training.py` to check validity masking and checkpoint behavior.

For the mixed-data experiment, run `.venv/bin/python scripts/prepare-completion-data.py` and `.venv/bin/outframe train --config configs/completion-mixed.toml`. Check the fixed validation ranking, 30 distinct probe room IDs across 15 epochs, and the selected checkpoint's test metrics. Replay the winner with `outframe evaluate-completion --checkpoint ... --manifest ...` and validate a single labeled crop with `--sample`.

Use the [Android export command](../../../../docs/TRAINING.md#export-a-completion-checkpoint-for-android) to verify a trained checkpoint against the matching desktop ONNX Runtime CPU package. Read `contract.json` and `verification.json` for the tensor layout, prediction drift, and evidence masks. Record emulator and physical phone runs separately.
