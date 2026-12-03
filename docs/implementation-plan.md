# Braid EfficientAD Implementation Plan

> Execution: native, using executing-plans and test-driven-development. User explicitly approved direct configuration on 2026-12-03; no additional design approval is needed.

**Goal:** Prepare a portable PDN EfficientAD-S/M experiment, publish code to 1nkmark/EfficientAD, then sync code to the server if access is available. Server environment installation and training are a separate phase.

**Architecture:** Minimal PyTorch, frozen pretrained PDN teacher + trainable student + autoencoder. Fixed 256×256 network input, configurable native-resolution overlapping tiles, train-only ROI estimation, image-level disjoint train/calibration/test split. Preserve the existing DINOv3 project outside this repository.

**Spec:** User-approved recommendation in the parent workspace's `docs/2026-12-03-efficientad-preparation-audit.md`.

## Global constraints

- Preserve upstream attribution at commit fcab5146f84ae17597044ad5ddf1656ccf805401; explicitly label it an unofficial reproduction.
- Do not install or alter a server environment, download datasets automatically, or run training on the server.
- Only code/configuration/tests/documentation go to GitHub. Weights, raw images and generated manifests/results remain outside Git.
- Train only on normal training images; calibration uses separate normal images; final metrics use independent normal test images and anomalies.
- Standard network input 256×256; tile side 512, stride 384, configurable resize baseline. Train batch 1; seed 42; 70,000 steps; Adam 1e-4, weight decay 1e-5; hard quantile .999; map quantiles .9/.995; image score top 1%; threshold normal quantile .995.
- Auxiliary ImageNet-style penalty images required by default; an explicit no-penalty switch records an ablation.
- Run locally with existing interpreter/libraries. Clearly report unavailable PyTorch integration tests rather than presenting static validation as a training run.

## Review focus

- Split leakage through duplicate images or sibling tiles; keep content hashes and explicit group assignments.
- Borders, small ROIs and non-square images must be covered and reconstructed without uncovered pixels.
- Checkpoint/config/manifest mismatch must fail instead of silently changing preprocessing.
- Constant calibration maps and too-small partitions must fail with actionable errors.
- Server sync must be non-destructive and restricted to the dedicated project directory.

## Task 1: data/configuration and metrics

Files: `braid/config.py`, `braid/data.py`, `braid/metrics.py`, `configs/*.json`, `tests/test_data.py`, `tests/test_metrics.py`.

- [x] Write tests for deterministic disjoint splits, group boundaries, duplicate detection, edge tile coverage/reconstruction, metrics ties, and invalid configuration; run to observe missing implementation.
- [x] Implement configuration, train-only ROI preparation, manifest integrity and source hashes, tile map assembly and image-level scoring.
- [x] Run `python -m unittest discover -s tests -v` and prepare both real datasets without PyTorch.

Interfaces: `load_config(path) -> dict`; `prepare(config, data_root, work_dir) -> dict`; `load_manifest(path, data_root=None) -> dict`; `tile_boxes(width, height, tile_size, stride) -> list[tuple]`; `assemble_maps(maps, boxes, width, height) -> ndarray`; `classification_metrics(labels, scores, threshold) -> dict`.

## Task 2: EfficientAD training and inference

Files: `braid/networks.py`, `braid/engine.py`, `tests/test_model.py`, `third_party/`.

- [x] Write integration tests for compatible S/M output shapes, frozen teacher gradients, one optimizer step, calibration, checkpoint roundtrip and mismatch rejection.
- [x] Adapt attributed PDN/AE architecture; implement normal-only training, explicit penalty branch, statistics, calibration, checkpoint metadata and image map reconstruction.
- [x] Run available tests; run CPU integration in CI where PyTorch is installed. No accuracy claims from smoke tests.

Interfaces: `train(config, manifest, work_dir, weights_dir, penalty_dir, device, allow_no_penalty, steps=None)`; `Detector(checkpoint, manifest, device)` and `predict(record)`; `evaluate(...)`; `benchmark(...)`.

## Task 3: launch/sync and documentation

Files: `run.py`, `scripts/server_run.sh`, `scripts/sync_server.ps1`, `requirements*.txt`, `README.md`, `docs/server-next-steps.md`, `.github/workflows/tests.yml`.

- [x] Implement prepare/check/train/evaluate/predict/benchmark/download-weights commands and explicit resource validation.
- [x] Document model weights, fixed upstream revision, real local checks and deferred server checks; ship four S/M configs.
- [x] Validate CLI, compile all Python, check shell syntax if Bash is available, review changes with a fresh reviewer per executing-plans.
- [ ] Publish the verified code to the user-provided repository; verify remote commit and local file equivalence. Attempt authorized server code sync without installing its environment.
