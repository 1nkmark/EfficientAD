# Phase 0 server configuration

Execution: executing-plans, directly authorized by the user. Existing design choices remain in effect.

Goal: configure an isolated server environment and resources, use English names
`phase0_sample1` and `phase0_sample2`, and deliver commands without starting experiments.

Constraints: follow jch_Server_Usage_Guide.md; all server writes under /data/jch;
no training, inference, benchmark, or GPU smoke execution during configuration.
Preserve existing DINOv3 paths by creating English dataset views using symlinks.
Use Python 3.12, torch 2.6.0 CUDA 12.4 (matching tested model version), pinned PDN
teachers, and Imagenette training images as an explicitly documented penalty variant.

- [x] Add phase0 configs and a command dispatcher with --gpu accepted at the end.
      Resolve physical index to GPU UUID; print requested index and exit status at end,
      including failures. Test dispatch and failure handling with no model execution.
- [x] Create dedicated environment, download and verify teachers and auxiliary data,
      create English dataset views, relocate manifests and verify raw file hashes.
- [x] Verify dependency consistency and static command/config syntax, without model runs.
- [ ] Publish/sync code; document exact preflight, smoke, full training, inference and
      benchmark commands for both samples, and record versions/resource hashes.

Review focus: preserve existing dataset contents; no silent penalty ablation; physical
GPU index is not confused with visible cuda:0; command failure retains nonzero status;
smoke outputs are separate from formal experiments; do not overwrite existing results.
