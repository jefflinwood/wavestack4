# Experiment Log

## Index
- [2024-Phase1-Debug](#2024-phase1-debug)

---

### 2024-Phase1-Debug
- **Date**: 2024-??-?? (MacBook Pro M2, 16GB)
- **Config**: `wavestack/configs/phase1_debug.yaml`
- **Command**: `uv run python -m wavestack.training.train --config wavestack/configs/phase1_debug.yaml`
- **Purpose**: Sanity-check full training loop on constrained local hardware.
- **Key Settings**:
  - 3 layers, lane dims 64/64/96
  - Sequence length 512, batch size 4
  - 500 total steps, LR 5e-4, no grad accumulation
- **Outcome**: Training completed without OOM; validates pipeline (data → model → logging → checkpoints) before scaling up.
- **Notes**:
  - Keep using this config for local development.
  - For larger runs, gradually increase seq_len or batch_size to probe MPS limits before reverting to `phase1.yaml` on a larger GPU.
