# Repository Guidelines

## Project Structure & Module Organization
Code lives under `wavestack/`, with neural components in `models/` and lane implementations inside `models/lanes/` (`trigonometric.py`, `polynomial.py`, `wavelet.py`). Training logic, dataloaders, and configs sit in `training/` and `configs/`, while evaluation scripts live in `evaluation/`. Use `experiments/logs/` for TensorBoard runs and stash checkpoints under `experiments/checkpoints/phase_*` to mirror the execution blueprint in `Plan.md`. Keep raw datasets outside the repo (`data/`) and ignore them via `.gitignore`.

## Build, Test, and Development Commands
Use the virtual environment defined in `requirements.txt`. Typical commands:
```
pip install -r requirements.txt           # install dependencies
python training/train.py --config configs/phase1.yaml
python training/train.py --config configs/phase2.yaml --resume last.pt
python training/validate.py --checkpoint experiments/checkpoints/phase1/best.pt
python evaluation/compare.py --wavestack ckpt.pt --transformer baseline.pt
tensorboard --logdir experiments/logs     # monitor metrics
```
Prefer short iterative runs with `configs/phase1_debug.yaml` before longer sweeps.

## Coding Style & Naming Conventions
All code is Python 3.11. Use 4-space indentation, type hints, and doctrings describing tensor shapes. Follow the existing module naming: lowercase with underscores for files and functions (`compute_lane_entropy`). Classes stay in PascalCase (`TrigonometricLane`). Run `ruff check .` and `black .` before pushing. Keep imports grouped stdlib/third-party/local and guard quick scripts with `if __name__ == "__main__":`.

## Testing Guidelines
Add unit tests under `tests/` mirroring the module tree (e.g., `tests/models/test_trigonometric_lane.py`). Use `pytest -q` locally; CI expects green tests plus a smoke training check (`python training/train.py --config configs/phase1_sanity.yaml --max_steps 20`). Name tests `test_<unit_under_test>` and assert tensor shapes, numerical ranges, and lane-specific properties (e.g., entropy > 0.7).

## Commit & Pull Request Guidelines
Commits follow the imperative mood (`Add polynomial lane gating`) and should group by feature or fix. Reference configs or experiments in the body when relevant (`Experiments: experiments/logs/phase2_lr_sweep`). Pull requests need: summary, validation evidence (loss curves, tensorboard screenshot, or command transcript), linked issue, and regression risks. Include reproduction steps (`python training/train.py --config configs/phase2.yaml --max_steps 5000`) plus any follow-up todos.

## Experiment Tracking
Every training/eval run must be appended to `EXPERIMENTS.md` with date, config path, command, hardware, and outcome so we can trace regressions. Use the existing template (e.g., `phase1_debug`) and include key metrics or anomalies (OOMs, lane collapse) plus links to logs/checkpoints if stored externally.

## Security & Configuration Tips
Never commit datasets, checkpoints, or secrets—use environment variables via `.env` and document required keys in `README.md`. Validate GPU availability with `python -c "import torch; print(torch.cuda.is_available())"` before running large jobs, and keep machine-specific configs (paths, job scripts) out of version control.
