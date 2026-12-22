# RoboGrammar Co-Design Benchmarks (EPFL CREATE Lab — Part 1)

Semester project experiments extending [allanzhao/RoboGrammar](https://github.com/allanzhao/RoboGrammar) (original documentation preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md)).

## Study Scope
- **Design space:** derivations capped at `<= 20` segments (exploratory 40-seg runs archived under `results/logs/pilots/`).
- **Algorithms:** GHS (2,000 iterations) vs. MCTS (3,000 iterations), 3 seeds per terrain.
- **Controllers:** closed-loop MPPI-MPC vs. open-loop CMA-ES (30 runs each, 60 total).
- **Terrains:** `LowTunnel`, `Wall`, scaled `Step`, `Gap`, custom `NarrowTrench` (+ `Flat` transfer test terrain).

## Repository Layout
- `core/`, `data/`, `examples/`, `extern/`, `media/`: RoboGrammar codebase and custom grammar `.dot` files (`data/designs/`).
- `scripts/benchmark/`: launch, open-loop evaluation, cross-terrain transfer, and plotting scripts.
- `scripts/exploratory/`: earlier dual-environment / no-yaw / v3 grammar experiments.
- `results/logs/mpc/`: 30 MPPI-MPC runs (15 GHS with `designs.csv` + 15 MCTS CSVs).
- `results/logs/openloop/`: 30 Open-Loop CMA-ES runs (15 GHS with `designs.csv` + 15 MCTS CSVs).
- `results/logs/pilots/`: validation/paper runs, 40-segment tests, cross-validation CSVs, and exploratory dual/no-yaw runs. Heavy PyTorch checkpoints (`*.pt`) and pilot thumbnails are excluded from Git.
- `results/summaries/`: raw cross-terrain transfer CSV matrices (MPC and Open-Loop).
- `results/figures/`: cross-terrain transfer plots and summary CSV matrices (`mpc_transfer/`, `openloop_transfer/`).

## Note on Paths
The scripts in `scripts/` were originally executed from the repository root with `logs_*` directories at root level. Adjust input/output paths before re-running them directly.
