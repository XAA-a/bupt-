# Geometry and Reward Ambiguity in DPO

A controlled, six-action study of direct preference optimization (DPO), developed as an AI graduate-course research project by Sisi Xia.

The project asks when a decline in the preferred action's probability signals a decline in expected reward. It studies parameter geometry, restricted model capacity, comparison coverage, and uncertainty about rewards of unobserved actions. All experiments use local CPU computation with NumPy float64. No language model download or GPU is required.

## What the code does

- Implements standard DPO, DPO with chosen negative-log-likelihood anchoring, and fixed-coefficient DPO-Shift.
- Compares independent full-rank, coupled full-rank, and two-parameter feature matrices. The restricted condition changes both geometry and capacity.
- Samples frozen Bradley–Terry preferences under three reward vectors, three comparison graphs, and additional label flips.
- Evaluates identical deterministic policy trajectories under different rewards for unobserved actions.
- Computes exact expected reward, per-action probabilities, good-action mass, KL divergence, entropy, preference cross-entropy, and a KL-regularized reward objective.
- Produces paired bootstrap confidence intervals, sensitivity analyses, and matched-KL comparisons with explicit unreached and overshoot statuses.

The objectives and likelihood-displacement phenomenon come from existing research. This project provides a controlled implementation and mechanism analysis. Its synthetic results do not establish language-model performance gains.

## Repository contents

```text
configs/suite.json       Frozen experiment configurations
src/core.py             Policies, objectives, analytic gradients, and metrics
src/run_suite.py        CPU experiment runner and validated resume
src/analyze.py          Scalar results, paired statistics, and diagnostics
src/check_artifacts.py  Independent checks of regenerated raw/scalar outputs
src/figures.py          Diagnostic plots and a primary summary CSV
src/control_report.py   Tables for all control settings
tests/test_core.py      Autograd, finite-difference, and identity checks
requirements.txt        Pinned Python dependencies
```

This repository contains the experiment code and configuration. Raw experiment results, generated figures, manuscript files, and research-workflow tools are excluded. Running the commands below creates local `results/` and `figures/` directories, which Git ignores.

## Installation

Use Python 3.11. Run commands from the repository root.

```bash
git clone https://github.com/XAA-a/bupt-.git
cd bupt-
python -m venv .venv
```

Activate the environment in PowerShell with `.venv\Scripts\Activate.ps1`, or on Linux/macOS with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

PyTorch is used only for independent correctness tests, which explicitly use CPU float64. To use the CPU-only PyTorch distribution, install it before the other requirements.

```bash
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Quick correctness and sanity checks

```bash
python -m unittest discover -s tests -v
python -m src.run_suite --sanity
python -m src.analyze --sanity
```

The tests compare analytic gradients against PyTorch autograd and finite differences, verify exact count aggregation against sample-level losses, check reductions to standard DPO, and test local gradient predictions. Sanity execution uses two seeds in one primary scenario and writes separate sanity outputs.

## Run the full study

```bash
python -m src.run_suite
python -m src.analyze
python -m src.check_artifacts
python -m src.figures
python -m src.control_report
```

The frozen suite contains 4,860 primary runs, 6,360 control runs, and six deterministic training trajectories, stored in 567 method-batch NPZ files. Stochastic settings use twenty paired datasets. Primary runs use 512 comparisons, 2,000 full-batch updates, learning rate 0.01, and logging every twenty updates. The final iterate is used for primary comparisons. Repeated comparisons are aggregated by integer counts without changing the full-batch objective.

Existing completed batches are reused after configuration, data, feature, reference, seed, and trajectory checks. For an independent rerun, use a fresh clone or preserve and relocate existing generated outputs first. Do not use `--freeze` with the supplied manifest. It is intended only for creating a manifest when one does not already exist.

Analysis includes all recorded control settings. It uses paired bootstrap confidence intervals with 10,000 resamples and fixed bootstrap seed 20261215. A matched-KL comparison uses the first logged crossing and reports missing or overshot targets. Matched-KL comparisons can have incomplete paired coverage and unequal update counts.

Important generated outputs include `results/runs.csv`, `summary.csv`, `paired_effects.csv`, `matched_kl.csv`, `matched_kl_pairs.csv`, `counterfactual.csv`, `geometry.csv`, `completeness.json`, and `artifact_checks.json`. Plots are written as PDF and PNG files under `figures/`.

## Interpretation and limits

Preferred-action probability alone cannot determine reward consequences when comparisons leave other rewards unobserved. Identical policies can increase or decrease expected reward across reward worlds that agree on every observed comparison. Anchoring and shifting have setting-dependent trade-offs.

The gradient sign calculation and anchoring threshold are local diagnostics. They do not guarantee behavior across a full training trajectory. Full-rank feature matrices are scale matched, but their geometry can still change finite-step optimization. The low-capacity condition changes geometry as well as capacity. Numerical constrained-objective references are best-found solutions without global-optimality certification. This project does not propose a new algorithm or evaluate natural-language correctness.

## Background

- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [DPO-Positive and preferred-response likelihood decline](https://arxiv.org/abs/2402.13228)
- [Likelihood displacement in preference optimization](https://arxiv.org/abs/2410.08847)
- [DPO-Shift](https://arxiv.org/abs/2502.07599)
