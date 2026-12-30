<p align="center">
  <img src="assets/figures/logo.png" alt="NAP-Wave logo" width="600">
</p>

<h1 align="center">NAP-Wave</h1>
<p align="center">A <b>N</b>eural <b>A</b>daptive <b>P</b>lane-<b>Wave</b> Architecture for High-Frequency Helmholtz Problems</p>

<p align="center">
Hamza Kamil<sup>1,*</sup> &nbsp;·&nbsp; Mohammad Mahdi Abedi<sup>2</sup> &nbsp;·&nbsp; David Pardo<sup>2,1,3</sup>
</p>
<p align="center">
<sup>1</sup> Basque Center for Applied Mathematics (BCAM), Bilbao, Spain<br>
<sup>2</sup> University of the Basque Country (UPV/EHU), Leioa, Spain<br>
<sup>3</sup> Ikerbasque: Basque Foundation for Science, Bilbao, Spain
</p>
<p align="center">
<a href="mailto:hkamil@bcamath.org">hkamil@bcamath.org</a> ·
<a href="mailto:mohammadmahdi.abedi@ehu.eus">mohammadmahdi.abedi@ehu.eus</a> ·
<a href="mailto:david.pardo@ehu.eus">david.pardo@ehu.eus</a>
</p>

<p align="center">
  <img alt="CI" src="https://github.com/Hamza-Kamil/NAP-WAVE/actions/workflows/ci.yml/badge.svg">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-blue.svg">
  <img alt="JAX" src="https://img.shields.io/badge/JAX-0.9.1-orange.svg">
  <img alt="Status" src="https://img.shields.io/badge/status-under%20review-yellow.svg">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green.svg">
  <a href="https://zenodo.org/records/22237128"><img alt="DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22085651-blue.svg"></a>
</p>

<p align="center">
<i>Paper not yet published. Details below will be updated once available.</i>
</p>

---

### Contents

- [Overview](#overview)
- [What's new in v2.0.0](#whats-new-in-v200)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Config guideline](CONFIG_GUIDELINE.md)
- [How it works](#how-it-works)
- [Using your own velocity model](#using-your-own-velocity-model)
- [Data & checkpoints](#data--checkpoints)
- [Results](#results)
- [Evaluation and plotting](#evaluation-and-plotting)
- [Repository structure](#repository-structure)
- [Contributing](CONTRIBUTING.md)
- [Citation](#citation)
- [License](#license)
- [Release info](#release-info)

---

## Overview

NAP-Wave is a JAX-based physics-informed neural solver for acoustic wave propagation in heterogeneous media. It represents the scattered wavefield with a neural plane-wave basis and combines it with:

- **A Green's-integral (Lippmann-Schwinger) physics loss**, so training does not require labeled wavefield data.
- **Least-squares coefficient solves**, where the linear combination coefficients of the basis are solved in closed form via ridge-regularized least squares at every step, while the nonlinear network parameters are trained by Adam (or, optionally, SOAP).
- **Adaptive-depth training**, where the network always starts shallow (1 layer) and grows layer-by-layer up to the target depth over a prescribed schedule of per-stage iteration counts.

The codebase includes full training pipelines, checkpointing, evaluation, and plotting utilities, exercised on synthetic 2D/3D and geophysical real velocity models (e.g. Simple Marmousi, Marmousi, Overthrust, Otway).

## What's new in v2.0.0

The Green integral always uses the truncated-kernel quadrature of Vico, Greengard & Ferrando (2016): the free-space Green's function is truncated beyond the grid diameter and its Fourier transform is used in closed form, which removes the h² error of the midpoint rule of v1.0.0 (removed). Two optional features are switched on from `config.py`, both off by default; see [CHANGELOG.md](CHANGELOG.md) and [CONFIG_GUIDELINE.md](CONFIG_GUIDELINE.md).

### Changes and gains

| Change | Gain (measured) |
|---|---|
| **Truncated-kernel quadrature** replaces the midpoint rule, and is the only quadrature | The error floor of the discrete Green-integral equation on Simple Marmousi at 12 points per wavelength drops to 0.57 / 0.64 / 0.70 / 1.71 % at 2 / 4 / 8 / 16 Hz, from 2.28 / 3.80 / 6.76 / 12.53 % — a factor of 4 to 10. In 3D the radial-gradient example reaches 0.71 % against the analytic field, from 1.62 %. Cost: the padded FFT grid grows by about 1.2x per axis in 2D (1.5x the FFT size) and 1.4x per axis in 3D (2.6x the FFT size and memory). |
| **Biases drawn uniformly in (-pi, pi)** instead of zero | With zero biases and centred coordinates every envelope is odd in x, which cripples the initial basis. The error of the initial basis falls from 20-44 % to the value one step reaches (Simple Marmousi 2 Hz, `hidden_max = 8`: 20.25 % -> 0.78 %). |
| **Cell-averaged background field at the source node** | U0 is singular at the source, hence its point value made the right-hand side depend on the source's distance to a node. Overthrust 2 Hz, one least-squares solve: a source sitting on a node improves from 21-29 % to 0.8-1.0 %, and 0.02 cells off a node from 3.5-4.6 % to 0.9-1.0 %. |
| **2D examples carry the velocity model alone**, with the finite-difference reference generated at run time | One file per example (120 KB to 2.3 MB) runs at any frequency, in place of four stored reference archives totalling 9.7 MB, each fixed to one setup. |
| **`arch.num_basis_functions` with `arch.hidden_max`** | The basis size N is set independently of the depth, and a head per hidden layer keeps the basis as large with far fewer parameters. |
| **`problem.ppw`** sets the grid | Points per background wavelength fixes the Green-integral grid directly, which makes the resolution of a run explicit instead of implied by a node count. |
| **Spectral-filter preconditioning** (`training.use_precond`, off by default) | Conditions the Green-integral loss in Fourier space; `"auto"` fixes the strength B once from the residual spectrum of the untrained network. |
| **SOAP trunk optimizer** (`optimizer.trunk_optimizer`, off by default) | Adam run in the eigenbasis of Shampoo's Kronecker factors, at about Adam's per-iteration cost. |
| **`Results/<run_name>/metrics.csv` and `ckpt/`** | One folder per run, with the frequency, grid, basis size and every non-default option in the folder name, hence runs never overwrite each other. |

### Options

| Option | Values (default first) | What it does |
|---|---|---|
| `training.use_precond`, `training.precond_B` | `False`; `"auto"` or a number | Spectral-filter preconditioning of the Green-integral loss: the residual is weighted in Fourier space by `W(k) = sqrt(1 + B (1 - \|k\|^2/k0^2)^2)` for `\|k\| <= k0`, in the loss and in the least-squares solve. `"auto"` sets `B` once from the residual spectrum at `u_s = 0` (the Born field): `B = sum_disc L / sum_disc P L` over `\|k\| <= k0`, `P = (1 - \|k\|^2/k0^2)^2` (spectral-filter paper, eq. 28). |
| `optimizer.trunk_optimizer` | `"adam"`, `"soap"` | Optimizer of the network parameters. `"soap"` is SOAP (Vyas et al., 2024): Adam run in the eigenbasis of Shampoo's preconditioner for every weight matrix, at about the cost of Adam per iteration. |

A new example, **`Examples/Simple_Marmousi`** (the smoothed Marmousi model of PINNup), runs at any frequency: like every 2D example it ships only its velocity model, and its reference field is generated at run time. Runs with a non-default option get a suffix in their run name (`_precond`, `_soap`), hence they never overwrite a baseline run.

## Installation

To install the `nap_wave` library in editable mode along with its dependencies, run

```bash
pip install -e .
```

**GPU note:** To run on GPU, you will need to install the CUDA-specific JAX packages. Use `pip install -e ".[cuda]"`, `pip install "jax[cuda12]"`, or the appropriate JAX CUDA extra for your platform to enable GPU support.

## Quickstart

We make available all the example studies from our paper. To get started, go into any folder under `Examples/`; each case has a `config.py` that lets you set the problem parameters, and a `main.py` to run it.

Do this:

```bash
cd Examples/Marmousi
python main.py
```

In any config file (see any `Examples/*/config.py` for concrete values), you will have the following sections that you can edit:

- `problem`: domain size, background velocity, source location, frequency.
- `arch`: `num_basis_functions` (the basis size N) and `hidden_max` (hidden width H of the head network); the depth is the number of entries of `training.stage_iterations`, and the width `2N / depth` is computed.
- `training`: includes the adaptive-depth per-stage iteration schedule (`training.stage_iterations`, one entry per layer, whose length sets the depth and whose sum is the total iteration budget), plus logging/checkpoint cadence (`print_every`, `save_every`, `keep_chpts`, ...), and the spectral-filter options (`use_precond`, `precond_B`).
- `optimizer`: learning rate and its decay, and the trunk optimizer (`trunk_optimizer = "adam"` or `"soap"`).
- `least_squares`: the ridge-regularization decay schedule for the (always-least-squares) coefficient solve — `ls_reg_start` and `ls_reg_end` (regularization decays exponentially between them over training).

In `main.py`, we build the problem from the config, construct a `Trainer`, and call `trainer.fit_evaluate()`. Training writes, as in NAP-WAVE-Operator, one folder per run, `Results/<run_name>/`, with `metrics.csv` (iteration, wall time, ms per iteration, depth, learning rate, GI loss, relative L2 error in %) and `ckpt/` (`checkpoint_<iteration>.pkl`, pruned to the last `keep_chpts`, and the run's `config.json`). The run name is `f<frequency>_gi<nx>x<nz>_nb<N>_depth<D>_<stages>` plus the option suffixes, and ends with `_seed<seed>`.

See **[CONFIG_GUIDELINE.md](CONFIG_GUIDELINE.md)** for every config entry across all sections — type, required/optional, default, and the exact rule or choices it must satisfy. A bad config (wrong type, wrong sign, unrecognized choice, a mismatched schedule length, ...) is caught there and reported all at once, before any problem/model building starts.

## How it works

### Training loop

Each outer iteration evaluates the current network's basis functions on a quadrature grid, applies the discretized Green's operator via FFT, and forms the linear system `B`. The **linear coefficients `c`** are solved in closed form (inner problem, ridge-regularized least squares via Cholesky factorization on the normal equations) at every step, while the **nonlinear network parameters `θ`** are updated by a single Adam step on the *reduced* loss.

<p align="center">
  <img src="assets/figures/general_workflow.png" alt="NAP-Wave reduced training workflow: outer Adam update on theta, inner least-squares solve for c" width="850">
</p>

> **Warning — always use `float64`.** `problem.precision` must always be set to `"float64"` (with `jax.config.update("jax_enable_x64", True)` set before importing JAX/trainer, as in every `Examples/*/main.py`). The Cholesky solve on the ridge-regularized normal equations `(B^*B + mu I)c = B^*f` is ill-conditioned enough that `float32` is not numerically stable and degrades accuracy. Even though `float64` costs meaningfully more compute (roughly 2x slower on the LS solve alone) than `float32`. Do not switch to `float32` to speed up training; the least-squares coefficient solve needs the extra precision to stay stable and accurate.

### Adaptive-depth schedule

Rather than training a deep network from scratch, NAP-Wave always grows the network one layer at a time. At stage `ℓ`, only the newest layer is freshly initialized; all previously trained layers are warm-started from the previous stage. Each stage trains for a prescribed number of steps before the network grows again, up to the target depth `L`.

<p align="center">
  <img src="assets/figures/adaptive_depth_schedule.png" alt="Adaptive depth progressive growing schedule across training stages" width="900">
</p>

## Using your own velocity model

To train on a new velocity model, you need:

1. **A velocity model** `<base_path>/data.npy` (2D): a dict with `x` [nx0] and `z` [nz0] (physical node positions of a regular grid) and `v` [nz0, nx0], saved with `np.save(path, {"x": x, "z": z, "v": v})`. Nothing else is stored: at the start of every run, the velocity is interpolated onto the Green-integral grid, tapered into the contrast `delta_m`, and the reference scattered field of `problem.source` at `problem.frequency` is generated with the optimal 9-point finite-difference stencil and a PML on the GI grid refined twice (`nap_wave/reference.py`, `nap_wave/fd_helmholtz.py`), in the same tapered medium; it is used only for the relative L2 metric. The 3D example still reads a stored `data/data_<name>_validation.npz` (`xyz_ref`, `v_ref`, `U_ref`).
2. **A `config.py`** for the new case, adapted from an existing example, with `problem.domain`, `problem.v0` (background velocity), `problem.source`, and the grid resolution `problem.ppw_x` / `problem.ppw_z` (points per background wavelength in x and z) set for your model, plus `arch.num_basis_functions`, `arch.hidden_max`, a `training.stage_iterations` schedule (one entry per layer; its length sets the depth), and `least_squares.ls_reg_start`/`ls_reg_end`.
3. **A `main.py`** that mirrors an existing example's entry point (build the problem, construct the `Trainer`, call `fit_evaluate()`).

The easiest path is to copy an existing `Examples/*` folder, point the data loading at your new file, and adjust the domain/source/frequency parameters in `config.py`.

## Data & checkpoints

Each 2D example ships only its velocity model (`data.npy`); the reference field is generated at run time for any frequency, so every case under `Examples/` is runnable out of the box. The 3D example ships its validation data (`data/*.npz`).

The **trained checkpoints** (`Results/checkpoint.pkl`) and **raw prediction plots** for all five examples (`Fluid_cylinder_scattering`, `Radial_velocity_gradient_3D`, `Marmousi`, `Overthrust`, `Otway`) are hosted separately on Zenodo, to keep the codebase lightweight:

**[NAP-Wave: Validation data and saved checkpoints — Zenodo](https://zenodo.org/records/22237128)** (DOI: `10.5281/zenodo.22237128`)

The record's files are currently restricted while the paper is under review — request access via the Zenodo page above. Once accessible, download the archive and place each example's `checkpoint.pkl` into that example's `Results/` folder to reproduce the metrics and figures in the [Results](#results) table below without retraining.

## Results

Metrics below were produced with **v1.0.0**, each computed from that example's checkpoint via `Evaluation/evaluate.py`, and match each run's own training-history values. GI loss is the final Green's-integral residual reached at the checkpoint's iteration; rel. L2 is the relative L2 error against the reference/exact field on that example's validation grid.

> **The v2.0.0 reruns are pending.** In v2.0.0 the 2D errors are measured against the finite-difference reference generated at run time, not against the stored references of v1.0.0, hence the Marmousi, Overthrust and Otway numbers below will change. The table is kept as the v1.0.0 record until those runs are repeated.

| Model | Iteration | GI loss | Rel. L2 error |
|---|---|---|---|
| Fluid-cylinder scattering | 20,000 | 2.36e-09 | 0.99% |
| 3D radial velocity gradient | 52,100 | 4.09e-08 | 1.59% |
| Marmousi | 26,100 | 9.95e-09 | 5.11% |
| Overthrust | 100,000 | 5.79e-08 | 8.94% |
| Otway | 219,000 | 6.97e-09 | 9.73% |

Reference vs. predicted scattered field:

<p align="center">
  <b>Fluid-cylinder scattering</b><br><br>
  <img src="assets/figures/exact2d_real_only.png" alt="Fluid-cylinder scattering: reference vs predicted scattered field, real part" width="90%">
</p>

<p align="center">
  <b>3D radial velocity gradient</b><br><br>
  <img src="assets/figures/3d_real_only.png" alt="3D radial velocity gradient: exact vs predicted field on the domain box faces, real part" width="90%">
</p>

<p align="center">
  <b>Marmousi velocity model</b><br><br>
  <img src="assets/figures/marmousi_real_only.png" alt="Marmousi: reference vs predicted scattered field, real part" width="90%">
</p>

<p align="center">
  <b>Overthrust velocity model</b><br><br>
  <img src="assets/figures/overthrust_real_only.png" alt="Overthrust: reference vs predicted scattered field, real part" width="90%">
</p>

<p align="center">
  <b>Otway velocity model</b><br><br>
  <img src="assets/figures/otway_real_only.png" alt="Otway: reference vs predicted scattered field, real part" width="90%">
</p>

## Evaluation and plotting

- `Evaluation/plot_metrics.py` — plots loss and relative-L2 error curves from a metrics file, with moving-average smoothing to reduce the noise.
- `Evaluation/evaluate.py` — rebuilds the problem and model from a saved checkpoint and computes predictions.

## Repository structure

```
nap_wave/                  Core library
  archs.py                  PlaneWaveBasisNet
  trainer.py                Trainer: Adaptive-depth training loop, checkpointing
  loss.py                    Green's-integral loss, trunk optimizer (Adam / SOAP), and learning-rate schedule
  least_squares.py          Closed-form ridge least-squares coefficient solves
  lippmann_schwinger.py      Green's function / FFT convolution utilities, truncated-kernel quadrature
  precond.py                 Spectral-filter preconditioning of the Green-integral loss
  soap.py                    SOAP optimizer (Optax transformation)
  problem_setup.py          Problem setup: velocity model -> contrast, FD reference, background field, dtypes/precision
  geometry.py                Green-integral grid, nondimensionalization, tapered contrast from the velocity
  reference.py, fd_helmholtz.py  Run-time reference field: 9-point FD stencil with PML
  utils.py                   Generic helpers: precision casting, dtype lookup, PyTree/pickle I/O

Examples/                  Per-case study folders, each with its own config.py + main.py
  Fluid_cylinder_scattering/    2D problem with a known analytic solution
  Radial_velocity_gradient_3D/  3D problem with a known analytic solution
  Simple_Marmousi/           2D smoothed Marmousi model (any frequency, FD reference at run time)
  Marmousi/                  2D Marmousi velocity model
  Overthrust/                2D Overthrust velocity model
  Otway/                     2D Otway velocity model

Evaluation/                 Generic evaluation/plotting utilities
  evaluate.py                Rebuild a model from a checkpoint and compute predictions
  plot_metrics.py            Training-curve plots (GI loss, rel-L2)

assets/                    Logo, method figures, and other static assets
  figures/                   Method diagrams and example result figures used in this README
pyproject.toml             Package metadata and dependencies (pip install -e .)
```

## Contributing

Interested in extending NAP-Wave (multi-GPU, multi-frequency/multi-source, operator learning, ...)? See **[CONTRIBUTING.md](CONTRIBUTING.md)** for known limitations, potential improvements, and how to submit a pull request.

## Citation

A full citation of the paper entry will be added here once it is published.

```
@article{kamil_napwave,
  title   = {NAP-Wave: A Neural Adaptive Plane-Wave Architecture for High-Frequency Helmholtz Problems},
  author  = {Kamil, Hamza and Abedi, Mohammad Mahdi and Pardo, David},
  journal = {TBD},
  year    = {TBD}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Release info

- **Developer:** Hamza Kamil
- **Version:** 2.0.0 (velocity model only with a run-time FD reference, points per wavelength, truncated-kernel quadrature only, hidden-width cap, NAP-WAVE-Operator results layout and log; see [CHANGELOG.md](CHANGELOG.md))
- **First release date:** 01-09-2026 (v1.0.0)
- **Previous versions:** every release is kept on the [Releases](https://github.com/Hamza-Kamil/NAP-WAVE/releases) page, e.g. `pip install git+https://github.com/Hamza-Kamil/NAP-WAVE.git@v1.0.0`
- **JAX version:** 0.9.1 (see `pyproject.toml`)
