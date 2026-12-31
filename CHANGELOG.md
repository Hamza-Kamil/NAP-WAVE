# Changelog

All releases are listed on the [GitHub Releases](https://github.com/Hamza-Kamil/NAP-WAVE/releases) page, and every
release stays installable, e.g. `pip install git+https://github.com/Hamza-Kamil/NAP-WAVE.git@v1.0.0`.

## v2.0.0

Data, reference and results follow NAP-WAVE-Operator. The truncated-kernel quadrature of the Green integral replaces
the midpoint rule of v1.0.0, the 2D examples carry their velocity model alone and generate the reference field at run
time at any frequency, and two optional features (spectral-filter preconditioning, SOAP) are added, both off by
default.

### Added

- **Truncated-kernel quadrature** of the Green integral, in 2D and 3D (`nap_wave/lippmann_schwinger.py`). The
  free-space Green's function is truncated beyond the grid diameter and its Fourier transform is used in closed form
  (Vico, Greengard & Ferrando, *J. Comput. Phys.* 323 (2016) 191-203). This removes the second-order error of the
  point-value quadrature with a regularized self-term and is spectrally accurate for smooth contrasts. On Simple
  Marmousi at 12 points per wavelength, the exact solution of the discrete Green-integral equation differs from the
  finite-difference reference by 0.57, 0.64, 0.70 and 1.71 % at 2, 4, 8 and 16 Hz, against 2.28, 3.80, 6.76 and
  12.53 % with the second-order quadrature. The padded FFT grid is larger: about 1.2x per axis in 2D (1.5x the FFT
  size) and 1.4x per axis in 3D (2.6x the FFT size and memory). In 3D, the exact Green-integral solution of the
  radial-gradient example differs from the analytic field by 0.71 %, against 1.62 % with the second-order quadrature.
- **Spectral-filter preconditioning** of the Green-integral loss, `training.use_precond = True` with
  `training.precond_B = "auto"` or a number (new module `nap_wave/precond.py`). The residual is weighted in Fourier
  space by `W(k) = sqrt(1 + B (1 - |k|^2/k0^2)^2)` for `|k| <= k0` (`W = 1` otherwise), both in the loss and in the
  least-squares coefficient solve. `"auto"` sets `B` once from the residual spectrum of the untrained network; the
  value is printed in the run banner and stored in the checkpoint and history.
- **SOAP optimizer** for the network parameters, `optimizer.trunk_optimizer = "soap"`, with
  `optimizer.soap_precond_every` (default 10) (new module `nap_wave/soap.py`). SOAP (Vyas et al., 2024) runs Adam in
  the eigenbasis of Shampoo's Kronecker factors for every weight matrix, and plain Adam for biases and wavenumbers,
  with the same learning-rate schedule and gradient clipping as Adam. `optimizer.trunk_optimizer` now accepts
  `"adam"` and `"soap"` (v1.0.0 accepted only `"adam"`).
- **`Examples/Simple_Marmousi`**: the smoothed Marmousi model (2.5 km x 2.5 km, 1.5-3.9 km/s) with one surface
  source at (1.0, 0.025) km, runnable at any frequency from its velocity model alone.
- Tests for the new options (`tests/test_options.py`).

### Changed

- **2D examples store only the velocity model**, `Examples/<case>/data.npy` (`x`, `z`, `v`). The first step of
  every run, at the configured frequency, interpolates the velocity onto the Green-integral grid, builds the tapered
  contrast, and generates the reference scattered field of the source with the optimal 9-point FD stencil and a PML
  on the GI grid refined twice, in the same tapered medium (new modules `nap_wave/geometry.py`,
  `nap_wave/fd_helmholtz.py`, `nap_wave/reference.py`). The validation grid is the interior of the GI grid
  (always; there is no stored reference in 2D).
- **Results layout**: `Results/<run_name>/metrics.csv` and `Results/<run_name>/ckpt/{checkpoint_<iteration>.pkl,
  config.json}` replace `Results/<run_name>_metrics.npy`, `<run_name>_checkpoint.pkl` and
  `<run_name>_checkpoint_iteration_<iteration>.pkl`. The run name starts with the frequency and GI grid,
  `f<frequency>_gi<nx>x<nz>_nb<N>_depth<D>_<stages>`, plus one suffix per non-default option (`_precond`, `_soap`),
  hence runs with different options never overwrite each other. `Trainer.load_checkpoint()` reloads the latest
  checkpoint. `Evaluation/plot_metrics.py` reads `metrics.csv`; `Evaluation/evaluate.py` writes into the run folder.
- **The truncated-kernel quadrature is the only quadrature** (2D and 3D); the midpoint rule and
  `training.quadrature` were removed. On Simple Marmousi at 4 Hz the exact discrete Green-integral solution is 13.2 %
  (midpoint) vs 1.35 % (truncated kernel) from FD at 6 points per wavelength, and the trained network reaches that
  discrete solution in both cases. Every example's `config.py` lists the training options with their defaults:
  `training.use_precond`, `training.precond_B`, `optimizer.trunk_optimizer` (`"adam"`, `"soap"`) and
  `optimizer.soap_precond_every`.
- **The examples ship the architecture and budget of v1.0.0**, so a v2.0.0 run differs from a v1.0.0 run by the
  quadrature alone. Every 2D example uses `N = 320` basis functions at depth 5, which is width 128, the 3D example
  uses `N = 192` at depth 3, `arch.hidden_max` is `None`, the optimizer is Adam, the spectral filter is off, and the
  quadrature grid of each benchmark is the one its results were produced on. The new options stay available and are
  meant to be turned on one at a time, where a larger basis or a different optimizer would otherwise hide what the
  quadrature contributes.
- **Points per wavelength on every axis.** `problem.ppw_x` / `ppw_z` in 2D, and `ppw_x` / `ppw_y` / `ppw_z` in 3D,
  set the Green-integral grid one direction at a time, while `problem.ppw` still sets every axis at once. The 3D example
  now takes its grid from the points per wavelength as the 2D ones do, where `gi_nx` / `gi_ny` / `gi_nz` stay accepted,
  hence the same config follows the frequency in 3D as well. Every example ships in the per-direction form.
- **`problem.ppw`** (2D): points per background wavelength, the same in x and z as in NAP-WAVE-Operator, which fixes
  the GI grid, `gi_nx = ceil(L_x ppw / wavelength) + 2 x_damp` (same in z); `ppw_x` / `ppw_z` give different values per
  direction, and `gi_nx` / `gi_nz` are still accepted. The 3D example keeps `gi_nx/ny/nz`.
- **All 2D examples use one `problem.ppw`** (square cells): cylinder 28, Marmousi 18, Otway 20.64, Overthrust
  15.995, Simple Marmousi 12; `problem.factor` is no longer set. Errors are measured against the run-time FD
  reference, hence they differ from the v1.0.0 numbers of Marmousi, Otway and Overthrust, whose stored references came
  from another setup (Overthrust's needed `factor = 3.91`), and of the fluid cylinder (analytic field; the FD
  reference of the gridded disk is within about 3 % of it).
- **FD reference on rectangular cells**: the 9-point stencil is a Laplacian only on square cells, hence on a
  rectangular GI grid the reference is now solved on a square grid of spacing `min(dx, dz)` and interpolated (cubic)
  onto the GI nodes. Square grids are unchanged.
- **`arch.hidden_max`**, from NAP-WAVE-Operator: hidden layers of `hidden_max` neurons with a head per layer
  producing the `width // 2` complex amplitudes, hence the basis stays as large with far fewer parameters (default
  `None`: unchanged network). Run name gets `_hmax<H>`.
- **Training log** in the NAP-WAVE-Operator style: one timestamped table per logged iteration (`Iter`, `Time` in
  ms per iteration, depth, loss, l2_error), and the run banner shows the frequency, points per wavelength, GI
  grid and the run folder.
- **Biases are drawn uniformly in (-pi, pi)** in every dense layer and head of the plane-wave basis network (was
  zero). With zero biases and centred coordinates every sine neuron, hence every envelope, is odd in x, which cripples
  the initial basis. On the one-step test (one basis block, N = 500 / 1000 at 2 / 4 Hz, LS damping 1e-6), the error of
  the initial basis drops from 20-44 % to the value one step reaches (Simple Marmousi 2 Hz, H = 8: 20.25 % -> 0.78 %).
- **Cell-averaged background field at the source** (`compute_u0(..., cell=...)`): on the Green-integral grid (2D
  and 3D), U0 at the node whose cell contains the source is the average of U0 over that cell instead of its point
  value. U0 is singular at the source, hence the point value made the right-hand side K[U0] depend on how close the
  source is to a node (unbounded for a source on a node). Overthrust 2 Hz, one LS solve on the initial basis
  (N = 1000, H = 8): a source on a node went from 21-29 % to 0.8-1.0 % error, 0.02 cells off a node from 3.5-4.6 % to
  0.9-1.0 %, half a cell off (unchanged before) 0.8-1.0 %. The validation points keep point values.
- **Iteration i is logged and saved after its least-squares solve and before its theta step**: the logged state is
  theta after i steps with its own coefficients, and checkpoint_0 is the initial basis. `stage_iterations` now gives
  the number of steps (previously the loop took one step more and logged theta_{i+1} with the coefficients of
  theta_i). The logged loss is evaluated at that state (`Trainer.loss_value`).
- **`arch.num_basis_functions`** (the basis size N) replaces `arch.width`, as in NAP-WAVE-Operator: the width
  `2N / depth` is computed, with the depth the number of entries of `training.stage_iterations`; an explicit
  `arch.width` that disagrees is an error. Run names carry `_nb<N>` instead of `_width<W>`.
- **Examples**: one layer, one step (`stage_iterations = [1]`), `print_every = save_every = 1`, `keep_chpts = 2`
  (checkpoints 0 and 1), a head of width `hidden_max = 8`, and `num_basis_functions` from 6 basis functions per background wavelength in each direction
  at the example's frequency (cylinder 3,500, Simple Marmousi 6,500, Marmousi 9,600, Overthrust 22,100, Otway 25,400,
  3D 4,100).

### Removed

- **The midpoint-rule quadrature** and the `training.quadrature` option: the truncated kernel is always used. A
  config that still sets it is reported as a removed option.
- **The stored 2D validation files** `Examples/<case>/data/data_<case>_validation.npz`, replaced by the velocity
  model `data.npy` and the run-time FD reference. The 3D example keeps its stored `.npz`.

## v1.0.0

First public release (originally tagged `v0.0.1`): the NAP-Wave neural adaptive plane-wave solver with the
Green-integral (Lippmann-Schwinger) loss, least-squares coefficient solves, adaptive-depth training, and the
Fluid-cylinder, 3D radial-gradient, Marmousi, Overthrust and Otway examples.
