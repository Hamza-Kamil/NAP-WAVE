# Config guideline

Every entry a `config.py` (see any `Examples/*/config.py`) can set, grouped by
section, with its type, whether it's required, its default if optional, and
the rule/choices it must satisfy.

All of this is enforced automatically by `nap_wave.utils.validate_config`,
which runs first -- before any problem/model building starts -- inside
`build_gi_problem`, `build_gi_problem_3d`, and `Trainer.__init__`. A config
with several mistakes gets one error listing every one of them, not just the
first, e.g.:

```
Invalid config -- 3 problem(s) found before any problem/model building started:
  - config['arch.num_basis_functions']: must be an integer, got '64' (str). E.g. 64, not '64' or 64.0.
  - config['optimizer.lr']: must be strictly positive, got -0.001.
  - config['arch.depth']: is set by training.stage_iterations (2 stages, one layer each); remove arch.depth (got 5).
```

Dimensionality (2D vs 3D) is not a config flag -- it's inferred from
`len(problem.domain)` (4 entries -> 2D, 6 entries -> 3D), and it's *also*
determined externally by which loader `main.py` calls
(`build_gi_problem` for 2D, `build_gi_problem_3d` for 3D). These must agree:
use the 2D loader with a 4-entry domain, the 3D loader with a 6-entry domain.

---

## `problem`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `frequency` | number | yes | -- | Hz, must be `> 0`. |
| `v0` | number | yes | -- | Background velocity, must be `> 0`. |
| `domain` | tuple/list of numbers | yes | -- | 2D: `(x_min, x_max, z_min, z_max)`, 4 entries. 3D: `(x0, x1, y0, y1, z0, z1)`, 6 entries. Every `min < max` pair. |
| `source` | tuple/list of numbers | yes | -- | 2D: `(sx, sz)`, 2 entries. 3D: `(sx, sy, sz)`, 3 entries -- must match `domain`'s dimensionality. |
| `factor` | number | no | `1.0` | Amplitude scale on the background field `U0`; any real number. The run-time FD reference is scaled by the same factor, so the relative L2 error does not depend on it. |
| `precision` | string | no | `"float64"` | One of `float32`, `float64`, `32`, `64`, `single`, `double`, `fp32`, `fp64` (case-insensitive), same default for 2D and 3D. **Always use `float64`** -- see the README's "How it works" warning; the ridge-regularized LS solve is not stable in `float32`. |
| `seed` | int | no | `1999` | Non-negative; JAX PRNG seed. |
| `verbosity` | int | no | `1` | `0..3` (nothing above `3` has any additional effect). `0` = quiet, `1` = per-iteration log lines + start/finish banners, `2` = also checkpoint save/prune messages, LS column-batch info in the per-iteration line, and the one-time `print_every=0`/`save_every=0`/`keep_chpts=0` notices (see `training` below), `3` = also adaptive-depth growth messages. |
| `name` / `velocity_model` | string | no | `"Marmousi"` | Must be a non-empty string, e.g. `"Marmousi"` not `Marmousi` or `1`. Used in log messages and, in 3D only, to locate `data/data_<name>_validation[_<freq>Hz].npz` (2D examples read `data.npy`). A non-string value (e.g. `problem.name = 1`) is now caught here with a clear message, instead of surfacing later as a confusing `FileNotFoundError: ... data_1_validation.npz`. |
| `base_path` | string/path | no | auto-inferred | Must be a non-empty string if set. Root folder containing `data.npy` (2D) or `data/` (3D), and where `Results/<run_name>/` is written; auto-detected by walking the call stack to the caller's directory if not set. |
| `ppw` | number | one grid option | -- | `> 0`. Points per background wavelength `v0 / frequency`, the same on every axis, as in NAP-WAVE-Operator, giving square cells up to rounding, which is what the FD reference stencil is built for. Fixes `gi_nx`, `gi_nz` and in 3D `gi_ny` as below. Run name gets `_ppw<ppw>`. |
| `ppw_x`, `ppw_z`, `ppw_y` (3D) | number | one grid option | -- | Instead of `ppw`, one value per direction, which gives rectangular cells, where the FD reference is then solved on a square grid and interpolated. Points per background wavelength `v0 / frequency` along each axis, each `> 0`. A 2D problem takes `ppw_x` and `ppw_z`, a 3D problem takes `ppw_x`, `ppw_y` and `ppw_z`, and all of them must be set together. They fix the Green-integral grid, `gi_nx = ceil((x_max - x_min) ppw_x / wavelength) + 2 x_damp`, and the same on every other axis. The grid then follows the frequency, hence the same config works at any frequency. Run name gets `_ppw<ppw_x>x<ppw_z>`, and in 3D `_ppw<ppw_x>x<ppw_y>x<ppw_z>`. |
| `gi_nx`, `gi_nz` (2D) | int | one grid option (2D) | -- | Green-integral grid resolution, each `> 0`, when no points per wavelength are set (setting more than one grid option is an error). Run name gets `_gi<nx>x<nz>`. |
| `gi_nx`, `gi_ny`, `gi_nz` (3D) | int | yes (3D) | -- | Green-integral grid resolution per axis; each `> 0`. |
| `gi_damp` | tuple/list of ints | no | `(10, 10)` 2D / `w_damp` on all axes 3D | Absorbing-border width in grid cells. 2D: `(z_damp, x_damp)`, 2 entries. 3D: `(z_damp, y_damp, x_damp)`, 3 entries. Every entry `>= 0`, and small enough to leave a non-empty interior grid (checked when the GI grid is built). |
| `w_damp` (3D) | int | no | `20` | Fallback border width applied to all 3 axes when `gi_damp` isn't set; `>= 0`. |
| `k_low_quantile`, `k_high_quantile` | number | no | `0.05` / `0.95` | Each in `[0, 1]`; `k_low_quantile < k_high_quantile`. Quantile filter on the local-wavenumber field `omega/c(x)` before sampling `k_init`. |

## `arch`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `num_basis_functions` | int | yes | -- | `> 0`. Total basis size N (complex plane-wave basis functions). The width, `2N / depth` amplitude neurons per layer, is computed from it (N not a multiple of the depth is rounded up to the next multiple); `arch.width` is not set by hand, and a checkpoint's config carries the computed value. Run name gets `_nb<N>`. |
| `depth` | int | computed | -- | Not set by hand: the final depth is the number of entries of `training.stage_iterations` (training grows from 1 layer, one layer per stage). An explicit value must equal that number. |
| `hidden_max` | int / `None` | no | `None` | `> 0`. Cap on the hidden width (as in NAP-WAVE-Operator). `None` (or `>= width`): the hidden neurons are the amplitudes, `width // 2` complex basis functions per layer (v1.0.0). Otherwise every hidden layer has `hidden_max` neurons and a head per layer, `a = sin(P h + c)` in `R^width`, gives the same `width // 2` basis functions: the hidden-to-hidden weights shrink from `width^2` to `hidden_max^2`, so wide bases cost far fewer parameters. The examples use `8`: on the one-step test it beats no head and `H = 2, 4`. Biases of every layer and head are drawn uniformly in `(-pi, pi)`. Run name gets `_hmax<H>`. |
| `k_min_clip` | number | no | `0.25` | `> 0`. Floor added to `softplus(raw_k)` so every wavenumber stays bounded away from 0. |

Plane-wave wavenumbers are always trained -- there is no `trainable_k` option.

## `training`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `stage_iterations` | list of ints | yes | -- | Every entry `> 0`. One entry per layer: its length sets `arch.depth`, and entry `l` is the number of iterations at depth `l`. Iteration `i` is logged after its least-squares solve and before its theta step, so `[1]` logs (and with `save_every = 1` saves) iteration 0, the initial basis, and iteration 1, after one step. Sum is the total training-iteration budget (`training.iterations` is not used for this; the schedule is). This is the adaptive-depth growth schedule -- there is no separate `adaptive` section. |
| `batch_size` | int | no | `problem.n_data` | `> 0` if set. |
| `print_every` | int | no | `100` | `>= 0`. Cadence for both the per-iteration console log line and metrics-history logging. `0` disables it (still prints/logs on the final iteration). If `verbosity > 1`, a one-time notice is printed at startup confirming `print_every=0` was intentional. |
| `save_every` | int | no | `1000` | `>= 0`. `0` disables periodic checkpoint saving (still saves on the final iteration, or on any iteration listed in `save_at_iterations`). If `verbosity > 1`, a one-time notice is printed at startup confirming `save_every=0` was intentional. |
| `save_at_iterations` | list of ints | no | `[]` | Every entry `>= 0`. Extra specific iterations to force-save a checkpoint at, regardless of `save_every`. |
| `time_iterations` | bool | no | `False` | Accepted for older configs; no effect. The time per iteration (mean since the previous logged row, excluding the first step after each compile) is always printed in the iteration table and written to `metrics.csv`. |
| `max_train_minutes` | number or `None`/`""` | no | `""` (disabled) | `> 0` if set to a number. Training stops early once this many minutes have elapsed, even mid-schedule. |
| `keep_chpts` | int or `None` | no | `None` | `>= 0`, or `None`. `keep_chpts=m` keeps only the last `m` iteration checkpoints on disk (older ones deleted as new ones are saved). `keep_chpts=0` disables the periodic checkpoints (the final `ckpt/checkpoint_<iteration>.pkl` is always written); `keep_chpts=None` saves every checkpoint (no pruning). |
| `use_precond` | bool | no | `False` | New in v2.0.0. Spectral-filter preconditioning of the Green-integral loss: the residual is weighted in Fourier space by `W(k) = sqrt(1 + B (1 - \|k\|^2/k0^2)^2)` for `\|k\| <= k0` (`W = 1` otherwise), in the loss and in the LS solve. Run name gets `_precond`. |
| `precond_B` | number or `"auto"` | no | `"auto"` | `> 0`, or `"auto"`. Filter strength `B` (used only with `use_precond = True`). `"auto"`: balancing value of the spectral-filter paper (eq. 28), computed once at initialization from the power spectrum `L` of the residual at `u_s = 0` (the Born field, `-f`): `B = sum_disc L / sum_disc P L`, `P = (1 - |k|^2/k0^2)^2`, disc `|k| <= k0`; printed in the run banner and stored in the checkpoint and history. |

## `optimizer`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `lr` | number | no | `1e-3` | `> 0`. Initial learning rate for the trunk parameters `theta` (the linear coefficients `c` are always solved by least squares, never by this optimizer). `lr` always follows an exponential-decay schedule -- there is no constant-LR option. |
| `decay_steps` | int | no | `1000` | `> 0`. Transition-steps parameter of the exponential decay. |
| `decay_rate` | number | no | `0.9` | `0 < decay_rate <= 1`. Decay factor per `decay_steps`. |
| `trunk_optimizer` | string | no | `"adam"` | `"adam"` or `"soap"` (new in v2.0.0). Optimizer of the trunk parameters `theta`. `"soap"`: SOAP (Vyas et al., 2024) -- Adam run in the eigenbasis of Shampoo's Kronecker factors for every weight matrix (plain Adam for biases and wavenumbers), betas `(0.95, 0.95)`, with the same learning-rate schedule and gradient clipping. Run name gets `_soap`. |
| `soap_precond_every` | int | no | `10` | `> 0`. SOAP only: iterations between refreshes of the eigenvectors. |

The Green integral always uses the truncated-kernel quadrature (the midpoint rule of v1.0.0 was removed; a leftover `training.quadrature = "truncated_kernel"` is accepted, `"midpoint"` is an error). Every example's `config.py` lists these options with their defaults.

## `least_squares`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `ls_reg_start` | number | no | `1e-3` | `> 0`. Ridge regularization `mu` at iteration 0, in `(B^*B + mu I)c = B^*f`. |
| `ls_reg_end` | number | no | `1e-6` | `> 0`. Ridge regularization `mu` at the final iteration; decays exponentially from `ls_reg_start` to `ls_reg_end` over training. |
