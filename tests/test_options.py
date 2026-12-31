"""
Tests for the training options: training.use_precond / precond_B,
optimizer.trunk_optimizer and problem.ppw
(the Green integral always uses the truncated-kernel quadrature).

- The closed-form transforms of the truncated 2D and 3D Green's functions match
  direct numerical integration.
- A short training run completes without NaN for every option (same tiny setup
  as test_smoke.py).
- Setting the defaults explicitly gives exactly the same training as leaving
  them out (the v1.0.0 behaviour).
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.special as sp
from scipy.integrate import quad

import jax
jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "Examples" / "Fluid_cylinder_scattering"


def _load_example_config():
    """Import Examples/Fluid_cylinder_scattering/config.py the same way main.py does."""
    sys.path.insert(0, str(EXAMPLE_DIR))
    try:
        from config import get_config  # noqa: PLC0415 (deliberately late import)
    finally:
        sys.path.remove(str(EXAMPLE_DIR))
    return get_config()


def _tiny_run(tmp_path, **options):
    """Short training run on a small grid; options = {"section.key": value}."""
    from nap_wave.problem_setup import build_gi_problem
    from nap_wave.trainer import Trainer

    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLE_DIR / "data.npy", tmp_path / "data.npy")
    cfg = _load_example_config()
    cfg.problem.base_path = str(tmp_path)
    cfg.problem.verbosity = 0
    cfg.problem.ppw_x = cfg.problem.ppw_z = 2.0   # 40 x 32 GI grid
    cfg.arch.depth = 1
    cfg.arch.num_basis_functions = 4   # width 8
    cfg.training.stage_iterations = [3]
    cfg.training.print_every = 1
    cfg.training.save_every = 0
    for key, value in options.items():
        section, name = key.split(".")
        if name in cfg[section] and cfg[section][name] is not None and type(cfg[section][name]) is not type(value):
            del cfg[section][name]          # ConfigDict fields keep their type (e.g. precond_B "auto" -> 10.0)
        cfg[section][name] = value

    problem = build_gi_problem(cfg)
    trainer = Trainer(problem=problem, config=cfg)
    return trainer, trainer.fit_evaluate()


def _radial_ft_numeric(g, s, radius, dim):
    """Radial Fourier transform of g truncated to r < radius, by quadrature."""
    if dim == 2:
        f = lambda r: 2.0 * np.pi * g(r) * sp.j0(s * r) * r
    else:
        f = lambda r: g(r) * 4.0 * np.pi * r ** 2 * (np.sinc(s * r / np.pi))
    re = quad(lambda r: f(r).real, 0.0, radius, limit=400)[0]
    im = quad(lambda r: f(r).imag, 0.0, radius, limit=400)[0]
    return re + 1j * im


@pytest.mark.parametrize("s", [0.3, 3.0, 7.9, 15.0])
def test_truncated_kernel_ft_2d_matches_quadrature(s):
    from nap_wave.lippmann_schwinger import truncated_kernel_ft_2d

    k0, radius = 2.0 * np.pi, 5.3
    g = lambda r: 0.25j * sp.hankel2(0, k0 * r)
    exact = _radial_ft_numeric(g, s, radius, dim=2)
    value = complex(truncated_kernel_ft_2d(np.array([s]), k0, radius)[0])
    assert abs(value - exact) <= 1e-7 * abs(exact)


@pytest.mark.parametrize("s", [0.0, 0.4, 7.3, 25.0])
def test_truncated_kernel_ft_3d_matches_quadrature(s):
    from nap_wave.lippmann_schwinger import truncated_kernel_ft_3d

    k0, radius = 7.3, 4.1
    g = lambda r: np.exp(-1j * k0 * r) / (4.0 * np.pi * r)
    exact = _radial_ft_numeric(g, s, radius, dim=3)
    value = complex(truncated_kernel_ft_3d(np.array([s]), k0, radius)[0])
    assert abs(value - exact) <= 1e-8 * abs(exact)


@pytest.mark.parametrize(
    "options",
    [
        {"training.use_precond": True, "training.precond_B": "auto"},
        {"training.use_precond": True, "training.precond_B": 10.0},
        {"optimizer.trunk_optimizer": "soap"},
        {
            "training.use_precond": True,
            "optimizer.trunk_optimizer": "soap",
        },
    ],
)
def test_option_trains_without_nan(tmp_path, options):
    trainer, history = _tiny_run(tmp_path, **options)
    final_loss = history["loss"][-1]
    assert final_loss == final_loss, "final loss is NaN"
    assert final_loss < float("inf"), "final loss is infinite"
    if options.get("training.use_precond"):
        assert trainer.precond_B is not None and trainer.precond_B >= 1.0


def test_explicit_defaults_reproduce_v001(tmp_path):
    _, default = _tiny_run(tmp_path / "default")
    _, explicit = _tiny_run(
        tmp_path / "explicit",
        **{
            "training.use_precond": False,
            "optimizer.trunk_optimizer": "adam",
        },
    )
    assert np.array_equal(np.asarray(default["loss"]), np.asarray(explicit["loss"]))


def test_midpoint_quadrature_was_removed():
    """training.quadrature is gone: "midpoint" is rejected, "truncated_kernel" (an older config) is accepted."""
    from nap_wave.utils import validate_config, ConfigError
    cfg = _load_example_config()
    cfg.training.quadrature = "midpoint"
    with pytest.raises(ConfigError, match="training.quadrature"):
        validate_config(cfg)
    cfg.training.quadrature = "truncated_kernel"
    validate_config(cfg)


def test_ppw_sets_the_gi_grid(tmp_path):
    from nap_wave.utils import resolve_gi_grid
    cfg = _load_example_config()
    # Fluid cylinder: ppw_x = 27 and ppw_z = 28, the 340 x 240 grid of the paper
    assert resolve_gi_grid(cfg.problem) == (340, 240)
    trainer, _ = _tiny_run(tmp_path)
    assert (trainer.problem.nx_gi, trainer.problem.nz_gi) == (40, 32)
    assert "_ppw2x2_" in trainer.run_name


def test_iteration_table_log(tmp_path, capsys):
    """verbosity=1 prints the run banner and one operator-style table per logged iteration."""
    _tiny_run(tmp_path, **{"problem.verbosity": 1})
    out = capsys.readouterr()
    text = out.out + out.err
    assert "Iter:   1" in text and "Time:" in text and "l2_error" in text
    assert "saved in" in text


def test_hidden_max_was_removed():
    """arch.hidden_max and arch.hidden are rejected: the hidden neurons are always the amplitudes."""
    from nap_wave.utils import ConfigError, validate_config
    for removed in ("hidden_max", "hidden"):
        cfg = _load_example_config()
        cfg.arch[removed] = 4
        with pytest.raises(ConfigError, match=removed):
            validate_config(cfg)


def test_layer_has_no_head(tmp_path):
    """Every hidden layer is a single dense of the full width, with no head beside it."""
    trainer, history = _tiny_run(tmp_path)
    params = trainer.model_vars["params"]
    assert params["dense_0"]["kernel"].shape[1] == 8        # width, not a capped hidden size
    assert not any(k.startswith("head_") for k in params)
    assert "_hmax" not in trainer.run_name
    assert history["loss"][-1] == history["loss"][-1]


def test_ppw_xz_per_direction():
    from nap_wave.utils import resolve_gi_grid
    cfg = _load_example_config()
    p = {k: cfg.problem[k] for k in ("domain", "v0", "frequency", "gi_damp")}
    p["ppw_x"], p["ppw_z"] = 27.0, 28.0                 # Fluid cylinder: the v1.0.0 340 x 240 grid
    assert resolve_gi_grid(p) == (340, 240)


def test_ppw_xyz_per_direction_3d():
    """A 3D problem takes one points-per-wavelength value per axis, ppw_x / ppw_y / ppw_z."""
    from nap_wave.utils import resolve_gi_grid, ppw_axes
    p = {
        "domain": (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
        "v0": 1.5,
        "frequency": 2.0,
        "gi_damp": (20, 20, 20),
        "ppw_x": 7.5,
        "ppw_y": 7.5,
        "ppw_z": 7.5,
    }
    assert ppw_axes(p) == (7.5, 7.5, 7.5)
    assert resolve_gi_grid(p) == (60, 60, 60)      # the grid the 3D example used before
    # one value per axis, and each axis is independent
    p["ppw_y"] = 15.0
    assert resolve_gi_grid(p) == (60, 80, 60)
    # problem.ppw still sets every axis at once
    q = {k: v for k, v in p.items() if not k.startswith("ppw_")}
    q["ppw"] = 7.5
    assert resolve_gi_grid(q) == (60, 60, 60)
