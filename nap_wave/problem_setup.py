"""
Builds the Lippmann-Schwinger problem: derives delta_m from the stored velocity
model, generates the FD reference field at the configured frequency (2D),
nondimensionalizes coordinates, and precomputes G0's FFT and the fixed RHS f = G[u0].
"""

from dataclasses import dataclass
from pathlib import Path
import inspect, time, numpy as np

import jax.numpy as jnp

from .lippmann_schwinger import (
    compute_u0,
    build_green_kernel_fft_2d,
    green_apply_2d,
    green_apply,
    green_apply_complex,
    build_green_kernel_fft,
    truncated_kernel_ft_3d,
    to_complex_grid,
    green_apply_batch,
)
from .geometry import (gi_geometry, velocity_on_grid, contrast_from_velocity, contrast_function)
from .reference import reference_field
from .utils import get_dtypes, configure_precision, validate_config, resolve_gi_grid


# ============================================================
# Automatic base_path inference
# ============================================================

_PACKAGE_DIR = Path(__file__).resolve().parent


def _infer_base_path():
    for frame_info in inspect.stack():
        caller_path = Path(frame_info.filename).resolve()
        if _PACKAGE_DIR not in caller_path.parents and caller_path != Path(__file__).resolve():
            return str(caller_path.parent)
    return str(Path.cwd())


def _ensure_base_path(problem_cfg):
    """Fill in problem_cfg['base_path'] via _infer_base_path()."""
    if not problem_cfg.get("base_path"):
        problem_cfg["base_path"] = _infer_base_path()
    return problem_cfg["base_path"]


def _sample_k_pool(K_pool, n_basis, seed):
    """Draw n_basis wavenumbers from the quantile local-wavenumber pool."""
    rng = np.random.default_rng(seed=int(seed))
    if K_pool.size >= n_basis:
        return rng.choice(K_pool, size=n_basis, replace=False)
    return rng.choice(K_pool, size=n_basis, replace=True)


def _sample_k_init(K_flat, arch_cfg, problem_cfg, np_real_dtype, real_dtype):
    """k_init for the plane-wave arch: quantile-filter K_flat=omega/c(x), then
    draw depth*(width//2) samples from the filtered pool."""
    width = int(arch_cfg.get("width", 128))
    depth = int(arch_cfg.get("depth", 5))
    n_basis = depth * (width // 2)

    low_q = float(problem_cfg.get("k_low_quantile", 0.05))
    high_q = float(problem_cfg.get("k_high_quantile", 0.95))

    k_low = np.quantile(K_flat, low_q)
    k_high = np.quantile(K_flat, high_q)
    K_pool = K_flat[(K_flat >= k_low) & (K_flat <= k_high)]

    k_init_np = _sample_k_pool(
        K_pool, n_basis, problem_cfg.get("seed", 1999),
    ).astype(np_real_dtype)

    return jnp.asarray(k_init_np, dtype=real_dtype)


def _gi_rhs_outputs(GI_rhs_ri):
    GI_rhs_c = (GI_rhs_ri[:, 0] + 1j * GI_rhs_ri[:, 1]).reshape(-1, 1)

    GI_rhs_real_stacked = jnp.concatenate(
        [GI_rhs_ri[:, 0], GI_rhs_ri[:, 1]], axis=0,
    ).reshape(-1, 1)

    return GI_rhs_c, GI_rhs_real_stacked


def _radial_distance(coords, source):
    """Euclidean distance from each row of coords ([N,D]) to source ([D])."""
    coords = np.asarray(coords, dtype=np.float64)
    source = np.asarray([float(s) for s in source], dtype=np.float64)
    return np.linalg.norm(coords - source[None, :], axis=1)


def _griddata_scatter_to_grid(source_coords, source_values, target_coords):
    """Linear-interpolate scattered samples onto target_coords, filling
    out-of-hull points via nearest-neighbor."""
    import scipy.interpolate

    values = scipy.interpolate.griddata(
        source_coords, source_values, target_coords, method="linear",
    )
    missing = np.isnan(values)
    if np.any(missing):
        values[missing] = scipy.interpolate.griddata(
            source_coords, source_values, target_coords[missing], method="nearest",
        )
    return values


# ============================================================
# Problem state
# ============================================================

@dataclass
class ProblemState:
    real_dtype: object
    complex_dtype: object

    coords_data: jnp.ndarray
    v_data: jnp.ndarray
    u_real: jnp.ndarray
    u_imag: jnp.ndarray

    coords_gi: jnp.ndarray
    dm_gi: jnp.ndarray
    U0_gi: jnp.ndarray
    U0_data: jnp.ndarray

    U0_gi_c: jnp.ndarray

    G0_fft: jnp.ndarray
    GI_scale_c: jnp.ndarray

    GI_rhs_ri: jnp.ndarray
    GI_rhs_c: jnp.ndarray
    GI_rhs_real_stacked: jnp.ndarray

    nx_gi: int
    nz_gi: int
    cell_area: float

    omega: float
    v0: float
    v0_nd: float
    L: float

    nx_data: int
    nz_data: int

    input_dim: int = 2
    n_data: int = 0
    n_gi: int = 0
    w_damp: tuple = (0, 0)
    k_init: jnp.ndarray | None = None
    ndim: int = 2
    grid_shape: tuple | None = None

    # Only for 3D quadrature weights.
    cell_volume: float | None = None

    # GI-grid spacing per axis (same order as grid_shape) and background
    # wavenumber in the grid's units: used by the spectral filter.
    grid_spacing: tuple | None = None
    k0: float | None = None

    # 2D: frequency, physical source, velocity-model file and GI geometry (used by the FD reference).
    frequency: float | None = None
    source_phys: np.ndarray | None = None
    data_path: str | None = None
    geometry: object | None = None

    def lisch_operator_complex(self, Us_c, w_damp=None):
        grid_shape = self.grid_shape or (self.nz_gi, self.nx_gi)
        if w_damp is None:
            w_damp = (0,) * len(grid_shape)
        return green_apply_complex(
            U0_c=self.U0_gi_c,
            Us_c=Us_c,
            GI_scale_c=self.GI_scale_c,
            G0_kernel_fft=self.G0_fft,
            grid_shape=grid_shape,
            w_damp=w_damp,
        )


def resolve_data_path(problem_cfg):
    """<base_path>/data.npy: the velocity model of a 2D example, a dict with x [nx0], z [nz0] (physical node
    positions) and v [nz0, nx0]. The reference field is computed from it at run time, never stored."""
    return Path(_ensure_base_path(problem_cfg)) / "data.npy"


def resolve_reference_data_path(problem_cfg):
    """
    The path of the stored validation data of a 3D example (2D examples store only data.npy).
    """
    data_dir = Path(_ensure_base_path(problem_cfg)) / "data"
    velocity_model = problem_cfg.get("velocity_model", problem_cfg.get("name", "Marmousi"))
    frequency = float(problem_cfg.get("frequency", 10.0))

    freq_path = data_dir / f"data_{velocity_model}_validation_{frequency:g}Hz.npz"
    if freq_path.exists():
        return freq_path
    return data_dir / f"data_{velocity_model}_validation.npz"


def _data_not_found_message(data_path):
    """
    "Data not found" error text that helps diagnose *why* -- not just the
    expected path (already derived, possibly from a bad config value), but
    what's actually sitting in the data folder so the user can compare.
    """
    data_dir = data_path.parent
    if not data_dir.exists():
        return (
            f"Data not found: {data_path}\n"
            f"The folder {data_dir} does not exist."
        )
    found = sorted(p.name for p in data_dir.glob("*" + data_path.suffix))
    if not found:
        listing = f"(no {data_path.suffix} files in that folder)"
    else:
        listing = "found instead: " + ", ".join(found)
    return f"Data not found: {data_path}\n{listing}"


# ============================================================
# Build Helmholtz problem
# ============================================================

def build_gi_problem(config):
    """Build the 2D Helmholtz scattering problem from the velocity model <base_path>/data.npy (x, z, v).

    The first step, at the configured frequency, generates the reference scattered field of the source with
    the 9-point FD solver on the same tapered contrast (reference.py); it is used only for the relative L2
    metric. The validation grid is the interior of the Green-integral grid."""

    validate_config(config)

    problem_cfg = config.get("problem", {})
    verbosity = int(problem_cfg.get("verbosity", 1))

    _ensure_base_path(problem_cfg)  # fills in problem_cfg['base_path'] if unset
    velocity_model = problem_cfg.get(
        "velocity_model",
        problem_cfg.get("name", "Marmousi"),
    )

    precision = problem_cfg.get("precision", "float64")
    configure_precision(precision)

    real_dtype, complex_dtype, np_real_dtype, np_complex_dtype = get_dtypes(
        precision,
    )

    frequency = float(problem_cfg.get("frequency", 10.0))
    omega = float(2.0 * np.pi * frequency)

    factor = float(problem_cfg.get("factor", 1.0))

    # Domain extent [x_min, x_max, z_min, z_max], background velocity and
    # source (sx, sz); presence/shape already checked by validate_config.
    extent = [float(v) for v in problem_cfg["domain"]]
    v0 = float(problem_cfg["v0"])
    s_xz = np.asarray([float(s) for s in problem_cfg["source"]], dtype=np.float64)

    # ------------------------------------------------------------
    # Green-integral grid (from the points per wavelength, or gi_nx / gi_nz)
    # ------------------------------------------------------------
    nx_gi, nz_gi = resolve_gi_grid(problem_cfg)
    w_damp = tuple(int(x) for x in problem_cfg.get("gi_damp", (10, 10)))
    geom = gi_geometry(extent, nx_gi, nz_gi, w_damp, v0, omega)

    L = geom.L
    dx_gi, dz_gi = geom.dx_nd, geom.dz_nd
    center = np.asarray(geom.center)
    v0_nd = v0 / L

    # ------------------------------------------------------------
    # Velocity model -> tapered contrast on the GI grid
    # ------------------------------------------------------------
    data_path = resolve_data_path(problem_cfg)
    if not data_path.exists():
        raise FileNotFoundError(_data_not_found_message(data_path))
    data = np.load(data_path, allow_pickle=True).item()
    missing_keys = {"x", "z", "v"} - set(data)
    if missing_keys:
        raise KeyError(f"{data_path} is missing {sorted(missing_keys)} (expected x, z, v).")
    if verbosity >= 1:
        print(f"  data file            : {data_path}")
    v_full = velocity_on_grid(data["x"], data["z"], data["v"], geom)
    dm_gi_2d = contrast_from_velocity(v_full, v0, omega, w_damp)
    dm_gi_np = dm_gi_2d.astype(np_real_dtype).reshape(-1)

    # ------------------------------------------------------------
    # Reference field (FD, computed every run at this frequency and grid)
    # ------------------------------------------------------------
    t_ref = time.perf_counter()
    # The FD medium is the velocity model itself at the FD nodes (twice finer than the GI grid), not the GI-grid
    # samples: the reference is independent of how the GI grid sees sharp contrasts.
    dm_fn = contrast_function(geom, data["x"], data["z"], data["v"], v0, omega)
    U_ref_c = factor * reference_field(geom, dm_gi_2d, s_xz, frequency, v0, verbosity=verbosity - 1, dm_fn=dm_fn)
    if verbosity >= 1:
        print(f"  Generating reference data at {frequency:g} Hz using a 9-point FD stencil "
              f"({time.perf_counter() - t_ref:.0f}s)", flush=True)

    # Validation grid: the interior (physical-domain) nodes of the GI grid.
    sz_i, sx_i = geom.interior
    nx_data, nz_data = geom.nx_inner, geom.nz_inner
    xz_ref = geom.interior_coords_phys()
    v_1d = v_full[sz_i, sx_i].reshape(-1).astype(np_real_dtype)

    coords_data_np = ((xz_ref - center[None, :]) / L).astype(np_real_dtype)
    coords_data = jnp.asarray(coords_data_np, dtype=real_dtype)
    v_data = jnp.asarray(v_1d, dtype=real_dtype).reshape(-1, 1)

    u_real = jnp.asarray(U_ref_c.real, dtype=real_dtype).reshape(-1, 1)
    u_imag = jnp.asarray(U_ref_c.imag, dtype=real_dtype).reshape(-1, 1)

    source_nd = jnp.asarray((s_xz - center) / L, dtype=real_dtype)

    U0_data = compute_u0(
        coords=coords_data,
        source=source_nd,
        v0=v0_nd,
        omega=omega,
        factor=factor,
        real_dtype=real_dtype,
    )

    # ------------------------------------------------------------
    # Centered GI coordinates
    # ------------------------------------------------------------
    coords_gi = jnp.asarray(geom.coords_nd().astype(np_real_dtype), dtype=real_dtype)
    dm_gi = jnp.asarray(dm_gi_np, dtype=real_dtype).reshape(-1, 1)

    cell_area = dx_gi * dz_gi

    # ------------------------------------------------------------
    # U0 on the GI grid: analytic Hankel field, U0 = (i/4) H_0^(2)(k0 r).
    U0_gi = compute_u0(
        coords=coords_gi,
        source=source_nd,
        v0=v0_nd,
        omega=omega,
        factor=factor,
        real_dtype=real_dtype,
        cell=(dx_gi, dz_gi),           # cell average at the node whose cell contains the source (singular U0)
    )

    U0_gi_c = to_complex_grid(U0_gi, (nz_gi, nx_gi)).astype(complex_dtype)

    # FFT of the free-space Green's function g_0 on the padded grid,
    k0_dimless = omega / v0_nd

    G0_fft = build_green_kernel_fft_2d(
        nx=nx_gi,
        nz=nz_gi,
        dx=dx_gi,
        dz=dz_gi,
        k0=k0_dimless,
        real_dtype=real_dtype,
        complex_dtype=complex_dtype,
    )

    # ------------------------------------------------------------
    # GI source scaling: GI_scale_c = -omega^2 W delta_m
    GI_scale_c = (
        -omega**2
        * cell_area
        * dm_gi.reshape(nz_gi, nx_gi)
    ).astype(complex_dtype)

    # Source vector f = K[U0] = G_0 * (-omega^2 W delta_m U0)
    zero_Us_gi = jnp.zeros_like(U0_gi)

    GI_rhs_ri = green_apply_2d(
        dm=dm_gi,
        U0=U0_gi,
        Us=zero_Us_gi,
        omega=omega,
        W=cell_area,
        nz=nz_gi,
        nx=nx_gi,
        G0_kernel_fft=G0_fft,
        GI_scale_c=GI_scale_c,
        w_damp=(0, 0),
    )

    GI_rhs_c, GI_rhs_real_stacked = _gi_rhs_outputs(GI_rhs_ri)

    # ------------------------------------------------------------
    # k_init for plane-wave architecture
    # ------------------------------------------------------------
    arch_cfg = config.get("arch", {})

    K_flat = ((omega / v_1d) * L).astype(np_real_dtype)

    k_init = _sample_k_init(K_flat, arch_cfg, problem_cfg, np_real_dtype, real_dtype)

    # ------------------------------------------------------------
    # Return problem
    # ------------------------------------------------------------
    problem = ProblemState(
        real_dtype=real_dtype,
        complex_dtype=complex_dtype,

        coords_data=coords_data,
        v_data=v_data,
        u_real=u_real,
        u_imag=u_imag,

        coords_gi=coords_gi,
        dm_gi=dm_gi,
        U0_gi=U0_gi,
        U0_data=U0_data,
        U0_gi_c=U0_gi_c,

        G0_fft=G0_fft,
        GI_scale_c=GI_scale_c,

        GI_rhs_ri=GI_rhs_ri,
        GI_rhs_c=GI_rhs_c,
        GI_rhs_real_stacked=GI_rhs_real_stacked,

        nx_gi=nx_gi,
        nz_gi=nz_gi,
        cell_area=cell_area,

        ndim=2,
        grid_shape=(nz_gi, nx_gi),

        omega=omega,
        v0=v0,
        v0_nd=v0_nd,
        L=L,

        nx_data=nx_data,
        nz_data=nz_data,

        input_dim=2,
        n_data=coords_data.shape[0],
        n_gi=coords_gi.shape[0],
        w_damp=w_damp,
        k_init=k_init,

        grid_spacing=(dz_gi, dx_gi),
        k0=k0_dimless,

        frequency=frequency,
        source_phys=s_xz,
        data_path=str(data_path),
        geometry=geom,
    )


    if verbosity >= 1:
        title = f"========== General info: {velocity_model} (2D) =========="
        print(f"\n{title}")
        print("Physics")
        print(f"  frequency            : {frequency:g} Hz")
        print(f"  background velocity  : v0 = {v0:g}")
        print("Grids")
        print(f"  validation grid      : {nx_data} x {nz_data}   ({problem.n_data} points, GI interior, FD reference)")
        wavelength = v0 / frequency
        print(f"  Green-integral grid  : {nx_gi} x {nz_gi}   ({problem.n_gi} points, "
              f"{wavelength / (geom.dx_nd * L):.3g} x {wavelength / (geom.dz_nd * L):.3g} points per wavelength)")
        print("Solver")
        print(f"  precision            : {precision}")
        print("=" * len(title))

    return problem


# ============================================================
# 3D problem-specific physics
# ============================================================

def _hann_taper_ramp(n_damp):
    """Hann ramp profile(i) = 0.5*(1-cos(pi*i/n_damp)), i=0 (outer edge)
    .. n_damp-1. Shared by every absorbing-border taper (2D and 3D)."""
    i = np.arange(n_damp)
    return 0.5 * (1.0 - np.cos(np.pi * i / n_damp))


def _separable_taper_1d(n, w):
    """1D taper window of length n, ramping to zero across a border of
    width w at each end. Shared by every absorbing-border taper (2D and 3D)."""
    win = np.ones(n)
    if w > 0:
        ramp = _hann_taper_ramp(w)
        win[:w] = ramp
        win[n - w:] = ramp[::-1]
    return win


def build_gi_grid_coords_3d(extent, nx_gi, ny_gi, nz_gi, x_damp, y_damp, z_damp):
    """Physical node positions of the 3D GI grid as a flat [N,3] (x,y,z)
    array. Returns (xyz, dx, dy, dz)."""
    x0, x1, y0, y1, z0, z1 = [float(v) for v in extent]
    nx_inner = nx_gi - 2 * int(x_damp)
    ny_inner = ny_gi - 2 * int(y_damp)
    nz_inner = nz_gi - 2 * int(z_damp)
    if nx_inner <= 0 or ny_inner <= 0 or nz_inner <= 0:
        raise ValueError(
            f"nx_gi/ny_gi/nz_gi=({nx_gi},{ny_gi},{nz_gi}) too small for "
            f"damp=({z_damp},{y_damp},{x_damp}) on each side."
        )

    dx = (x1 - x0) / nx_inner
    dy = (y1 - y0) / ny_inner
    dz = (z1 - z0) / nz_inner

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z0 + z1)
    x_lin = cx + (np.arange(nx_gi) - (nx_gi - 1) / 2.0) * dx
    y_lin = cy + (np.arange(ny_gi) - (ny_gi - 1) / 2.0) * dy
    z_lin = cz + (np.arange(nz_gi) - (nz_gi - 1) / 2.0) * dz

    Z, Y, X = np.meshgrid(z_lin, y_lin, x_lin, indexing="ij")
    xyz = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float64)

    return xyz, float(dx), float(dy), float(dz)


def build_gi_problem_3d(config):
    """Build the 3D ProblemState from a stored
    data/data_<name>_validation[_<freq>Hz].npz (xyz_ref/v_ref/U_ref)."""
    validate_config(config)

    problem_cfg = config.get("problem", {})
    arch_cfg = config.get("arch", {})

    _ensure_base_path(problem_cfg)  # fills in problem_cfg['base_path'] if unset

    precision = problem_cfg.get("precision", "float64")
    real_dtype, complex_dtype, np_real_dtype, np_complex_dtype = get_dtypes(precision)

    verbosity = int(problem_cfg.get("verbosity", 1))

    # frequency/v0/domain/source presence, sign, and shape (domain has 6
    # entries, source has 3) already checked by validate_config above.
    frequency = float(problem_cfg["frequency"])
    omega = 2.0 * np.pi * frequency

    # "c0" is accepted as an alias for v0.
    v0 = float(problem_cfg.get("v0", problem_cfg.get("c0")))

    source = tuple(float(s) for s in problem_cfg["source"])

    extent = tuple(float(v) for v in problem_cfg["domain"])

    # GI grid resolution: from the points per background wavelength (problem.ppw, or
    # ppw_x / ppw_y / ppw_z) when set, else gi_nx / gi_ny / gi_nz (presence already
    # checked by validate_config above).
    nx_gi, ny_gi, nz_gi = (int(n) for n in resolve_gi_grid(problem_cfg))

    if problem_cfg.get("gi_damp") is not None:
        z_damp, y_damp, x_damp = (int(v) for v in problem_cfg["gi_damp"])
    else:
        w_damp_cells = int(problem_cfg.get("w_damp", 20))
        z_damp = y_damp = x_damp = w_damp_cells

    nx_inner = nx_gi - 2 * x_damp
    ny_inner = ny_gi - 2 * y_damp
    nz_inner = nz_gi - 2 * z_damp
    if nx_inner <= 0 or ny_inner <= 0 or nz_inner <= 0:
        raise ValueError(
            f"the Green-integral grid ({nx_gi},{ny_gi},{nz_gi}) is too small "
            f"for problem.gi_damp=({z_damp},{y_damp},{x_damp}) on each side."
        )

    xyz, dx, dy, dz = build_gi_grid_coords_3d(
        extent, nx_gi, ny_gi, nz_gi, x_damp, y_damp, z_damp,
    )

    data_path = resolve_reference_data_path(problem_cfg)
    if not data_path.exists():
        raise FileNotFoundError(_data_not_found_message(data_path))
    if verbosity >= 1:
        print(f"  reference data (stored) : {data_path}")

    data = np.load(data_path)
    xyz_ref = np.asarray(data["xyz_ref"], dtype=np.float64)
    v_ref = np.asarray(data["v_ref"], dtype=np.float64).reshape(-1)
    if "U_ref" in data.files:
        U_ref = np.asarray(data["U_ref"], dtype=np.float64)
    else:
        print(
            f"  WARNING: reference wavefield 'U_ref' not found under "
            f"{data_path.name} -- continuing without it (no rel_L2 metric "
            "will be available; GI training doesn't require labeled data)."
        )
        U_ref = np.full((xyz_ref.shape[0], 2), np.nan, dtype=np.float64)

    grid_matches = (
        xyz_ref.shape == xyz.shape
        and np.allclose(xyz_ref, xyz, rtol=0.0, atol=1e-8)
    )
    if grid_matches:
        if verbosity >= 1:
            print(
                f"GI grid: xyz_ref matches the requested "
                f"{nx_gi}x{ny_gi}x{nz_gi} grid exactly -- using stored "
                "v_ref/U_ref verbatim (no interpolation)."
            )
        c_field_flat = v_ref
    else:
        if verbosity >= 1:
            print(
                f"GI grid: xyz_ref does not match the requested "
                f"{nx_gi}x{ny_gi}x{nz_gi} grid -- interpolating "
                "(scipy.interpolate.griddata; may be slow at high "
                "resolution)."
            )
        c_field_flat = _griddata_scatter_to_grid(xyz_ref, v_ref, xyz)

    c_field = c_field_flat.reshape(nz_gi, ny_gi, nx_gi)
    dm = (1.0 / c_field ** 2 - 1.0 / v0 ** 2)

    win_x = _separable_taper_1d(nx_gi, x_damp)
    win_y = _separable_taper_1d(ny_gi, y_damp)
    win_z = _separable_taper_1d(nz_gi, z_damp)
    taper_3d = win_z[:, None, None] * win_y[None, :, None] * win_x[None, None, :]
    dm = dm * taper_3d

    interior = np.ones((nz_gi, ny_gi, nx_gi), dtype=bool)
    if z_damp > 0:
        interior[:z_damp] = False
        interior[nz_gi - z_damp:] = False
    if y_damp > 0:
        interior[:, :y_damp] = False
        interior[:, ny_gi - y_damp:] = False
    if x_damp > 0:
        interior[:, :, :x_damp] = False
        interior[:, :, nx_gi - x_damp:] = False

    cell_volume = dx * dy * dz
    k0 = omega / v0

    grid_shape = (nz_gi, ny_gi, nx_gi)
    coords_gi = jnp.asarray(xyz, dtype=real_dtype)
    dm_gi = jnp.asarray(dm.reshape(-1, 1), dtype=real_dtype)

    # ------------------------------------------------------------
    # U0 on the GI grid, [N,2] real/imag layout (same convention as 2D).
    source_j = jnp.asarray(source, dtype=real_dtype)
    U0_gi = compute_u0(
        coords=coords_gi, source=source_j, v0=v0, omega=omega, real_dtype=real_dtype,
        cell=(dx, dy, dz),             # cell average at the node whose cell contains the source (singular U0)
    )
    U0_gi_c = to_complex_grid(U0_gi, grid_shape).astype(complex_dtype)

    # ------------------------------------------------------------
    # F[g_0] on the zero-padded grid (3D).
    G0_fft, padded_shape = build_green_kernel_fft(
        grid_shape=grid_shape,
        spacing=(dz, dy, dx),
        kernel_ft=lambda s, radius: truncated_kernel_ft_3d(s, k0, radius),
        real_dtype=real_dtype,
        complex_dtype=complex_dtype,
    )

    # ------------------------------------------------------------
    # GI_scale_c uses "+" here (NOT 2D's "-" convention).
    GI_scale_c = (
        omega ** 2 * cell_volume * dm_gi.reshape(grid_shape)
    ).astype(complex_dtype)

    # Source vector f = K[U0], same two layouts as 2D.
    zero_Us_gi = jnp.zeros_like(U0_gi)
    GI_rhs_ri = green_apply(
        U0=U0_gi,
        Us=zero_Us_gi,
        GI_scale_c=GI_scale_c,
        G0_kernel_fft=G0_fft,
        grid_shape=grid_shape,
        w_damp=(0, 0, 0),
    )

    GI_rhs_c, GI_rhs_real_stacked = _gi_rhs_outputs(GI_rhs_ri)

    # rel_L2 metric points: exclude a fixed radius around the source
    # (avoids the source singularity).
    r_exclude = 3 * min(dx, dy, dz)

    r_flat = _radial_distance(xyz, source)
    metric_mask = interior.reshape(-1) & (r_flat > r_exclude)

    if grid_matches:
        u_real_masked = U_ref[metric_mask, 0]
        u_imag_masked = U_ref[metric_mask, 1]
    else:
        u_real_masked = _griddata_scatter_to_grid(xyz_ref, U_ref[:, 0], xyz[metric_mask])
        u_imag_masked = _griddata_scatter_to_grid(xyz_ref, U_ref[:, 1], xyz[metric_mask])

    coords_data = jnp.asarray(xyz[metric_mask], dtype=real_dtype)
    v_data = jnp.asarray(
        c_field_flat[metric_mask], dtype=real_dtype,
    ).reshape(-1, 1)
    u_real = jnp.asarray(u_real_masked, dtype=real_dtype).reshape(-1, 1)
    u_imag = jnp.asarray(u_imag_masked, dtype=real_dtype).reshape(-1, 1)

    U0_data = compute_u0(
        coords=coords_data, source=source_j, v0=v0, omega=omega, real_dtype=real_dtype,
    )

    # ------------------------------------------------------------
    # k_init: omega/c(x) over the GI grid, quantile-filtered, then sampled.
    K_flat = (omega / c_field_flat).astype(np_real_dtype)

    k_init = _sample_k_init(K_flat, arch_cfg, problem_cfg, np_real_dtype, real_dtype)

    # ------------------------------------------------------------
    # Return problem
    # ------------------------------------------------------------
    problem = ProblemState(
        real_dtype=real_dtype,
        complex_dtype=complex_dtype,

        coords_data=coords_data,
        v_data=v_data,
        u_real=u_real,
        u_imag=u_imag,

        coords_gi=coords_gi,
        dm_gi=dm_gi,
        U0_gi=U0_gi,
        U0_data=U0_data,
        U0_gi_c=U0_gi_c,

        G0_fft=G0_fft,
        GI_scale_c=GI_scale_c,

        GI_rhs_ri=GI_rhs_ri,
        GI_rhs_c=GI_rhs_c,
        GI_rhs_real_stacked=GI_rhs_real_stacked,

        nx_gi=nx_gi,
        nz_gi=nz_gi,
        cell_area=cell_volume,
        cell_volume=cell_volume,

        omega=omega,
        v0=v0,
        v0_nd=v0,
        L=1.0,

        nx_data=None,
        nz_data=None,

        input_dim=3,
        n_data=int(coords_data.shape[0]),
        n_gi=int(coords_gi.shape[0]),
        w_damp=(z_damp, y_damp, x_damp),
        k_init=k_init,

        ndim=3,
        grid_shape=grid_shape,

        grid_spacing=(dz, dy, dx),
        k0=k0,
    )

    if verbosity >= 1:
        problem_name = problem_cfg.get("name", "problem")
        title = f"========== General info: {problem_name} (3D) =========="
        print(f"\n{title}")
        print("Physics")
        print(f"  frequency            : {frequency:g} Hz")
        print(f"  background velocity  : v0 = {v0:g}")
        print("Grids")
        print(f"  Green-integral grid  : {nz_gi} x {ny_gi} x {nx_gi}   ({problem.n_gi} points)")
        print(f"  metric (interior)    : {problem.n_data} points")
        print("Solver")
        print(f"  precision            : {precision}")
        print("=" * len(title))

    return problem