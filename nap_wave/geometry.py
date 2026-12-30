"""Green-integral (GI) grid geometry: node positions, nondimensionalization, and the tapered contrast
delta_m built from a stored velocity model."""

from dataclasses import dataclass
import numpy as np


@dataclass
class GIGeometry:
    nx: int
    nz: int
    w_damp: tuple          # (z_damp, x_damp)
    nx_inner: int
    nz_inner: int
    extent: tuple
    dx_phys: float
    dz_phys: float
    L: float               # nondimensionalization length
    dx_nd: float
    dz_nd: float
    x_phys: np.ndarray     # [nx] node positions, physical
    z_phys: np.ndarray     # [nz]
    x_nd: np.ndarray       # [nx] centred, nondimensional
    z_nd: np.ndarray       # [nz]
    center: tuple

    @property
    def interior(self):
        """(slice_z, slice_x) selecting the physical-domain nodes of the grid."""
        zd, xd = self.w_damp
        return slice(zd, self.nz - zd), slice(xd, self.nx - xd)

    def coords_nd(self):
        """[nz*nx, 2] centred nondimensional (x, z) of every GI node (z slow)."""
        Z, X = np.meshgrid(self.z_nd, self.x_nd, indexing="ij")
        return np.stack([X.reshape(-1), Z.reshape(-1)], axis=1)

    def interior_coords_phys(self):
        """[n_inner, 2] physical (x, z) of the interior nodes (z slow)."""
        sz, sx = self.interior
        Z, X = np.meshgrid(self.z_phys[sz], self.x_phys[sx], indexing="ij")
        return np.stack([X.reshape(-1), Z.reshape(-1)], axis=1)

    def sources_to_nd(self, sources_phys):
        """Physical (sx, sz) [Ns, 2] -> centred nondimensional coordinates."""
        s = np.atleast_2d(np.asarray(sources_phys, dtype=np.float64))
        return (s - np.asarray(self.center)[None, :]) / self.L


def gi_geometry(extent, nx, nz, w_damp, v0, omega):
    z_damp, x_damp = int(w_damp[0]), int(w_damp[1])
    nx_inner = nx - 2 * x_damp
    nz_inner = nz - 2 * z_damp
    if nx_inner <= 0 or nz_inner <= 0:
        raise ValueError(f"Invalid GI grid: nx={nx}, nz={nz}, w_damp={w_damp}.")

    x_min, x_max, z_min, z_max = [float(v) for v in extent]
    dx_phys = (x_max - x_min) / nx_inner
    dz_phys = (z_max - z_min) / nz_inner

    cx, cz = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)
    x_phys = cx + (np.arange(nx) - (nx - 1) / 2.0) * dx_phys
    z_phys = cz + (np.arange(nz) - (nz - 1) / 2.0) * dz_phys

    L = 2.0 * np.pi * float(v0) / float(omega)

    return GIGeometry(
        nx=int(nx), nz=int(nz), w_damp=(z_damp, x_damp),
        nx_inner=int(nx_inner), nz_inner=int(nz_inner),
        extent=(x_min, x_max, z_min, z_max),
        dx_phys=float(dx_phys), dz_phys=float(dz_phys), L=float(L),
        dx_nd=float(dx_phys / L), dz_nd=float(dz_phys / L),
        x_phys=x_phys, z_phys=z_phys,
        x_nd=(x_phys - cx) / L, z_nd=(z_phys - cz) / L,
        center=(cx, cz),
    )


def hann_taper(nx, nz, w_damp):
    """Separable Hann window [nz, nx]: 1 in the interior, ramping to 0 across"""
    z_damp, x_damp = int(w_damp[0]), int(w_damp[1])

    def ramp(n_damp):
        i = np.arange(n_damp)
        return 0.5 * (1.0 - np.cos(np.pi * i / n_damp))

    win_x = np.ones(nx)
    if x_damp > 0:
        r = ramp(x_damp)
        win_x[:x_damp] = r
        win_x[nx - x_damp:] = r[::-1]

    win_z = np.ones(nz)
    if z_damp > 0:
        r = ramp(z_damp)
        win_z[:z_damp] = r
        win_z[nz - z_damp:] = r[::-1]

    return np.outer(win_z, win_x)


def contrast_from_velocity(v_full, v0, omega, w_damp):
    """delta_m on the full GI grid from velocity v_full [nz, nx] (physical"""
    nz, nx = v_full.shape
    L = 2.0 * np.pi * float(v0) / float(omega)
    v_nd = np.asarray(v_full, dtype=np.float64) / L
    v0_nd = float(v0) / L
    dm = 1.0 / v_nd ** 2 - 1.0 / v0_nd ** 2
    return dm * hann_taper(nx, nz, w_damp)


def velocity_on_grid(x, z, v, geom):
    """Velocity [nz, nx] on the full GI grid (border included) from the stored
    regular grid x [nx0], z [nz0], v [nz0, nx0]; nearest value outside."""
    import scipy.interpolate as sip
    x, z, v = (np.asarray(a, dtype=np.float64) for a in (x, z, v))
    interp = sip.RegularGridInterpolator((z, x), v, method="linear")
    Z, X = np.meshgrid(np.clip(geom.z_phys, z[0], z[-1]), np.clip(geom.x_phys, x[0], x[-1]), indexing="ij")
    return interp(np.stack([Z.ravel(), X.ravel()], axis=1)).reshape(geom.nz, geom.nx)


def gi_resolution_for_ppw_axes(extent, v0, frequency, ppw_per_axis, w_damp):
    """Green-integral grid sizes from the points per background wavelength v0 / frequency,
    one value per axis: (gi_nx, gi_nz) in 2D and (gi_nx, gi_ny, gi_nz) in 3D, where
    n_inner = ceil(length * ppw / wavelength) interior nodes per axis plus the two damping
    borders of that axis.

    `extent` is (x0, x1, z0, z1) in 2D and (x0, x1, y0, y1, z0, z1) in 3D, `ppw_per_axis`
    holds the points per wavelength in the axis order x, z or x, y, z, and `w_damp` is the
    damping border in the config order (z, x) in 2D and (z, y, x) in 3D.
    """
    ppw_per_axis = [float(p) for p in ppw_per_axis]
    if frequency <= 0:
        raise ValueError("frequency must be > 0.")
    if any(p <= 0 for p in ppw_per_axis):
        raise ValueError("every points-per-wavelength value must be > 0.")
    extent = [float(v) for v in extent]
    if len(extent) not in (4, 6):
        raise ValueError(
            f"extent must hold 4 values (2D) or 6 values (3D), got {len(extent)}."
        )
    ndim = len(extent) // 2
    if len(ppw_per_axis) != ndim:
        raise ValueError(
            f"a {ndim}D extent needs {ndim} points-per-wavelength values, "
            f"got {len(ppw_per_axis)}."
        )
    wavelength = float(v0) / float(frequency)
    lengths = [extent[2 * a + 1] - extent[2 * a] for a in range(ndim)]
    # w_damp is given innermost axis first, (z, x) in 2D and (z, y, x) in 3D, hence reversed
    damp = [int(v) for v in reversed([int(v) for v in w_damp])]
    # 1e-9: a ppw that gives an integer node count up to round-off keeps that count
    return tuple(
        max(2, int(np.ceil(lengths[a] * ppw_per_axis[a] / wavelength - 1e-9))) + 2 * damp[a]
        for a in range(ndim)
    )


def gi_resolution_for_ppw_xz(extent, v0, frequency, ppw_x, ppw_z, w_damp):
    """(gi_nx, gi_nz) giving ppw_x / ppw_z points per background wavelength v0 / frequency in
    x / z. The two-dimensional case of gi_resolution_for_ppw_axes."""
    return gi_resolution_for_ppw_axes(extent, v0, frequency, (ppw_x, ppw_z), w_damp)


def gi_resolution_for_target_ppw(extent, v0, frequency, ppw, w_damp):
    """(gi_nx, gi_nz) giving `ppw` points per wavelength at `frequency` (background v0)."""
    if frequency <= 0 or ppw <= 0:
        raise ValueError("frequency and ppw must be > 0.")
    dx = (float(v0) / float(frequency)) / float(ppw)
    z_damp, x_damp = int(w_damp[0]), int(w_damp[1])
    x_min, x_max, z_min, z_max = [float(v) for v in extent]
    nx_inner = max(2, int(np.ceil((x_max - x_min) / dx)))
    nz_inner = max(2, int(np.ceil((z_max - z_min) / dx)))
    return nx_inner + 2 * x_damp, nz_inner + 2 * z_damp


def _taper_axis(t, n, d):
    """Hann border ramp of hann_taper at fractional node indices t (any array; t = 0 .. n-1 gives hann_taper)."""
    t = np.asarray(t, dtype=np.float64)
    w = np.ones_like(t)
    if d > 0:
        left, right = t < d, t > n - 1 - d
        w[left] = 0.5 * (1 - np.cos(np.pi * np.clip(t[left], 0, d) / d))
        w[right] = 0.5 * (1 - np.cos(np.pi * np.clip(n - 1 - t[right], 0, d) / d))
    return w


def contrast_function(geom, x, z, v, v0, omega):
    """dm_fn(z_nd [m], x_nd [n]) -> tapered contrast [m, n] of the TRUE velocity model (x, z, v) at any tensor grid of
    nondimensional positions (same nondimensionalization and border taper as the GI grid, the taper taken at the
    fractional GI-node positions). Used to give the FD reference the medium itself, not the GI-grid samples."""
    import scipy.interpolate as sip
    xs, zs, vs = (np.asarray(a, dtype=np.float64) for a in (x, z, v))
    interp = sip.RegularGridInterpolator((zs, xs), vs, method="linear")
    cx, cz = geom.center
    L = geom.L

    def dm_fn(z_nd, x_nd):
        zp = np.clip(cz + np.asarray(z_nd) * L, zs[0], zs[-1])
        xp = np.clip(cx + np.asarray(x_nd) * L, xs[0], xs[-1])
        Z, X = np.meshgrid(zp, xp, indexing="ij")
        vel = interp(np.stack([Z.ravel(), X.ravel()], 1)).reshape(Z.shape)
        dm = (L / vel) ** 2 - (L / float(v0)) ** 2
        tz = (np.asarray(z_nd) - geom.z_nd[0]) / geom.dz_nd
        tx = (np.asarray(x_nd) - geom.x_nd[0]) / geom.dx_nd
        return dm * np.outer(_taper_axis(tz, geom.nz, geom.w_damp[0]), _taper_axis(tx, geom.nx, geom.w_damp[1]))

    return dm_fn
