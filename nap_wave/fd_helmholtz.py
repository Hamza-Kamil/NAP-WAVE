"""Finite-difference reference for the scattered field: optimal 9-point stencil (Jo, Shin & Suh, 1996, Geophysics
61(2):529-537) with a complex-scaling PML, after M. M. Abedi's My_Helmholtz2D.

The medium is the tapered contrast of the Green-integral grid (k^2 = k0^2 + omega^2 dm, nondimensional units), so the FD
and the Green-integral references solve the same physical problem; the scattered field is u_s = U - U0 with U and U0
the FD solutions for the medium and the homogeneous background, each from a single sparse LU factorization.
"""

import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator

FD_REFINE = 2           # the FD grid is the GI grid refined FD_REFINE times (the GI nodes are FD nodes)


def helmholtz_9pt(k, d, n, nb, beta=0.8, BC=None):
    """Sparse 2D Helmholtz matrix (Jo et al. 1996 optimal 9-point stencil) with PML and Sommerfeld/Neumann edges.

    k  : wavenumber on the extended grid [nz_ext, nx_ext] (or flattened in Fortran order)
    d  : (dz, dx) grid spacings;  n : (nz, nx) grid size without PML;  nb : (top, bottom, left, right) PML cells
    Returns H (csc, unknowns in Fortran order: z fastest), nz_ext, nx_ext."""
    if BC is None:
        BC = ["S", "S", "S", "S"]
    nz, nx = n
    dz, dx = d
    nbz_top, nbz_bot, nbx_left, nbx_right = nb
    nz_ext = nz + nbz_top + nbz_bot
    nx_ext = nx + nbx_left + nbx_right
    N = nz_ext * nx_ext

    wz = np.ones(nz_ext, dtype=complex)
    wx = np.ones(nx_ext, dtype=complex)
    if nbz_top > 0 or nbz_bot > 0:
        r_z = np.concatenate([np.linspace(1, 0, nbz_top), np.zeros(nz), np.linspace(0, 1, nbz_bot)])
        wz = 1.0 / (1.0 + 1j * beta * r_z ** 2)
    if nbx_left > 0 or nbx_right > 0:
        r_x = np.concatenate([np.linspace(1, 0, nbx_left), np.zeros(nx), np.linspace(0, 1, nbx_right)])
        wx = 1.0 / (1.0 + 1j * beta * r_x ** 2)
    W = sp.kron(sp.diags(wx), sp.diags(wz), format="csc")
    k_scaled = W.dot(np.asarray(k).flatten(order="F"))

    d2z = np.ones((N, 3), dtype=complex) * np.array([1, -2, 1]) / dz ** 2
    d2x = np.ones((N, 3), dtype=complex) * np.array([1, -2, 1]) / dx ** 2
    h = np.sqrt(dz ** 2 + dx ** 2)
    d2z_rot = np.ones((N, 3), dtype=complex) * np.array([1, -2, 1]) / h ** 2
    d2x_rot = np.ones((N, 3), dtype=complex) * np.array([1, -2, 1]) / h ** 2

    ind_top = np.arange(0, N, nz_ext)
    ind_bot = np.arange(nz_ext - 1, N, nz_ext)
    ind_left = np.arange(0, nz_ext)
    ind_right = np.arange((nx_ext - 1) * nz_ext, N)

    def edge(arr, ind, kk, dd, first):
        if first:
            arr[ind, 0] = 1 / dd ** 2
            arr[ind, 1] = (-2 + 1 / (1 + 1j * kk[ind] * dd)) / dd ** 2
            arr[ind, 2] = 0
        else:
            arr[ind, 0] = 0
            arr[ind, 1] = (-2 + 1 / (1 + 1j * kk[ind] * dd)) / dd ** 2
            arr[ind, 2] = 1 / dd ** 2

    for side, (arr, ind, dd, first) in enumerate(((d2z, ind_top, dz, True), (d2z, ind_bot, dz, False),
                                                  (d2x, ind_left, dx, True), (d2x, ind_right, dx, False))):
        if BC[side] == "N":
            arr[ind, :] = np.array([2, -2, 0] if first else [0, -2, 2]) / dd ** 2
        else:
            edge(arr, ind, k_scaled, dd, first)

    bound = np.unique(np.concatenate((ind_top, ind_bot, ind_left, ind_right)))
    d2z_rot[bound, :] = 0
    d2x_rot[bound, :] = 0

    def diags(data, offsets):
        cols = []
        for i, off in enumerate(offsets):
            c = data[:, i]
            cols.append(c[-off:] if off < 0 else (c if off == 0 else c[:-off]))
        return sp.diags(cols, offsets, shape=(N, N), format="csc")

    L0 = diags(d2z, [-1, 0, 1]) + diags(d2x, [-nz_ext, 0, nz_ext])
    L45 = diags(d2z_rot, [-nz_ext + 1, 0, nz_ext - 1]) + diags(d2x_rot, [-nz_ext - 1, 0, nz_ext + 1])
    M0 = sp.diags([1, 1, 1, 1], [-nz_ext, -1, 1, nz_ext], shape=(N, N), format="csc")
    M45 = sp.diags([1, 1, 1, 1], [-nz_ext - 1, -nz_ext + 1, nz_ext - 1, nz_ext + 1], shape=(N, N), format="csc")
    K = sp.diags(k_scaled ** 2, 0, shape=(N, N), format="csc")
    alpha, delta, gamma = 0.5461, 0.09381, 0.6248
    I = sp.eye(N, format="csc")
    H = (gamma * I + delta * M0 + 0.25 * (1 - gamma - 4 * delta) * M45).dot(K) + alpha * L0 + (1 - alpha) * L45
    return H.tocsc(), nz_ext, nx_ext


def _source_columns(xs, zs, x, z, nb, nz_ext, nx_ext, cell):
    """Point sources +1/cell spread bilinearly onto the grid (x, z: node coordinates of the unpadded grid). With this
    stencil and PML, this sign reproduces the background field u0 = (i/4) H0^(2)(k0 r) of the Green-integral code."""
    rows, cols, vals = [], [], []
    for j, (sx, sz) in enumerate(zip(xs, zs)):
        ix = int(np.clip(np.searchsorted(x, sx) - 1, 0, len(x) - 2))
        iz = int(np.clip(np.searchsorted(z, sz) - 1, 0, len(z) - 2))
        tx = (sx - x[ix]) / (x[ix + 1] - x[ix])
        tz = (sz - z[iz]) / (z[iz + 1] - z[iz])
        for dz_, wz_ in ((0, 1 - tz), (1, tz)):
            for dx_, wx_ in ((0, 1 - tx), (1, tx)):
                p = (nb[2] + ix + dx_) * nz_ext + (nb[0] + iz + dz_)          # Fortran order
                rows.append(p); cols.append(j); vals.append(wz_ * wx_ / cell)
    return sp.csc_matrix((vals, (rows, cols)), shape=(nz_ext * nx_ext, len(xs)), dtype=complex).toarray()


def fd_reference_data(geom, dm, sources_phys, frequency, v0, pml_wavelengths=2.0, beta=0.8,
                      chunk=32, fd_grid=False, refine=FD_REFINE, all_gi_nodes=False, full_fd_grid=False, verbosity=1,
                      dm_fn=None):
    """Scattered fields [m, N_inner] on the interior nodes of the Green-integral grid (z slow), from the 9-point
    FD solver on the GI grid refined `refine` times (FD_REFINE for the reference data; other values for plots only).
    fd_grid=True: on the interior FD nodes instead, [m, nz_f * nx_f] with nz_f = (nz_inner - 1) * refine + 1
    (same for x), spanning the same interior. all_gi_nodes=True: at every GI node, damping layer included,
    [m, nz * nx] (e.g. snapshots for a basis on the whole GI grid). full_fd_grid=True: at every node of the refined
    grid, damping layer included, [m, nzr * nxr] with nzr = (nz - 1) * refine + 1 (same for x)."""
    t0 = time.perf_counter()
    r = int(refine)
    nz, nx = geom.nz, geom.nx
    nzr, nxr = (nz - 1) * r + 1, (nx - 1) * r + 1
    x_ref = np.linspace(geom.x_nd[0], geom.x_nd[-1], nxr)       # nominal refined grid: the output nodes live on it
    z_ref = np.linspace(geom.z_nd[0], geom.z_nd[-1], nzr)
    dx, dz = geom.dx_nd / r, geom.dz_nd / r
    omega = float(2.0 * np.pi * frequency)
    k0 = omega / (v0 / geom.L)

    # The 9-point stencil is a Laplacian only on square cells (its rotated part spans the cell diagonals). On a
    # rectangular GI grid, solve on a square grid of spacing min(dx, dz) covering the same box, and interpolate the
    # (smooth, well-resolved) field onto the output nodes with cubic splines.
    square = abs(dx / dz - 1.0) < 1e-9
    if square:
        x, z = x_ref, z_ref
    else:
        h = min(dx, dz)
        x = geom.x_nd[0] + h * np.arange(int(np.ceil((geom.x_nd[-1] - geom.x_nd[0]) / h - 1e-9)) + 1)
        z = geom.z_nd[0] + h * np.arange(int(np.ceil((geom.z_nd[-1] - geom.z_nd[0]) / h - 1e-9)) + 1)
        dx = dz = h
    nzs, nxs = len(z), len(x)

    dm = np.asarray(dm, dtype=np.float64).reshape(nz, nx)
    if dm_fn is not None:                       # the medium itself, sampled at the FD nodes (geometry.contrast_function)
        dm = np.asarray(dm_fn(z, x), dtype=np.float64)
    elif r > 1 or not square:
        Z, X = np.meshgrid(np.clip(z, geom.z_nd[0], geom.z_nd[-1]), np.clip(x, geom.x_nd[0], geom.x_nd[-1]),
                           indexing="ij")
        dm = RegularGridInterpolator((geom.z_nd, geom.x_nd), dm)(np.stack([Z.ravel(), X.ravel()], 1)).reshape(nzs, nxs)
    k2 = k0 ** 2 + omega ** 2 * dm
    npml = int(np.ceil(pml_wavelengths * (2 * np.pi / k0) / max(dx, dz)))
    nb = (npml, npml, npml, npml)
    k_ext = np.sqrt(np.pad(k2, ((npml, npml), (npml, npml)), mode="edge").astype(complex))
    k0_ext = np.full_like(k_ext, k0)

    H, nz_ext, nx_ext = helmholtz_9pt(k_ext, (dz, dx), (nzs, nxs), nb, beta)
    H0, _, _ = helmholtz_9pt(k0_ext, (dz, dx), (nzs, nxs), nb, beta)
    lu, lu0 = (splu(A, permc_spec="MMD_AT_PLUS_A") for A in (H, H0))    # symmetric pattern: ~2x faster than COLAMD
    if verbosity >= 1:
        print(f"  FD reference : {nzs} x {nxs} grid (+{npml} PML cells), refine {r}"
              + ("" if square else ", square cells (interpolated)") + f", LU {time.perf_counter() - t0:.0f}s",
              flush=True)

    s_nd = geom.sources_to_nd(sources_phys)
    zd, xd = geom.w_damp
    if fd_grid:                                                             # interior FD nodes
        step, sz_i, sx_i = 1, slice(zd * r, (nz - zd - 1) * r + 1), slice(xd * r, (nx - xd - 1) * r + 1)
    elif full_fd_grid:                                                      # every refined node
        step, sz_i, sx_i = 1, slice(None), slice(None)
    elif all_gi_nodes:                                                      # every GI node
        step, sz_i, sx_i = r, slice(None), slice(None)
    else:                                                                   # interior GI nodes
        step, (sz_i, sx_i) = r, geom.interior
    z_out, x_out = z_ref[::step][sz_i], x_ref[::step][sx_i]                 # output nodes on the nominal grid
    n_out = len(z_out) * len(x_out)
    if not square:
        Zo, Xo = np.meshgrid(z_out, x_out, indexing="ij")
        pts = np.stack([Zo.ravel(), Xo.ravel()], 1)
    out = np.empty((len(s_nd), n_out), dtype=np.complex128)
    for a in range(0, len(s_nd), chunk):
        s = s_nd[a:a + chunk]
        F = _source_columns(s[:, 0], s[:, 1], x, z, nb, nz_ext, nx_ext, dx * dz)
        Us = lu.solve(F) - lu0.solve(F)                                     # [N_ext, chunk]
        for j in range(Us.shape[1]):
            u = Us[:, j].reshape((nz_ext, nx_ext), order="F")[npml:npml + nzs, npml:npml + nxs]
            if square:
                out[a + j] = u[::step, ::step][sz_i, sx_i].reshape(-1)
            else:
                out[a + j] = (RegularGridInterpolator((z, x), u.real, method="cubic")(pts)
                              + 1j * RegularGridInterpolator((z, x), u.imag, method="cubic")(pts))
    if verbosity >= 1:
        print(f"  FD reference : {len(s_nd)} sources in {time.perf_counter() - t0:.0f}s", flush=True)
    return out
