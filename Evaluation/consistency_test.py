"""Consistency test: how well does the discrete Green-integral equation hold for the true solution?

python Evaluation/consistency_test.py --case Simple_Marmousi --freq 4 [--ppw 3 4 6 8 12]
       [--fine_ppw 48] [--out FILE]

The true scattered field u is an FD solution of the true velocity model on a fine grid (fine_ppw points per
wavelength, FD refined twice), over the whole Green-integral box. The border taper has a fixed PHYSICAL width of
2 wavelengths (gi_damp = 2 ppw nodes at every resolution), so every grid discretizes the same continuous problem.
For each coarse ppw, with the truncated-kernel quadrature, the relative residual of the true field

    || u(x) - K[ s (u + u0) ](x) || / || f ||          (s = -omega^2 h^2 dm at the GI nodes x)

is the consistency error of the discrete equation: the error floor no training can go below. The truth is
interpolated (cubic) from the fine FD grid; the contrast always comes from the velocity model (data.npy).
"""
import argparse, importlib.util, os, sys, time
import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from nap_wave.geometry import (gi_geometry, gi_resolution_for_ppw_xz, velocity_on_grid, contrast_from_velocity)
from nap_wave.lippmann_schwinger import compute_u0, build_green_kernel_fft_2d, green_apply_batch
from nap_wave.fd_helmholtz import fd_reference_data

DAMP_WAVELENGTHS = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="Simple_Marmousi")
    ap.add_argument("--freq", type=float, default=4.0)
    ap.add_argument("--ppw", type=float, nargs="+", default=[3, 4, 6, 8, 12])
    ap.add_argument("--fine_ppw", type=float, default=48.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ex = os.path.join(ROOT, "Examples", a.case)
    spec = importlib.util.spec_from_file_location("cfg", os.path.join(ex, "config.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    p = mod.get_config().problem
    data = np.load(os.path.join(ex, "data.npy"), allow_pickle=True).item()
    extent, v0, omega = [float(v) for v in p.domain], float(p.v0), 2 * np.pi * a.freq
    src = np.asarray(p.source, dtype=float)

    def geometry(ppw):
        d = int(round(DAMP_WAVELENGTHS * ppw))
        nx, nz = gi_resolution_for_ppw_xz(extent, v0, a.freq, ppw, ppw, (d, d))
        return gi_geometry(extent, nx, nz, (d, d), v0, omega)

    # ---- truth: FD on the fine grid, at every refined node (taper region included)
    t0 = time.perf_counter()
    gf = geometry(a.fine_ppw)
    dmf = contrast_from_velocity(velocity_on_grid(data["x"], data["z"], data["v"], gf), v0, omega, gf.w_damp)
    uf = fd_reference_data(gf, dmf, src[None], a.freq, v0, full_fd_grid=True, verbosity=1)[0]
    nzr, nxr = (gf.nz - 1) * 2 + 1, (gf.nx - 1) * 2 + 1
    uf = uf.reshape(nzr, nxr)
    zr, xr = np.linspace(gf.z_nd[0], gf.z_nd[-1], nzr), np.linspace(gf.x_nd[0], gf.x_nd[-1], nxr)
    ire, iim = (RegularGridInterpolator((zr, xr), part, method="cubic") for part in (uf.real, uf.imag))
    print(f"{a.case} {a.freq:g} Hz: truth FD on {nxr} x {nzr} nodes ({2 * a.fine_ppw:g} ppw), "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    def truth(coords):                                  # coords [N, 2] nondimensional (x, z), clipped to the truth box
        q = np.stack([np.clip(coords[:, 1], zr[0], zr[-1]), np.clip(coords[:, 0], xr[0], xr[-1])], 1)
        return ire(q) + 1j * iim(q)

    rows = []
    for ppw in a.ppw:
        g = geometry(ppw)
        shape, cell = (g.nz, g.nx), g.dx_nd * g.dz_nd
        k0 = omega / (v0 / g.L)
        src_nd = (src - np.asarray(g.center)) / g.L

        def u0_at(coords):
            u = np.asarray(compute_u0(coords, src_nd, v0 / g.L, omega, real_dtype=jnp.float64))
            return (u[:, 0] + 1j * u[:, 1]).reshape(shape)

        def apply(K, dm, coords):                       # K[s (u + u0)] and K[s u0] at the fixed nodes
            s = jnp.asarray(-(omega ** 2) * cell * dm, dtype=jnp.complex128)
            tot = truth(coords).reshape(shape) + u0_at(coords)
            Ku = np.asarray(green_apply_batch(jnp.asarray(tot)[None], s, K, shape, (0, 0)))[0]
            Kf = np.asarray(green_apply_batch(jnp.asarray(u0_at(coords))[None], s, K, shape, (0, 0)))[0]
            return Ku, Kf

        x_nodes = g.coords_nd()
        u_x = truth(x_nodes)
        # fixed grid
        dm = contrast_from_velocity(velocity_on_grid(data["x"], data["z"], data["v"], g), v0, omega, g.w_damp)
        K = build_green_kernel_fft_2d(g.nx, g.nz, g.dx_nd, g.dz_nd, k0, complex_dtype=jnp.complex128)
        Ku, f = apply(K, dm, x_nodes)
        res_fixed = np.linalg.norm(u_x - Ku) / np.linalg.norm(f)
        rows.append((ppw, res_fixed, g.nx, g.nz))
        print(f"  ppw {ppw:>4g}  grid {g.nx:>4} x {g.nz:<4}  residual of the truth: {100 * res_fixed:7.3f} %",
              flush=True)

    out = a.out or os.path.join(ROOT, "Evaluation", f"consistency_{a.case}_f{a.freq:g}.npy")
    np.save(out, np.array(rows))
    print(out)


if __name__ == "__main__":
    main()
