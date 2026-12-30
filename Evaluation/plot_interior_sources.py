"""FD scattered fields of sources inside the medium (where the contrast is not zero).

python Evaluation/plot_interior_sources.py [--case Simple_Marmousi] [--freq 8] [--ppw 12]
       [--sources 0.6 0.7 1.25 1.4 1.9 2.1] [--out FILE]
Same medium and FD solver as the run-time reference (tapered contrast of the GI grid, 9-point stencil with PML,
GI grid refined twice); the fields are shown on the interior FD nodes. Top row: velocity model with the sources,
then Re(u_s) per source; bottom row: |u_s| per source (u_s = U - U0, the scattered field).
"""
import argparse, importlib.util, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from nap_wave.geometry import gi_geometry, gi_resolution_for_ppw_xz, velocity_on_grid, contrast_from_velocity
from nap_wave.fd_helmholtz import fd_reference_data, FD_REFINE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="Simple_Marmousi")
    ap.add_argument("--freq", type=float, default=8.0)
    ap.add_argument("--ppw", type=float, default=12.0)
    ap.add_argument("--sources", type=float, nargs="+", default=[0.6, 0.7, 1.25, 1.4, 1.9, 2.1],
                    help="x1 z1 x2 z2 ... (km)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ex = os.path.join(ROOT, "Examples", a.case)
    spec = importlib.util.spec_from_file_location("cfg", os.path.join(ex, "config.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    p = mod.get_config().problem
    data = np.load(os.path.join(ex, "data.npy"), allow_pickle=True).item()
    extent, v0, omega = [float(v) for v in p.domain], float(p.v0), 2 * np.pi * a.freq
    damp = tuple(int(d) for d in p.gi_damp)
    nx, nz = gi_resolution_for_ppw_xz(extent, v0, a.freq, a.ppw, a.ppw, damp)
    geom = gi_geometry(extent, nx, nz, damp, v0, omega)
    v_full = velocity_on_grid(data["x"], data["z"], data["v"], geom)
    dm = contrast_from_velocity(v_full, v0, omega, damp)
    src = np.asarray(a.sources, dtype=float).reshape(-1, 2)

    t0 = time.perf_counter()
    us = fd_reference_data(geom, dm, src, a.freq, v0, fd_grid=True, verbosity=1)
    r = FD_REFINE
    nzf, nxf = (geom.nz_inner - 1) * r + 1, (geom.nx_inner - 1) * r + 1
    us = us.reshape(len(src), nzf, nxf)
    sz_i, sx_i = geom.interior
    xs, zs = geom.x_phys[sx_i], geom.z_phys[sz_i]
    print(f"{a.case}, {a.freq:g} Hz: GI {nx} x {nz}, FD {nxf} x {nzf} interior nodes, {len(src)} sources "
          f"({time.perf_counter() - t0:.0f}s)")
    for (sx, sz), u in zip(src, us):
        vi = v_full[np.argmin(np.abs(geom.z_phys - sz)), np.argmin(np.abs(geom.x_phys - sx))]
        print(f"  source ({sx:g}, {sz:g}) km: local v = {vi:.3f} km/s, max |u_s| = {np.abs(u).max():.3e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11})
    ns = len(src)
    fig, axs = plt.subplots(2, ns + 1, figsize=(3.6 * (ns + 1), 7.0), squeeze=False)
    ext = [xs[0], xs[-1], zs[-1], zs[0]]
    star = dict(marker="*", ms=14, mfc="gold", mec="black", mew=0.8, ls="none")
    im = axs[0, 0].imshow(v_full[sz_i, sx_i], extent=[geom.x_phys[sx_i][0], geom.x_phys[sx_i][-1],
                                                       geom.z_phys[sz_i][-1], geom.z_phys[sz_i][0]],
                          cmap="viridis", aspect="equal")
    for k, (sx, sz) in enumerate(src):
        axs[0, 0].plot(sx, sz, **star)
        axs[0, 0].annotate(f"S{k + 1}", (sx, sz), xytext=(6, -8), textcoords="offset points", fontsize=11,
                           fontweight="bold", color="white")
    axs[0, 0].set_title("Velocity (km/s) and sources", fontweight="bold")
    fig.colorbar(im, ax=axs[0, 0], fraction=0.046, pad=0.03)
    axs[1, 0].axis("off")
    for k, ((sx, sz), u) in enumerate(zip(src, us)):
        vm = float(np.percentile(np.abs(u.real), 99.5))
        for row, (field, cmap, lo, title) in enumerate(((u.real, "seismic", -vm, r"Re$(u_s)$"),
                                                        (np.abs(u), "magma", 0.0, r"$|u_s|$"))):
            ax = axs[row, k + 1]
            im = ax.imshow(field, extent=ext, cmap=cmap, vmin=lo, vmax=vm if row == 0 else float(np.percentile(field, 99.5)),
                           aspect="equal", interpolation="bicubic")
            ax.plot(sx, sz, **star)
            ax.set_title(f"S{k + 1} ({sx:g}, {sz:g}) km: {title}", fontweight="bold", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axs.ravel():
        if ax.axison:
            ax.set_xlabel("x (km)"); ax.set_ylabel("z (km)")
    fig.suptitle(f"{a.case.replace('_', ' ')}, {a.freq:g} Hz: FD scattered field of interior sources", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    out = a.out or os.path.join(ex, f"interior_sources_f{a.freq:g}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
