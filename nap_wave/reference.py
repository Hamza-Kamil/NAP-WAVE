"""Reference scattered field, computed at run time from the velocity model (never stored).

The medium is the tapered contrast of the Green-integral grid, so the reference and the Green-integral
problem describe the same physics; the solver is the optimal 9-point FD stencil with PML on the GI grid
refined FD_REFINE (= 2) times, or more so that it has at least MIN_FD_PPW points per wavelength (see fd_helmholtz.py).
"""

import numpy as np

from .fd_helmholtz import fd_reference_data, FD_REFINE

MIN_FD_PPW = 24     # the FD reference resolves at least this many points per background wavelength


def reference_field(geom, dm, source_phys, frequency, v0, verbosity=1, dm_fn=None):
    """Complex scattered field [nz_inner * nx_inner] (z slow) at the interior GI nodes for one point
    source (sx, sz) in physical units. dm_fn (geometry.contrast_function): the medium is sampled at the FD nodes
    from the velocity model itself; else the GI-grid contrast dm is interpolated."""
    src = np.asarray(source_phys, dtype=np.float64).reshape(1, 2)
    # FD at >= MIN_FD_PPW points per background wavelength whatever the GI grid (L = wavelength: ppw = 1 / h_nd)
    refine = max(FD_REFINE, int(np.ceil(MIN_FD_PPW * max(geom.dx_nd, geom.dz_nd) - 1e-9)))
    return fd_reference_data(geom, dm, src, frequency, v0, verbosity=verbosity, dm_fn=dm_fn, refine=refine)[0]
