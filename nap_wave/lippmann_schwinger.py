"""
Free-space Green's function g0 (outgoing Hankel H_0^(2) in 2D,
exp(-i k0 r)/(4 pi r) in 3D) and the FFT-accelerated Green integral operator.

Quadrature of the Green integral: the truncated-kernel method (Vico, Greengard &
Ferrando, J. Comput. Phys. 323 (2016) 191-203): g0 is truncated beyond the grid
diameter, its Fourier transform is used in closed form, and the convolution is
done by FFT on a padded grid. Spectrally accurate for smooth contrasts (the
midpoint rule of v1.0.0, with its h^2 error, was removed).
"""

import numpy as np, scipy.special as sp, jax.numpy as jnp
from scipy.fft import next_fast_len


# ============================================================
# Background free-space field (2D and 3D)
# ============================================================

def compute_u0(
    coords,
    source,
    v0,
    omega,
    factor=1.0,
    real_dtype=jnp.float32,
    cell=None,
):
    """
    Background free-space Helmholtz field U0, dispatched on dim = len(source):
        2D: U0(x) = factor * (i/4) H_0^{(2)}(k0 |x - xs|).
        3D: U0(x) = factor * exp(-i k0 |x - xs|) / (4 pi |x - xs|).
    coords: [N, dim], source: [dim]. Returns [N, 2] = [Re(U0), Im(U0)].

    cell = (spacing per coordinate, in the order of the coords columns): the coords are Green-integral quadrature
    nodes, each standing for its cell. At the node whose cell contains the source (|x - xs| < spacing / 2 in every
    direction) the point value is replaced by the average of U0 over that cell (midpoint sub-grid): U0 is singular at
    the source, so the point value there depends on how close the source is to the node (unbounded on a node) and
    spoils the right-hand side K[U0]. Elsewhere the point value is kept. cell=None: point values (r clipped at 1e-9).
    """

    coords_np = np.asarray(coords)
    source_np = np.asarray(source, dtype=np.float64)
    dim = source_np.shape[0]

    diff = coords_np[:, :dim] - source_np[None, :dim]
    r = np.sqrt(np.sum(diff ** 2, axis=1, keepdims=True))
    r_safe = np.maximum(r, 1e-9)
    k0 = omega / v0

    def field(rr):
        if dim == 2:
            return factor * (1j / 4.0) * sp.hankel2(0, k0 * rr)
        return factor * np.exp(-1j * k0 * rr) / (4.0 * np.pi * rr)

    if dim not in (2, 3):
        raise ValueError(f"compute_u0 supports source dim 2 or 3, got {dim}.")
    U0_np = field(r_safe)

    if cell is not None:
        h = np.asarray(cell, dtype=np.float64)[:dim]
        n_sub = 64 if dim == 2 else 16                      # 64^2 / 16^3 midpoints per cell
        t = (np.arange(n_sub) + 0.5) / n_sub - 0.5
        sub = np.stack(np.meshgrid(*[t * hi for hi in h], indexing="ij"), -1).reshape(-1, dim)
        own = np.all(np.abs(diff) < 0.5 * h[None, :], axis=1)
        for i in np.nonzero(own)[0]:                         # one node (a few if the source is on a cell edge)
            rr = np.maximum(np.linalg.norm(diff[i][None, :] + sub, axis=1), 1e-12)
            U0_np[i, 0] = np.mean(field(rr))

    U0 = np.concatenate(
        [
            np.real(U0_np),
            np.imag(U0_np),
        ],
        axis=1,
    )

    return jnp.asarray(U0, dtype=real_dtype)



# ============================================================
# Green kernel FFT
# ============================================================

def build_green_kernel_fft_2d(
    nx,
    nz,
    dx,
    dz,
    k0,
    real_dtype=jnp.float32,
    complex_dtype=jnp.complex64,
):
    """
    FFT of the 2D free-space Green kernel (truncated-kernel quadrature) on its padded grid.
    """
    G0_fft, _ = build_truncated_kernel_fft(
        grid_shape=(nz, nx),
        spacing=(dz, dx),
        kernel_ft=lambda s, radius: truncated_kernel_ft_2d(s, k0, radius),
        complex_dtype=complex_dtype,
    )
    return G0_fft


# ============================================================
# Lippmann-Schwinger operator
# ============================================================

def green_apply_2d(
    dm,
    U0,
    Us,
    omega,
    W,
    nz,
    nx,
    G0_kernel_fft,
    GI_scale_c=None,
    w_damp=(0, 0),
):
    """
    Apply the Lippmann-Schwinger Green integral:
        Uhat_s = G0 * [-omega^2 dm (U0 + Us)] W.
    dm: [N,1]/[N] contrast; U0, Us: [N,2] real/imag. Returns [N,2].
    """

    complex_dtype = G0_kernel_fft.dtype

    if GI_scale_c is None:
        dm_c = dm.reshape(nz, nx).astype(complex_dtype)
        GI_scale_c = dm_c * (-omega**2 * W)
    else:
        GI_scale_c = GI_scale_c.astype(complex_dtype)

    return green_apply(
        U0=U0,
        Us=Us,
        GI_scale_c=GI_scale_c,
        G0_kernel_fft=G0_kernel_fft,
        grid_shape=(nz, nx),
        w_damp=w_damp,
    )


# ============================================================================
# N-D GENERIC Green-integral machinery (2D and 3D)
# ============================================================================

def to_complex_grid(U_ri, grid_shape):
    """U_ri [N,2] (real, imag) -> complex array reshaped to grid_shape
    (any number of axes)."""
    Uc = U_ri[:, 0] + 1j * U_ri[:, 1]
    return Uc.reshape(grid_shape)


def from_complex_grid(Uc):
    """Complex grid of any shape -> flat [N,2] (real, imag)."""
    Uc_flat = Uc.reshape(-1)
    return jnp.stack([jnp.real(Uc_flat), jnp.imag(Uc_flat)], axis=-1)


def pad_complex_grid(f, padded_shape, orig_shape):
    """Center-pad a complex grid f from orig_shape to padded_shape. 
    Returns (f_pad, starts)."""
    pad_width = []
    starts = []
    for Ni, ni in zip(padded_shape, orig_shape):
        p0 = (Ni - ni) // 2
        p1 = Ni - ni - p0
        pad_width.append((p0, p1))
        starts.append(p0)
    f_pad = jnp.pad(f, pad_width=tuple(pad_width), mode="constant", constant_values=0)
    return f_pad, tuple(starts)


def pad_complex_batch(f, padded_shape, orig_shape):
    """Center-pad a batch f [B, *orig_shape] to [B, *padded_shape]."""
    pad_width = [(0, 0)]
    starts = []
    for Ni, ni in zip(padded_shape, orig_shape):
        p0 = (Ni - ni) // 2
        p1 = Ni - ni - p0
        pad_width.append((p0, p1))
        starts.append(p0)
    f_pad = jnp.pad(f, pad_width=tuple(pad_width), mode="constant", constant_values=0)
    return f_pad, tuple(starts)


def build_green_kernel_fft(grid_shape, spacing, kernel_ft, real_dtype=jnp.float64, complex_dtype=jnp.complex128):
    """
    Generic N-D free-space Green kernel FFT (truncated-kernel quadrature): kernel_ft(s, radius) is the closed-form
    transform of the truncated kernel (truncated_kernel_ft_2d / _3d). Returns (G0_kernel_fft, padded_shape).
    """
    return build_truncated_kernel_fft(grid_shape, spacing, kernel_ft, complex_dtype=complex_dtype)


# ============================================================================
# Truncated-kernel quadrature (2D and 3D)
# ============================================================================

def truncated_kernel_pad_shape(grid_shape, spacing):
    """
    Padded grid of the truncated kernel: on every axis the period is at least
    the grid extent plus the truncation radius (1.01 x grid diameter), so the
    periodic FFT convolution equals the free-space one on the grid.
    Returns (padded_shape, radius).
    """
    extents = [(n - 1) * d for n, d in zip(grid_shape, spacing)]
    radius = 1.01 * float(np.sqrt(sum(e ** 2 for e in extents)))
    padded_shape = tuple(
        next_fast_len(max(2 * n - 1, int(np.ceil((e + radius) / d)) + 2))
        for n, d, e in zip(grid_shape, spacing, extents)
    )
    return padded_shape, radius


def truncated_kernel_ft_2d(s, k0, radius):
    """
    Fourier transform of g0 = (i/4) H_0^(2)(k0 r) truncated to r < radius, at
    radial frequency s (closed form). The singularity at s = k0 is removable;
    points within 1e-3 / radius of it are averaged from both sides.
    """
    def ft(q):
        num = (
            1.0
            - 0.5j * np.pi * radius * q * sp.j1(radius * q) * sp.hankel2(0, k0 * radius)
            + 0.5j * np.pi * radius * k0 * sp.j0(radius * q) * sp.hankel2(1, k0 * radius)
        )
        return -num / (q ** 2 - k0 ** 2)

    s = np.asarray(s, dtype=np.float64)
    near = np.abs(s - k0) * radius < 1e-3
    out = ft(np.where(near, k0 + 2e-3 / radius, s))
    if np.any(near):
        d = 2e-3 / radius
        out[near] = 0.5 * (ft(s[near] + d) + ft(s[near] - d))
    return out


def truncated_kernel_ft_3d(s, k0, radius):
    """
    Fourier transform of g0 = exp(-i k0 r) / (4 pi r) truncated to r < radius,
    at radial frequency s (closed form, stable at s = 0 and s = k0).
    """
    s = np.asarray(s, dtype=np.float64)

    def phi(a):
        # (exp(i a R) - 1) / a, with its series for small a R.
        small = np.abs(a * radius) < 1e-6
        safe_a = np.where(small, 1.0, a)
        return np.where(
            small,
            1j * radius * (1.0 + 0.5j * a * radius),
            (np.exp(1j * a * radius) - 1.0) / safe_a,
        )

    I = -0.5 * (phi(s - k0) - phi(-(s + k0)))
    F0 = (np.exp(-1j * k0 * radius) * (1.0 + 1j * k0 * radius) - 1.0) / k0 ** 2
    return np.where(s == 0.0, F0, I / np.where(s == 0.0, 1.0, s))


def build_truncated_kernel_fft(grid_shape, spacing, kernel_ft, complex_dtype=jnp.complex128):
    """
    FFT kernel of the truncated-kernel quadrature on its padded grid: the
    closed-form transform sampled at the FFT frequencies, divided by the cell
    size (the contrast weights GI_scale_c already contain it).
    Returns (G0_kernel_fft, padded_shape).
    """
    padded_shape, radius = truncated_kernel_pad_shape(grid_shape, spacing)
    freqs = [2.0 * np.pi * np.fft.fftfreq(N, d) for N, d in zip(padded_shape, spacing)]
    mesh = np.meshgrid(*freqs, indexing="ij")
    s = np.sqrt(sum(m ** 2 for m in mesh))
    cell = float(np.prod(spacing))
    K = np.asarray(kernel_ft(s, radius), dtype=np.complex128) / cell
    return jnp.asarray(K, dtype=complex_dtype), padded_shape


def green_apply(U0, Us, GI_scale_c, G0_kernel_fft, grid_shape, w_damp=None):
    """
    N-D generalization of green_apply_2d (real/imag [N,2] I/O).
    """
    ndim = len(grid_shape)
    if w_damp is None:
        w_damp = (0,) * ndim

    complex_dtype = G0_kernel_fft.dtype

    U0_c = to_complex_grid(U0, grid_shape).astype(complex_dtype)
    Us_c = to_complex_grid(Us, grid_shape).astype(complex_dtype)

    f = GI_scale_c.astype(complex_dtype) * (U0_c + Us_c)

    padded_shape = G0_kernel_fft.shape
    f_pad, starts = pad_complex_grid(f, padded_shape, grid_shape)

    axes = tuple(range(-ndim, 0))
    Fk = jnp.fft.fftn(f_pad, axes=axes)
    U_pad = jnp.fft.ifftn(G0_kernel_fft * Fk, axes=axes)

    slices = tuple(
        slice(s + w, s + n - w) for s, n, w in zip(starts, grid_shape, w_damp)
    )
    Uhat = U_pad[slices]

    return from_complex_grid(Uhat)


def green_apply_complex(U0_c, Us_c, GI_scale_c, G0_kernel_fft, grid_shape, w_damp=None):
    """Fast complex-valued Lippmann-Schwinger operator."""
    ndim = len(grid_shape)
    if w_damp is None:
        w_damp = (0,) * ndim

    f = GI_scale_c * (U0_c + Us_c)

    padded_shape = G0_kernel_fft.shape
    f_pad, starts = pad_complex_grid(f, padded_shape, grid_shape)

    axes = tuple(range(-ndim, 0))
    Fk = jnp.fft.fftn(f_pad, axes=axes)
    U_pad = jnp.fft.ifftn(G0_kernel_fft * Fk, axes=axes)

    slices = tuple(
        slice(s + w, s + n - w) for s, n, w in zip(starts, grid_shape, w_damp)
    )
    Uhat = U_pad[slices]

    return Uhat.reshape(-1, 1)


def green_apply_batch(
    Us_batch_c, GI_scale_c, G0_kernel_fft, grid_shape, w_damp=None,
):
    """
    Batched LS-column-assembly operator used by least_squares.py.
    Us_batch_c: [B, *grid_shape] complex. Returns [B, prod(grid_shape)]
    """
    if not jnp.iscomplexobj(Us_batch_c):
        raise TypeError("Us_batch_c must be a complex JAX array.")

    ndim = len(grid_shape)
    if w_damp is None:
        w_damp = (0,) * ndim

    complex_dtype = Us_batch_c.dtype

    F_theta = GI_scale_c.astype(complex_dtype)[None, ...] * Us_batch_c

    padded_shape = G0_kernel_fft.shape
    F_theta_pad, starts = pad_complex_batch(F_theta, padded_shape, grid_shape)

    axes = tuple(range(-ndim, 0))
    Fk = jnp.fft.fftn(F_theta_pad, axes=axes)
    G0_fft = G0_kernel_fft.astype(complex_dtype)
    Fk_times_G = Fk * G0_fft[None, ...]
    U_pad = jnp.fft.ifftn(Fk_times_G, axes=axes)

    slices = (slice(None),) + tuple(
        slice(s + w, s + n - w) for s, n, w in zip(starts, grid_shape, w_damp)
    )
    Uhat = U_pad[slices]

    return Uhat.reshape(Us_batch_c.shape[0], -1)





