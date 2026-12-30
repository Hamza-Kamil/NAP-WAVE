"""
Spectral-filter preconditioning of the Green-integral loss (training.use_precond).

The Lippmann-Schwinger residual r = u - G[u] - f is weighted in Fourier space
on the GI grid (2D or 3D) by

    W(k) = sqrt(1 + B (1 - |k|^2/k0^2)^2)  for |k| <= k0,    W(k) = 1 otherwise,

with k0 the background wavenumber. The weighted norm ||F^-1[W F[r]]|| is
equivalent to the L2 norm (1 <= W <= sqrt(1 + B)): it penalizes residual
components that vary more slowly than the background wave and leaves the rest
unchanged. The same filter is applied in the least-squares coefficient solve.
B is either given (training.precond_B) or "auto": the balancing value of the
spectral-filter paper (eq. 28), computed once at initialization from the
residual spectrum at u_s = 0 (the Born field).
"""

import numpy as np, jax.numpy as jnp


# ============================================================
# Filter
# ============================================================

def k2_grid(grid_shape, spacing):
    """|k|^2 on the (unshifted) FFT frequencies of the GI grid."""
    freqs = [2.0 * np.pi * np.fft.fftfreq(n, d) for n, d in zip(grid_shape, spacing)]
    mesh = np.meshgrid(*freqs, indexing="ij")
    return sum(m ** 2 for m in mesh)


def filter_from_B(grid_shape, spacing, k0, B):
    """W(k) on the GI grid for a given B."""
    K2 = k2_grid(grid_shape, spacing)
    W = np.where(K2 <= k0 ** 2, np.sqrt(1.0 + B * (1.0 - K2 / k0 ** 2) ** 2), 1.0)
    return W


def apply_filter_cols(M, W, grid_shape):
    """M [n_gi, m] columns -> F^-1[W F[M]] column by column (same shape)."""
    ndim = len(grid_shape)
    m = M.shape[1]
    axes = tuple(range(-ndim, 0))
    Fk = jnp.fft.fftn(M.T.reshape((m,) + tuple(grid_shape)), axes=axes) * W[None]
    return jnp.fft.ifftn(Fk, axes=axes).reshape(m, -1).T


# ============================================================
# Automatic filter strength
# ============================================================

def balancing_B(L, grid_shape, spacing, k0):
    """
    Balancing filter strength of the spectral-filter paper (eq. 28) from the
    residual power spectrum L (unshifted FFT layout) at u_s = 0, i.e. of the
    Born field -f. Over the disc |k| <= k0, the GI term and the reinstated PDE
    term of the filtered loss sum_disc (1 + B P) L carry equal energy:

        B sum_disc P L = sum_disc L   =>   B = sum_disc L / sum_disc P L,   P = (1 - |k|^2/k0^2)^2.
    """
    K2 = k2_grid(grid_shape, spacing)
    disc = K2 <= k0 ** 2
    P = (1.0 - K2 / k0 ** 2) ** 2
    denom = float((P[disc] * L[disc]).sum())
    if denom <= 0.0:
        return 1.0
    return float(L[disc].sum() / denom)
