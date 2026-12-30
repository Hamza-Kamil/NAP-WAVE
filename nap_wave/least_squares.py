"""
Variable-projection coefficient solve: for fixed theta, c is recovered by
the regularized normal equations (B^*B + mu I) c = B^*f, B = Phi - G[Phi].
"""

import jax, jax.numpy as jnp
from .lippmann_schwinger import (
    green_apply_batch,
)
from .precond import apply_filter_cols


# ============================================================
# LS regularization schedule
# ============================================================

def get_ls_reg(
    iteration: int,
    total_iterations: int,
    ls_reg_start: float = 1e-3,
    ls_reg_end: float = 1e-6,
):
    """
    Damping mu for the LS solve (B^*B + mu I)c = B^*f.
    mu decays exponentially from ls_reg_start to ls_reg_end.
    """

    t = min(1.0, max(0.0, iteration / max(1, total_iterations)))

    reg = ls_reg_start * (ls_reg_end / ls_reg_start) ** t

    return float(reg)


# ============================================================
# Update coefficient parameters in Flax model_vars
# ============================================================

def assign_coefficients_to_model_vars(model_vars, c_complex):
    """Return a new model_vars with updated coeff_real/coeff_imag."""

    params = dict(model_vars["params"])
    params["coeff_real"] = jnp.real(c_complex)
    params["coeff_imag"] = jnp.imag(c_complex)

    return {"params": params}


# ============================================================
# Fused, JIT-compiled LS core
# ============================================================

def make_jitted_ls_core(model, problem, column_batch, precond_W=None):
    """Return a jit-compiled solve(model_vars, reg) -> c, fusing basis
    build + column-batched Green-integral assembly + ridge LS solve.
    With the spectral filter precond_W, B and f are filtered first, so c
    minimizes ||F^-1[W F[B c - f]]||^2 + mu ||c||^2."""

    grid_shape = problem.grid_shape or (problem.nz_gi, problem.nx_gi)
    coords = problem.coords_gi
    b = problem.GI_rhs_c
    G0_fft = problem.G0_fft
    GI_scale_c = problem.GI_scale_c
    n_gi = coords.shape[0]

    def assemble(model_vars, Phi, coords_y, scale, kernel):
        """B = Phi(x) - K[scale Phi(y)], column batch by column batch."""
        Phi_y = Phi if coords_y is None else model.apply(model_vars, coords_y, return_basis=True)
        n_basis = Phi.shape[1]
        B_gi_blocks = []
        for start in range(0, n_basis, column_batch):
            end = min(start + column_batch, n_basis)
            Bcols = end - start

            Phi_batch_grid = Phi_y[:, start:end].T.reshape(
                (Bcols,) + tuple(grid_shape),
            )

            KPhi_batch_grid = green_apply_batch(
                Us_batch_c=Phi_batch_grid,
                GI_scale_c=scale,
                G0_kernel_fft=kernel,
                grid_shape=grid_shape,
                w_damp=(0,) * len(grid_shape),
            )

            KPhi_batch = KPhi_batch_grid.reshape(Bcols, n_gi).T
            B_gi_blocks.append(Phi[:, start:end] - KPhi_batch)
        return jnp.concatenate(B_gi_blocks, axis=1)

    @jax.jit
    def solve(model_vars, reg):
        Phi = model.apply(
            model_vars,
            coords,
            return_basis=True,
        )

        B_gi = assemble(model_vars, Phi, None, GI_scale_c, G0_fft)
        b_gi = b

        if precond_W is not None:
            B_gi = apply_filter_cols(B_gi, precond_W, grid_shape)
            b_gi = apply_filter_cols(b_gi.reshape(n_gi, -1), precond_W, grid_shape)

        n_unknowns = B_gi.shape[1]
        BHB = B_gi.conj().T @ B_gi
        BHb = B_gi.conj().T @ b_gi
        eye = jnp.eye(n_unknowns, dtype=B_gi.dtype)

        # reg is a traced arg here
        BHB_reg = BHB + reg * eye

        L = jnp.linalg.cholesky(BHB_reg)
        y = jax.scipy.linalg.solve_triangular(L, BHb, lower=True)
        c = jax.scipy.linalg.solve_triangular(
            L.conj().T, y, lower=False,
        ).reshape(-1)

        return c

    return solve
