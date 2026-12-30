"""
The Green-integral (Lippmann-Schwinger) residual loss, and the Optax
trunk-parameter optimizer/LR schedule used to minimize it.
"""

import optax, jax.numpy as jnp

from .precond import apply_filter_cols
from .lippmann_schwinger import green_apply_batch


# ============================================================
# Green integral loss
# ============================================================

class GreenIntegralLoss:
    """
    Empirical Green-integral loss:

        J = || B_theta c - f ||_2^2 / N_q ,

    or, with the spectral filter W (training.use_precond = True),

        J = || F^-1[ W F[B_theta c - f] ] ||_2^2 / N_q .
    """

    def __init__(self, precond_W=None):
        self.precond_W = precond_W

    def __call__(
        self,
        model,
        model_vars,
        state,
        batch_indices=None,
        iteration=0,
        aux_state=None,
    ):
        # u_sc(x) = sum_j c_j varphi_j(x; theta^n) on the GI grid.
        u_sc = model.apply(model_vars, state.coords_gi)

        # Reshape [N_gi, 1] complex to the GI grid.
        grid_shape = state.grid_shape or (state.nz_gi, state.nx_gi)

        Us_c = u_sc.reshape(grid_shape)

        # G[u_sc] via FFT with the precomputed kernel F[g_0]
        Uhat_c = state.lisch_operator_complex(
            Us_c=Us_c,
            w_damp=(0,) * len(grid_shape),
        )

        # Lippmann-Schwinger residual = B c - f.
        diff_c = u_sc - Uhat_c

        if self.precond_W is not None:
            diff_c = apply_filter_cols(diff_c, self.precond_W, grid_shape)

        loss = jnp.mean(jnp.abs(diff_c) ** 2)

        return loss, aux_state


# ============================================================
# Loss factory
# ============================================================

def build_loss(config=None, custom_loss_fn=None, precond_W=None):
    """
    The model is trained with the Green-integral (Lippmann-Schwinger)
    residual, optionally weighted by the spectral filter precond_W.
    """
    return GreenIntegralLoss(precond_W=precond_W)


# ============================================================
# Main optimizer builder
# ============================================================

TRUNK_OPTIMIZERS = ("adam", "soap")


def build_optimizer(
    trunk_optimizer: str = "adam",
    lr: float = 1e-3,
    soap_precond_every: int = 10,
    **kwargs,
):
    """
    Trunk-optimizer factory: "adam" (default) or "soap" (SOAP, see soap.py).
    `lr` may be a float or an Optax schedule.
    """

    if trunk_optimizer == "adam":
        return "optax", optax.adam(lr)
    if trunk_optimizer == "soap":
        from .soap import soap
        return "optax", soap(lr, precond_every=int(soap_precond_every))
    raise ValueError(
        f"Unknown trunk_optimizer {trunk_optimizer!r}; use one of {TRUNK_OPTIMIZERS}."
    )


# ============================================================
# Learning-rate schedule helper for Optax
# ============================================================

def build_lr_schedule(
    lr: float = 1e-3,
    decay_steps: int = 1000,
    decay_rate: float = 0.9,
):
    """
    Exponential-decay learning-rate schedule (always applied -- there is no
    constant-LR option).
    """

    return optax.exponential_decay(
        init_value=lr,
        transition_steps=decay_steps,
        decay_rate=decay_rate,
        staircase=False,
    )
