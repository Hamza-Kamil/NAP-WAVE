"""SOAP optimizer (Vyas et al. 2024, "SOAP: Improving and stabilizing Shampoo using Adam") as an Optax transformation.

For each 2-D parameter (weight matrix) G [m, n], SOAP keeps Shampoo's Kronecker factors L ~ E[G G^T] [m, m] and
R ~ E[G^T G] [n, n], and runs Adam in their eigenbasis: the gradient and the momentum are rotated by the eigenvectors
QL, QR, normalized by the second moment kept in the rotated basis, and rotated back. The eigenvectors are refreshed
every `precond_every` steps. 1-D parameters (biases, wavenumbers) use plain Adam. A side larger than `max_precond_dim`
is not rotated (Adam along that side). The momentum is kept in the original basis, so a refresh of the eigenvectors
needs no reprojection of it. Combine with a learning rate, e.g. optax.chain(scale_by_soap(), scale_by_learning_rate(lr)).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


class SOAPState(NamedTuple):
    count: jnp.ndarray
    per: dict


def _eigvecs(M):
    """Eigenvectors of the symmetric factor M, largest eigenvalue first."""
    _, Q = jnp.linalg.eigh(M + 1e-12 * jnp.eye(M.shape[0], dtype=M.dtype))
    return Q[:, ::-1]


def scale_by_soap(b1=0.95, b2=0.95, shampoo_beta=0.95, eps=1e-8, precond_every=10, max_precond_dim=4096):
    """SOAP update direction (no learning rate)."""

    def leaf_init(p):
        m_state, v_state = jnp.zeros_like(p), jnp.zeros_like(p)        # separate buffers (jit donation)
        if p.ndim != 2:
            return {"m": m_state, "v": v_state}
        m, n = p.shape
        dm, dn = (m if m <= max_precond_dim else 0), (n if n <= max_precond_dim else 0)
        return {"m": m_state, "v": v_state,
                "L": jnp.zeros((dm, dm), p.dtype), "R": jnp.zeros((dn, dn), p.dtype),
                "QL": jnp.eye(dm, dtype=p.dtype), "QR": jnp.eye(dn, dtype=p.dtype)}

    def init(params):
        return SOAPState(count=jnp.zeros([], jnp.int32), per=jax.tree_util.tree_map(leaf_init, params))

    def update(grads, state, params=None):
        del params
        t = state.count + 1
        bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
        first, refresh = t == 1, t % precond_every == 0

        def leaf(g, s):
            m = b1 * s["m"] + (1 - b1) * g
            if g.ndim != 2:
                v = b2 * s["v"] + (1 - b2) * g * g
                return (m / bc1) / (jnp.sqrt(v / bc2) + eps), {"m": m, "v": v}

            rot_l, rot_r = s["L"].shape[0] > 0, s["R"].shape[0] > 0       # static: which sides are rotated
            new = dict(s, m=m)
            for side, on, outer in (("L", rot_l, g @ g.T if rot_l else None),
                                    ("R", rot_r, g.T @ g if rot_r else None)):
                if on:
                    new[side] = jnp.where(first, outer, shampoo_beta * s[side] + (1 - shampoo_beta) * outer)
                    q = "Q" + side
                    new[q] = jax.lax.cond(first, lambda: _eigvecs(new[side]), lambda: s[q])

            def rotate(x):
                if rot_l:
                    x = new["QL"].T @ x
                return x @ new["QR"] if rot_r else x

            def unrotate(x):
                if rot_l:
                    x = new["QL"] @ x
                return x @ new["QR"].T if rot_r else x

            gr = rotate(g)
            v = b2 * s["v"] + (1 - b2) * gr * gr
            u = unrotate(rotate(m / bc1) / (jnp.sqrt(v / bc2) + eps))
            new["v"] = v
            for side, on in (("L", rot_l), ("R", rot_r)):
                if on:
                    q = "Q" + side
                    new[q] = jax.lax.cond(refresh, lambda: _eigvecs(new[side]), lambda: new[q])
            return u, new

        pairs = jax.tree_util.tree_map(leaf, grads, state.per)
        is_pair = lambda x: isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], dict)
        updates = jax.tree_util.tree_map(lambda pr: pr[0], pairs, is_leaf=is_pair)
        per = jax.tree_util.tree_map(lambda pr: pr[1], pairs, is_leaf=is_pair)
        return updates, SOAPState(count=t, per=per)

    return optax.GradientTransformation(init, update)


def soap(learning_rate, **kwargs):
    """SOAP with a learning rate (float or Optax schedule)."""
    return optax.chain(scale_by_soap(**kwargs), optax.scale_by_learning_rate(learning_rate))
