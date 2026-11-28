"""Baselines.

1. Classical SIR: the *same* mechanistic decoder with the neural correction
   switched off, fitted separately to every epidemic by MAP (same priors as
   the encoder, observed window only). It is given the true NB dispersion.
2. Data-only network: an MLP that maps the observed window + intervention
   schedule straight to the next 30 days of cases (negative-binomial head),
   with no mechanistic structure and no explicit intervention pathway.
"""
import jax, jax.numpy as jnp, optax, numpy as np
import model
from sim import T, T_OBS, NB_K

TRUE_LOGK = float(np.log(NB_K))


def _neg_log_post(theta, y_obs, mask, u):
    mean, _ = model.rollout(theta, u, None, use_nn=False)
    ll = jnp.sum(mask * model.nb_logpmf(y_obs, mean[:T_OBS], TRUE_LOGK))
    prior = jnp.sum((theta - model.PRIOR_MU) ** 2 / (2 * model.PRIOR_SD ** 2))
    return -ll + prior


def classical_fit(y_obs, mask, u, steps=1200, lr=0.05):
    """MAP fit for a batch of epidemics. Returns thetas (n, 5)."""
    n = y_obs.shape[0]
    theta = jnp.tile(model.PRIOR_MU, (n, 1))
    opt = optax.adam(lr)
    state = opt.init(theta)
    vg = jax.vmap(jax.value_and_grad(_neg_log_post))

    @jax.jit
    def run(theta, state):
        def body(c, _):
            th, st = c
            _, g = vg(th, y_obs, mask, u)
            upd, st = opt.update(g, st)
            return (optax.apply_updates(th, upd), st), None
        (theta, state), _ = jax.lax.scan(body, (theta, state), None, length=steps)
        return theta
    return run(theta, state)


def classical_predict(thetas, u, u_override=None):
    uu = u if u_override is None else u_override
    return jax.vmap(lambda th, ui: model.rollout(th, ui, None, use_nn=False)[0])(thetas, uu)


# ---------- data-only network ----------
def init_dataonly(key, hidden=128):
    return dict(net=model.init_mlp(key, [2 * T_OBS + T, hidden, hidden, T - T_OBS], last_scale=0.1),
                logk=jnp.array(TRUE_LOGK - 0.5, dtype=jnp.float32))


def dataonly_mean(params, y_obs, mask, u):
    x = jnp.concatenate([jnp.log1p(y_obs) * mask / 5.0, mask, u])
    return jnp.exp(model.mlp(params["net"], x) + jnp.log1p(jnp.sum(y_obs * mask) / jnp.maximum(mask.sum(), 1.0)))


def dataonly_loss(params, batch, key=None):
    y, mask, u = batch
    mean = jax.vmap(lambda a, m, b: dataonly_mean(params, a[:T_OBS], m, b))(y, mask, u)
    ll = model.nb_logpmf(y[:, T_OBS:], mean, params["logk"])
    return -jnp.mean(ll)
