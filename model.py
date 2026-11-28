"""Physics-informed latent neural-ODE epidemic model (JAX).

Latent state x(t) = (S, I, R, C): interpretable SIR compartments (fractions of
the population) plus cumulative incidence C.  Dynamics are mechanistic SIR with
(i) an intervention u(t) entering as an explicit control input that scales
transmission, and (ii) a small bounded neural correction g(S, I, u, t) that
multiplies the force of infection, so the model can absorb what a single-group
ODE cannot represent (heterogeneity, behaviour).  A penalty on g keeps the
dynamics close to the mechanistic model (the physics-informed regulariser).

A variational encoder maps the *partially observed, irregularly sampled*
window of reported cases (plus the known intervention schedule) to a posterior
over interpretable parameters theta = (log beta, log gamma, logit rho,
logit eta, logit I0).  Reported cases follow a negative-binomial observation
model with reporting rate rho.
"""
import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import gammaln
import numpy as np
from sim import N_POP, T, T_OBS

SUBSTEPS = 2            # RK4 steps per day (dt = 0.5 d)
EPS = 0.5               # bound on the neural multiplier: |g| <= EPS
logit = lambda p: np.log(p / (1 - p))

PRIOR_MU = jnp.array([np.log(0.5), np.log(1 / 6), 0.0, logit(0.45), np.log(2e-4 / (1 - 2e-4))],
                     dtype=jnp.float32)
PRIOR_SD = jnp.array([0.7, 0.4, 1.0, 1.0, 1.0], dtype=jnp.float32)
TGRID = jnp.arange(T, dtype=jnp.float32)


# ---------- small MLP helpers ----------
def init_mlp(key, sizes, last_scale=1.0):
    params = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        scale = (1.0 / np.sqrt(m)) * (last_scale if i == len(sizes) - 2 else 1.0)
        params.append((jax.random.normal(k, (m, n)) * scale, jnp.zeros(n)))
    return params


def mlp(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b


# ---------- mechanistic + neural decoder ----------
def rollout(theta, u_arr, phi, use_nn=True):
    """Integrate the latent ODE. Returns expected reported cases per day (T,)
    and the mean squared neural correction (physics regulariser)."""
    beta, gamma = jnp.exp(theta[0]), jnp.exp(theta[1])
    rho, eta, i0 = jax.nn.sigmoid(theta[2]), jax.nn.sigmoid(theta[3]), jax.nn.sigmoid(theta[4])

    def g_fn(x, t, u):
        if use_nn:
            z = jnp.array([x[0], 20.0 * x[1], u, t / T])
            return EPS * jnp.tanh(mlp(phi, z)[0])
        return 0.0

    def f(x, t):
        S, I = x[0], x[1]
        u = jnp.interp(t, TGRID, u_arr)
        inf = beta * (1.0 - eta * u) * S * I * (1.0 + g_fn(x, t, u))
        return jnp.array([-inf, inf - gamma * I, gamma * I, inf])

    dt = 1.0 / SUBSTEPS

    def step(x, t):
        u = jnp.interp(t, TGRID, u_arr)
        g = g_fn(x, t, u)
        k1 = f(x, t)
        k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(x + dt * k3, t + dt)
        xn = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return xn, (xn[3], g ** 2)

    x0 = jnp.array([1.0 - i0, i0, 0.0, 0.0])
    ts = jnp.arange(T * SUBSTEPS, dtype=jnp.float32) * dt
    _, (Cs, g2) = lax.scan(step, x0, ts)
    C = jnp.concatenate([jnp.zeros(1), Cs[SUBSTEPS - 1::SUBSTEPS]])
    mean = rho * jnp.diff(C) * N_POP
    return jnp.maximum(mean, 1e-6), jnp.mean(g2)


def nb_logpmf(y, mean, logk):
    k = jnp.exp(logk)
    return (gammaln(y + k) - gammaln(k) - gammaln(y + 1.0)
            + k * (logk - jnp.log(k + mean)) + y * (jnp.log(mean) - jnp.log(k + mean)))


# ---------- encoder ----------
def encode(enc, y_obs, mask, u_arr):
    """y_obs: (T_OBS,) reported counts, mask: (T_OBS,) 1 if observed."""
    x = jnp.concatenate([jnp.log1p(y_obs) * mask / 5.0, mask, u_arr])
    out = mlp(enc, x)
    mu = PRIOR_MU + PRIOR_SD * out[:5]
    logsig = jnp.clip(jnp.log(PRIOR_SD) + out[5:] - 2.0, -6.0, 0.5)
    return mu, logsig


def init_latent(key, hidden=64, nn_hidden=16):
    k1, k2 = jax.random.split(key)
    return dict(enc=init_mlp(k1, [2 * T_OBS + T, hidden, hidden, 10], last_scale=0.1),
                phi=init_mlp(k2, [4, nn_hidden, nn_hidden, 1], last_scale=0.01),
                logk=jnp.array(np.log(20.0), dtype=jnp.float32))


def kl_gauss(mu, logsig):
    sp = PRIOR_SD
    return jnp.sum(jnp.log(sp) - logsig + (jnp.exp(2 * logsig) + (mu - PRIOR_MU) ** 2) / (2 * sp ** 2) - 0.5)


def elbo_loss(params, batch, key, use_nn=True, lam_res=5.0):
    """Negative ELBO (per day) + physics regulariser, averaged over a batch.
    Likelihood covers the observed window (masked) AND the simulated future,
    because during training the whole simulated trajectory is available."""
    y, mask, u = batch

    def one(y_i, m_i, u_i, k):
        mu, logsig = encode(params["enc"], y_i[:T_OBS], m_i, u_i)
        theta = mu + jnp.exp(logsig) * jax.random.normal(k, (5,))
        mean, g2 = rollout(theta, u_i, params["phi"], use_nn)
        w = jnp.concatenate([m_i, jnp.ones(T - T_OBS)])
        ll = jnp.sum(w * nb_logpmf(y_i, mean, params["logk"]))
        return -(ll - kl_gauss(mu, logsig)) / T + lam_res * g2

    keys = jax.random.split(key, y.shape[0])
    return jnp.mean(jax.vmap(one)(y, mask, u, keys))


# ---------- predictive sampling ----------
def predict(params, y_obs, mask, u, key, n_samples=64, use_nn=True, u_override=None):
    """Posterior-predictive means for one epidemic: (n_samples, T)."""
    mu, logsig = encode(params["enc"], y_obs, mask, u)
    eps = jax.random.normal(key, (n_samples, 5))
    thetas = mu + jnp.exp(logsig) * eps
    u_dec = u if u_override is None else u_override
    return jax.vmap(lambda th: rollout(th, u_dec, params["phi"], use_nn)[0])(thetas)
