"""Library of simulated epidemics (the "ground truth" world).

Ground truth is a stochastic, two-group SIR chain-binomial model with
assortative mixing, group-specific susceptibility, a time-varying intervention
that reduces transmission, under-reporting and over-dispersed case counts.

The models in model.py use a *single-group* SIR structure, so the mechanistic
part is deliberately misspecified (heterogeneity cannot be encoded in the ODE),
which mirrors the motivation in the project description.
"""
import numpy as np

N_POP = 50_000          # total population
T = 60                  # simulated days
T_OBS = 30              # days observed before forecasting
GROUP_W = np.array([0.6, 0.4])
RAMP_DAYS = 5.0         # intervention ramps from 0 to 1 over 5 days
NB_K = 20.0             # true over-dispersion of reported counts

SETTINGS = {
    # in-distribution parameter ranges
    "train": dict(R0=(1.5, 3.5), D=(4.0, 8.0), assort=(0.2, 0.8), t_int=(8, 24),
                  eta=(0.2, 0.7), rho=(0.3, 0.8), i0=(5, 40), sus=(0.6, 1.4)),
    # out-of-distribution: faster, more clustered epidemics, later intervention
    "shift": dict(R0=(3.0, 4.5), D=(3.0, 5.0), assort=(0.85, 0.98), t_int=(16, 28),
                  eta=(0.2, 0.7), rho=(0.3, 0.8), i0=(5, 40), sus=(0.4, 0.7)),
}


def draw_params(n, rng, setting="train"):
    P = SETTINGS[setting]
    u = lambda k: rng.uniform(*P[k], size=n)
    D = u("D")
    return dict(beta=u("R0") / D, gamma=1.0 / D, assort=u("assort"), t_int=u("t_int"),
                eta=u("eta"), rho=u("rho"), i0=u("i0"), sus=u("sus"))


def schedule(t_int, T=T):
    """Intervention intensity u(t) in [0,1]; the control input of the models."""
    t = np.arange(T)[None, :]
    return np.clip((t - t_int[:, None]) / RAMP_DAYS, 0.0, 1.0)


def simulate(n, rng, setting="train", params=None, eta_override=None):
    """Return dict with observed counts y (n,T), true infections inc (n,T),
    intervention schedule u (n,T) and the parameters used."""
    p = params if params is not None else draw_params(n, rng, setting)
    u = schedule(p["t_int"])
    eta = p["eta"] if eta_override is None else np.full(n, float(eta_override))
    Ng = N_POP * GROUP_W[None, :]
    I = np.maximum(np.round(p["i0"][:, None] * GROUP_W[None, :]), 1.0)
    S = Ng - I
    s = np.stack([np.ones(n), p["sus"]], axis=1)
    a = p["assort"][:, None]
    p_rec = 1.0 - np.exp(-p["gamma"])
    inc = np.zeros((n, T))
    for t in range(T):
        prev = I / Ng
        force = a * prev + (1 - a) * (prev @ GROUP_W)[:, None]
        lam = (p["beta"] * (1 - eta * u[:, t]))[:, None] * s * force
        new = rng.binomial(S.astype(np.int64), 1.0 - np.exp(-lam))
        rec = rng.binomial(I.astype(np.int64), p_rec[:, None])
        S, I = S - new, I + new - rec
        inc[:, t] = new.sum(1)
    mean = p["rho"][:, None] * inc
    y = rng.poisson(rng.gamma(NB_K, np.maximum(mean, 1e-9) / NB_K))
    return dict(y=y.astype(np.float32), inc=inc, u=u.astype(np.float32), params=p)


def make_mask(n, rng, miss=0.15):
    """Irregular surveillance: ~15% of observed-window days are missing."""
    return (rng.random((n, T_OBS)) > miss).astype(np.float32)


def counterfactual_truth(params, rng, reps=30):
    """Expected reported cases over the forecast window if the intervention
    had never happened (eta = 0), averaged over stochastic replicates."""
    n = len(params["beta"])
    out = np.zeros(n)
    for _ in range(reps):
        sim = simulate(n, rng, params=params, eta_override=0.0)
        out += (params["rho"][:, None] * sim["inc"][:, T_OBS:]).sum(1)
    return out / reps
