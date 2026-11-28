"""Evaluate all methods on held-out epidemics.

    python evaluate.py

Metrics (forecast window = days 30-59, using only days 0-29 as input):
  total_err : |median predicted total - observed total| / observed total
  crps      : daily CRPS of the predictive distribution / mean daily cases
  cov90     : fraction of days inside the central 90% predictive interval
  cf_err    : error of the predicted "no intervention" total vs the simulator's
              expected total with the intervention switched off (counterfactual)
"""
import json
import numpy as np, jax, jax.numpy as jnp
import sim, model, baselines, train
from sim import T, T_OBS

S_SAMPLES, N_TEST = 64, 300


def nb_counts(rng, mean, k=sim.NB_K):
    return rng.poisson(rng.gamma(k, np.maximum(mean, 1e-9) / k))


def crps_samples(x, y):
    """x: (n, S, D) samples, y: (n, D) -> (n, D) CRPS."""
    t1 = np.abs(x - y[:, None, :]).mean(1)
    t2 = np.zeros_like(t1)
    for i in range(x.shape[0]):
        xi = x[i].T                                     # (D, S)
        t2[i] = np.abs(xi[:, :, None] - xi[:, None, :]).mean((1, 2))
    return t1 - 0.5 * t2


def metrics(means, y, cf_means, cf_truth, k, rng):
    """means: (n, S, T) expected cases per sample; y: (n, T) observed."""
    n, S, _ = means.shape
    fut = means[:, :, T_OBS:]
    if S == 1:
        fut = np.repeat(fut, S_SAMPLES, axis=1)
    counts = nb_counts(rng, fut, k)
    yf = y[:, T_OBS:]
    tot = np.median(means[:, :, T_OBS:].sum(-1), axis=1)
    out = dict(total_err=np.abs(tot - yf.sum(1)) / yf.sum(1),
               crps=crps_samples(counts, yf).mean(1) / yf.mean(1),
               cov90=((yf >= np.percentile(counts, 5, axis=1)) & (yf <= np.percentile(counts, 95, axis=1))).mean(1))
    if cf_means is not None:
        cf = np.median(cf_means[:, :, T_OBS:].sum(-1), axis=1)
        out["cf_err"] = np.abs(cf - cf_truth) / cf_truth
    return out


def summarise(m, rng, B=1000):
    res = {}
    for key, v in m.items():
        stat = np.median if key in ("total_err", "cf_err") else np.mean
        boots = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
        res[key] = dict(value=float(stat(v)), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
    return res


def latent_means(params, y, mask, u, use_nn, seed, u_override=None):
    f = jax.jit(jax.vmap(lambda a, m, b, k, uo: model.predict(params, a[:T_OBS], m, b, k, S_SAMPLES, use_nn, uo)))
    keys = jax.random.split(jax.random.PRNGKey(seed), y.shape[0])
    uo = u if u_override is None else u_override
    return np.asarray(f(jnp.array(y), jnp.array(mask), jnp.array(u), keys, jnp.array(uo)))


def evaluate_setting(setting, seed, models):
    rng = np.random.default_rng(seed)
    d = sim.simulate(N_TEST, rng, setting)
    mask = sim.make_mask(N_TEST, rng)
    y, u = d["y"], d["u"]
    zeros = np.zeros_like(u)
    cf_truth = sim.counterfactual_truth(d["params"], rng)
    out, store = {}, {}

    # classical per-epidemic MAP SIR
    th = baselines.classical_fit(jnp.array(y[:, :T_OBS]), jnp.array(mask), jnp.array(u))
    cm = np.asarray(baselines.classical_predict(th, jnp.array(u)))[:, None, :]
    cf = np.asarray(baselines.classical_predict(th, jnp.array(u), jnp.array(zeros)))[:, None, :]
    out["classical_sir"] = metrics(cm, y, cf, cf_truth, sim.NB_K, rng); store["classical_sir"] = cm

    # latent neural ODE (with / without the neural correction)
    for name, use_nn in (("latent_ode", True), ("latent_ode_no_nn", False)):
        p = train.load("latent" if use_nn else "latent_nonn")
        m = latent_means(p, y, mask, u, use_nn, seed)
        c = latent_means(p, y, mask, u, use_nn, seed, u_override=zeros)
        out[name] = metrics(m, y, c, cf_truth, float(np.exp(p["logk"])), rng); store[name] = m

    # data-only network
    p = train.load("dataonly")
    fm = np.asarray(jax.vmap(lambda a, m, b: baselines.dataonly_mean(p, a[:T_OBS], m, b))(
        jnp.array(y), jnp.array(mask), jnp.array(u)))
    full = np.concatenate([np.zeros((N_TEST, T_OBS)), fm], axis=1)[:, None, :]
    out["data_only_net"] = metrics(full, y, None, None, float(np.exp(p["logk"])), rng); store["data_only_net"] = full
    np.savez(f"results/examples_{setting}.npz", y=y[:6], mask=mask[:6], **{k: v[:6] for k, v in store.items()})
    return {k: summarise(v, rng) for k, v in out.items()}


def fewshot(seed=300):
    """Adapt to the shifted setting from K simulated epidemics of that setting."""
    rng = np.random.default_rng(seed)
    d = sim.simulate(N_TEST, rng, "shift"); mask = sim.make_mask(N_TEST, rng)
    y, u = d["y"], d["u"]
    res = {}
    pre = train.load("latent")
    m = latent_means(pre, y, mask, u, True, seed)
    res["zero_shot"] = summarise(metrics(m, y, None, None, float(np.exp(pre["logk"])), rng), rng)
    for K in (8, 32, 128):
        yk, uk = train.library(K, seed=500 + K, setting="shift")
        loss = lambda P, b, k: model.elbo_loss(P, b, k, use_nn=True)
        ft = train.fit(loss, pre, yk, uk, 300, min(K, 64), 5e-4, label=f"finetune K={K}")
        sc = train.fit(loss, model.init_latent(jax.random.PRNGKey(7)), yk, uk, 300, min(K, 64), 2e-3, label=f"scratch K={K}")
        for tag, P in (("finetune", ft), ("scratch", sc)):
            m = latent_means(P, y, mask, u, True, seed)
            res[f"{tag}_K{K}"] = summarise(metrics(m, y, None, None, float(np.exp(P["logk"])), rng), rng)
    return res


if __name__ == "__main__":
    results = {s: evaluate_setting(s, seed, None) for s, seed in (("train", 100), ("shift", 200))}
    results["fewshot_shift"] = fewshot()
    json.dump(results, open("results/results.json", "w"), indent=1)
    print(json.dumps({s: {k: {m: round(v["value"], 3) for m, v in d.items()} for k, d in r.items()}
                      for s, r in results.items()}, indent=1))
