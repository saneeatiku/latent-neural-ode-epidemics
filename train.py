"""Train the models on a simulated library of epidemics.

    python train.py                # trains latent, latent_nonn, dataonly
"""
import json, pickle, time, sys, os
import jax, jax.numpy as jnp, numpy as np, optax
import sim, model, baselines

N_LIB, STEPS, BATCH, LR = 6000, 4000, 128, 2e-3
os.makedirs("checkpoints", exist_ok=True)


def library(n, seed, setting="train"):
    rng = np.random.default_rng(seed)
    d = sim.simulate(n, rng, setting)
    return jnp.array(d["y"]), jnp.array(d["u"])


def fit(loss_fn, params, y, u, steps, batch, lr, seed=0, log=None, label=""):
    opt = optax.chain(optax.clip_by_global_norm(5.0),
                      optax.adam(optax.cosine_decay_schedule(lr, steps)))
    state = opt.init(params)
    n = y.shape[0]

    @jax.jit
    def step(params, state, key):
        k1, k2, k3 = jax.random.split(key, 3)
        idx = jax.random.randint(k1, (batch,), 0, n)
        mask = (jax.random.uniform(k2, (batch, sim.T_OBS)) > 0.15).astype(jnp.float32)
        loss, g = jax.value_and_grad(loss_fn)(params, (y[idx], mask, u[idx]), k3)
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, loss

    key = jax.random.PRNGKey(seed)
    t0, hist = time.time(), []
    for i in range(steps):
        key, k = jax.random.split(key)
        params, state, loss = step(params, state, k)
        if i % 250 == 0 or i == steps - 1:
            hist.append((i, float(loss)))
            print(f"[{label}] step {i:5d} loss {float(loss):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    if log is not None:
        json.dump(hist, open(log, "w"))
    return params


def save(params, name):
    pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(f"checkpoints/{name}.pkl", "wb"))


def load(name):
    return jax.tree_util.tree_map(jnp.asarray, pickle.load(open(f"checkpoints/{name}.pkl", "rb")))


if __name__ == "__main__":
    which = sys.argv[1:] or ["latent", "latent_nonn", "dataonly"]
    y, u = library(N_LIB, seed=1)
    if "latent" in which:
        p = fit(lambda P, b, k: model.elbo_loss(P, b, k, use_nn=True), model.init_latent(jax.random.PRNGKey(0)),
                y, u, STEPS, BATCH, LR, log="results/train_log_latent.json", label="latent")
        save(p, "latent")
    if "latent_nonn" in which:
        p = fit(lambda P, b, k: model.elbo_loss(P, b, k, use_nn=False), model.init_latent(jax.random.PRNGKey(0)),
                y, u, STEPS, BATCH, LR, log="results/train_log_latent_nonn.json", label="latent_nonn")
        save(p, "latent_nonn")
    if "dataonly" in which:
        p = fit(baselines.dataonly_loss, baselines.init_dataonly(jax.random.PRNGKey(0)),
                y, u, STEPS, BATCH, LR, log="results/train_log_dataonly.json", label="dataonly")
        save(p, "dataonly")
