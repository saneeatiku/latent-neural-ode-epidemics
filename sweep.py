"""Sensitivity of the neural-correction penalty lambda (physics regulariser).

    python sweep.py train 0.5      # train one value
    python sweep.py select         # pick lambda on a VALIDATION set (seed 150), copy to checkpoints/latent.pkl

Selection uses validation CRPS only; the test sets are untouched.
"""
import sys, json, shutil
import numpy as np, jax, jax.numpy as jnp
import sim, model, train, evaluate

LAMS = [0.0, 0.05, 0.5, 5.0]

if sys.argv[1] == "train":
    lam = float(sys.argv[2])
    y, u = train.library(train.N_LIB, seed=1)
    p = train.fit(lambda P, b, k: model.elbo_loss(P, b, k, use_nn=True, lam_res=lam),
                  model.init_latent(jax.random.PRNGKey(0)), y, u, train.STEPS, train.BATCH, train.LR,
                  log=f"results/train_log_lam{lam}.json", label=f"lam={lam}")
    train.save(p, f"latent_lam{lam}")
else:
    rng = np.random.default_rng(150)
    d = sim.simulate(200, rng); mask = sim.make_mask(200, rng)
    out = {}
    for lam in LAMS:
        p = train.load(f"latent_lam{lam}")
        m = evaluate.latent_means(p, d["y"], mask, d["u"], True, 150)
        met = evaluate.metrics(m, d["y"], None, None, float(np.exp(p["logk"])), rng)
        g2 = float(np.mean([float(model.rollout(model.encode(p["enc"], d["y"][i, :30], mask[i], d["u"][i])[0],
                                               d["u"][i], p["phi"], True)[1]) for i in range(50)]))
        out[str(lam)] = dict(val_crps=float(met["crps"].mean()), val_total_err=float(np.median(met["total_err"])),
                             val_cov90=float(met["cov90"].mean()), rms_correction=float(np.sqrt(g2)))
    best = min(out, key=lambda k: out[k]["val_crps"])
    out["selected_lambda"] = float(best)
    json.dump(out, open("results/lambda_sweep.json", "w"), indent=1)
    shutil.copy(f"checkpoints/latent_lam{best}.pkl", "checkpoints/latent.pkl")
    print(json.dumps(out, indent=1))
