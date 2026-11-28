# Physics-informed latent neural ODEs for epidemic forecasting with interventions

A small, fully reproducible simulation study (JAX, CPU-only) of a **neural-dynamical epidemic model**: a latent ODE whose state is made of interpretable SIR compartments, with an **intervention as an explicit control input**, a **bounded neural correction** for what a single-group ODE cannot represent, and a **variational encoder** that maps partially observed, irregularly sampled case counts to a posterior over epidemiological parameters. The model is trained once on a library of simulated epidemics and then used for probabilistic forecasting and counterfactual questions.

This is an exploratory study of one idea, not a claim that it beats classical models. **Section 3 says plainly where it helps and where it does not.**

![forecasts](results/fig_forecasts.png)
*Three held-out epidemics. The model sees only days 0-29 (open circles = missing days); red points are the held-out future. The blue band is parameter uncertainty only. Epidemic 3 shows a miss: the future falls below the forecast.*

## 1. Setup

**Ground truth (`sim.py`)** is deliberately *more complex than the model*: a stochastic two-group chain-binomial SIR with assortative mixing and group-specific susceptibility, a ramped intervention that reduces transmission, under-reporting, and over-dispersed (negative-binomial) counts. Population 50,000, 60 days; the model observes days 0-29 (about 15% of days randomly missing), and the intervention schedule is known. This makes the single-group mechanistic ODE **misspecified**, which is the situation that motivates adding a learned correction.

**Model (`model.py`)**
- Latent state `(S, I, R, C)` with fractions of the population and cumulative incidence `C`.
- Force of infection `beta * (1 - eta * u(t)) * S * I * (1 + g)`, where `u(t)` is the intervention (control input) and `g = 0.5 * tanh(MLP(S, I, u, t))` is a bounded neural correction.
- Physics-informed regulariser: `lambda * mean(g^2)` keeps the dynamics close to mechanistic SIR.
- Encoder: MLP over (observed counts, missingness mask, intervention schedule) -> Gaussian posterior over `theta = (log beta, log gamma, logit rho, logit eta, logit I0)`; Gaussian priors; trained with a negative-ELBO and the reparameterisation trick.
- Observation model: negative binomial with reporting rate `rho` and learned dispersion.
- RK4 integration (`dt = 0.5` day) with `jax.lax.scan`.

**Baselines (`baselines.py`)**
1. *Classical SIR*: same mechanistic decoder with the correction off, fitted to each epidemic separately by MAP (same priors, observed window only, and **given the true dispersion**, so it has an advantage).
2. *Data-only network*: MLP from the observed window and intervention schedule to the next 30 days (negative-binomial head). No mechanism, so it cannot answer counterfactuals.
3. *Ablation*: the latent ODE with no neural correction.

**Metrics (forecast window = days 30-59)**: median relative error of total cases; CRPS of daily counts (scaled by mean daily cases); coverage of the central 90% predictive interval; and **counterfactual error**, which compares the predicted total under "no intervention" with the simulator's expected total with the intervention switched off. 95% bootstrap intervals over test epidemics are shown in brackets.

## 2. Results

**In-distribution test epidemics (n=300)**

| Method | Total-cases error (median) | CRPS (mean) | 90% coverage | Counterfactual error (median) |
|---|---|---|---|---|
| Classical SIR (per-epidemic MAP) | 0.226 [0.200, 0.256] | 0.289 [0.271, 0.310] | 0.629 [0.604, 0.654] | 0.290 [0.265, 0.329] |
| Latent ODE + neural correction | 0.219 [0.195, 0.246] | 0.309 [0.284, 0.335] | 0.865 [0.844, 0.884] | 0.322 [0.295, 0.358] |
| Latent ODE (mechanistic only) | 0.226 [0.185, 0.259] | 0.308 [0.285, 0.337] | 0.865 [0.841, 0.884] | 0.338 [0.296, 0.388] |
| Data-only network | 0.218 [0.188, 0.247] | 0.294 [0.273, 0.317] | 0.874 [0.854, 0.892] | n/a |

**Shifted test epidemics (n=300)**

| Method | Total-cases error (median) | CRPS (mean) | 90% coverage | Counterfactual error (median) |
|---|---|---|---|---|
| Classical SIR (per-epidemic MAP) | 0.322 [0.292, 0.358] | 0.367 [0.347, 0.393] | 0.624 [0.591, 0.659] | 0.545 [0.483, 0.593] |
| Latent ODE + neural correction | 0.365 [0.334, 0.396] | 0.404 [0.369, 0.448] | 0.700 [0.666, 0.731] | 0.591 [0.553, 0.643] |
| Latent ODE (mechanistic only) | 0.356 [0.320, 0.391] | 0.399 [0.369, 0.434] | 0.709 [0.675, 0.741] | 0.594 [0.555, 0.653] |
| Data-only network | 0.358 [0.321, 0.399] | 0.466 [0.406, 0.532] | 0.724 [0.693, 0.756] | n/a |

**Few-shot adaptation to the shifted setting (latent ODE; K = simulated epidemics from the new setting)**

| Setting | Total-cases error | CRPS | 90% coverage |
|---|---|---|---|
| zero shot | 0.368 [0.335, 0.413] | 0.416 [0.363, 0.502] | 0.694 [0.656, 0.728] |
| finetune K8 | 0.347 [0.303, 0.403] | 0.380 [0.355, 0.406] | 0.743 [0.714, 0.772] |
| scratch K8 | 0.597 [0.481, 0.652] | 1.052 [0.709, 1.619] | 0.525 [0.492, 0.558] |
| finetune K32 | 0.354 [0.318, 0.392] | 0.411 [0.368, 0.462] | 0.795 [0.769, 0.820] |
| scratch K32 | 0.525 [0.469, 0.589] | 0.853 [0.684, 1.084] | 0.542 [0.514, 0.573] |
| finetune K128 | 0.265 [0.234, 0.314] | 0.352 [0.327, 0.384] | 0.837 [0.814, 0.858] |
| scratch K128 | 0.444 [0.380, 0.561] | 0.652 [0.559, 0.778] | 0.601 [0.571, 0.627] |


![metrics](results/fig_metrics.png)

![fewshot](results/fig_fewshot.png)

## 3. What this does and does not show

**Where the latent ODE helps**
- **Calibration.** In-distribution, the latent models reach about 0.87 coverage for a nominal 90% interval, while per-epidemic classical fits reach about 0.63. Classical point-estimate fits give overly precise predictions, which is the failure mode the amortised posterior is meant to fix.
- **Few-shot adaptation.** Under a distribution shift, fine-tuning the pretrained model on a handful of simulated epidemics from the new setting beats training from scratch by a wide margin at every K. Gains over zero-shot are modest at K = 8-32 and clearer at K = 128.
- **Counterfactuals.** The latent ODE can answer "what if there had been no intervention" at all, unlike the data-only network. It does not answer them *better* than the classical fit (see below).

**Where it does not**
- **Accuracy.** Point forecasts and CRPS are not better than the classical SIR fit, and under distribution shift the classical fit is the most accurate method. In-distribution, the data-only network matches the latent ODE.
- **The neural correction.** In this setting it gives **no measurable benefit**: with-versus-without differences sit inside the bootstrap intervals. A sweep of the regulariser strength `lambda` (validation set only; `results/lambda_sweep.json`) changed the average size of the correction from about 1% to 7% of the force of infection with small differences in validation CRPS. An earlier, stronger penalty (`lambda = 5`) had effectively switched the correction off, so this sweep was needed to test it fairly.
- **Shift.** Under shift all methods under-cover (0.62-0.72).

**Limitations**
- Everything is simulated, and the ground truth is only mildly more complex than the model. The correction might matter more under stronger misspecification (network or agent-based dynamics).
- A single training seed per model; results could shift with other seeds.
- The classical baseline is given the true dispersion and the same prior as the encoder. The counterfactual "truth" is the simulator itself.
- R0 and the intervention effect are weakly identifiable from early data. I did not study identifiability here.

## 3b. Related work
Neural ODEs (Chen et al., NeurIPS 2018); physics-informed neural networks (Raissi et al., J. Comput. Phys. 2019); the SIR model (Kermack & McKendrick, 1927); and SIR-INN, a hybrid framework trained on synthetic epidemic scenarios (arXiv:2506.03897).

## 4. Reproduce

```bash
pip install -r requirements.txt           # tested with jax 0.12.1, optax 0.2.9, Python 3.12
python train.py latent_nonn dataonly      # under a minute on one CPU core
for lam in 0.0 0.05 0.5 5.0; do python sweep.py train $lam; done   # ~2 min each
python sweep.py select                    # picks lambda on a separate validation set
python evaluate.py                        # writes results/results.json
python make_report.py                     # figures and results/results.md
```
Trained checkpoints are included in `checkpoints/`, so you can run `evaluate.py` directly. Seeds are fixed, but results can differ slightly across JAX versions.

## 5. Next steps
- Stronger misspecification: an agent-based or network simulator as ground truth.
- A richer posterior (normalising flow) and an explicit identifiability study.
- Several training seeds, and hierarchical pooling across regions.
- Real surveillance data with held-out intervention periods.

## Files
`sim.py` simulator | `model.py` latent ODE | `baselines.py` | `train.py` | `sweep.py` | `evaluate.py` | `make_report.py` | `results/` | `checkpoints/`
