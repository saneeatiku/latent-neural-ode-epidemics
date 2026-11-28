"""Create figures and results/results.md from results/results.json and results/examples_*.npz."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim import T_OBS, T

R = json.load(open("results/results.json"))
NAMES = {"classical_sir": "Classical SIR (per-epidemic MAP)", "latent_ode": "Latent ODE + neural correction",
         "latent_ode_no_nn": "Latent ODE (mechanistic only)", "data_only_net": "Data-only network"}
COL = {"classical_sir": "#d55e00", "latent_ode": "#0072b2", "latent_ode_no_nn": "#56b4e9", "data_only_net": "#999999"}

# ---- table ----
def fmt(d, k):
    v = d.get(k)
    return "n/a" if v is None else f"{v['value']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
lines = []
for s, title in (("train", "In-distribution test epidemics (n=300)"), ("shift", "Shifted test epidemics (n=300)")):
    lines += [f"**{title}**", "", "| Method | Total-cases error (median) | CRPS (mean) | 90% coverage | Counterfactual error (median) |",
              "|---|---|---|---|---|"]
    for m in NAMES:
        d = R[s][m]
        lines.append(f"| {NAMES[m]} | {fmt(d,'total_err')} | {fmt(d,'crps')} | {fmt(d,'cov90')} | {fmt(d,'cf_err')} |")
    lines.append("")
lines += ["**Few-shot adaptation to the shifted setting (latent ODE; K = simulated epidemics from the new setting)**", "",
          "| Setting | Total-cases error | CRPS | 90% coverage |", "|---|---|---|---|"]
for k, d in R["fewshot_shift"].items():
    lines.append(f"| {k.replace('_', ' ')} | {fmt(d,'total_err')} | {fmt(d,'crps')} | {fmt(d,'cov90')} |")
open("results/results.md", "w").write("\n".join(lines) + "\n")

# ---- forecast fan charts ----
ex = np.load("results/examples_train.npz")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
days = np.arange(T)
for i, ax in enumerate(axs):
    y, m = ex["y"][i], ex["mask"][i]
    lat = ex["latent_ode"][i]
    lo, hi, med = np.percentile(lat, 5, axis=0), np.percentile(lat, 95, axis=0), np.median(lat, axis=0)
    ax.fill_between(days, lo, hi, color=COL["latent_ode"], alpha=0.25, label="Latent ODE 90% band (parameter uncertainty)")
    ax.plot(days, med, color=COL["latent_ode"], lw=1.6, label="Latent ODE median")
    ax.plot(days, ex["classical_sir"][i, 0], color=COL["classical_sir"], lw=1.4, ls="--", label="Classical SIR")
    ax.plot(days[T_OBS:], ex["data_only_net"][i, 0, T_OBS:], color=COL["data_only_net"], lw=1.2, ls=":", label="Data-only net")
    ax.scatter(days[:T_OBS][m > 0], y[:T_OBS][m > 0], s=10, c="k", label="Observed")
    ax.scatter(days[:T_OBS][m == 0], y[:T_OBS][m == 0], s=10, facecolors="none", edgecolors="k", label="Missing day (not seen)")
    ax.scatter(days[T_OBS:], y[T_OBS:], s=10, c="#cc0000", label="Held-out future")
    ax.axvline(T_OBS - 0.5, color="grey", lw=0.8)
    ax.set_xlabel("day"); ax.set_title(f"Test epidemic {i+1}", fontsize=10)
axs[0].set_ylabel("reported cases per day")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig("results/fig_forecasts.png", dpi=150); plt.close(fig)

# ---- metric bars ----
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, (key, title) in zip(axs, (("total_err", "Total-cases error (lower better)"), ("crps", "CRPS (lower better)"),
                                  ("cov90", "90% interval coverage (target 0.90)"))):
    w = 0.2
    for j, m in enumerate(NAMES):
        v = [R[s][m][key]["value"] for s in ("train", "shift")]
        e = [[R[s][m][key]["value"] - R[s][m][key]["lo"] for s in ("train", "shift")],
             [R[s][m][key]["hi"] - R[s][m][key]["value"] for s in ("train", "shift")]]
        ax.bar(np.arange(2) + (j - 1.5) * w, v, w, yerr=e, color=COL[m], label=NAMES[m], capsize=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["in-distribution", "shifted"]); ax.set_title(title, fontsize=10)
    if key == "cov90": ax.axhline(0.9, color="k", lw=0.8, ls="--")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig("results/fig_metrics.png", dpi=150); plt.close(fig)

# ---- few-shot ----
fs = R["fewshot_shift"]; Ks = [8, 32, 128]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
for ax, (key, title) in zip(axs, (("total_err", "Total-cases error"), ("crps", "CRPS"))):
    ax.plot(Ks, [fs[f"finetune_K{k}"][key]["value"] for k in Ks], "o-", color=COL["latent_ode"], label="fine-tune pretrained")
    ax.plot(Ks, [fs[f"scratch_K{k}"][key]["value"] for k in Ks], "s-", color="#cc7000", label="train from scratch")
    ax.axhline(fs["zero_shot"][key]["value"], color="grey", ls="--", label="zero-shot (no adaptation)")
    ax.set_xscale("log", base=2); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
    ax.set_xlabel("K simulated epidemics from new setting"); ax.set_title(title, fontsize=10)
axs[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("results/fig_fewshot.png", dpi=150); plt.close(fig)
print("ok")
