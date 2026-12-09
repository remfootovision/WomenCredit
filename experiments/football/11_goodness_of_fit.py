"""Goodness-of-fit for the role-Hawkes by the random time-change theorem.

If the fitted model is correct, rescaling event times by the per-type compensator
Lambda_i(t) = mu_i t + sum_{k: t_k<t} alpha_{i,y_k} (1 - e^{-beta (t - t_k)})
turns each type's events into a unit-rate Poisson process, so the successive compensator
increments between type-i events (within a possession, starting from 0) are i.i.d. Exp(1).
We pool these increments over all possessions and types and compare them to Exp(1) with a
QQ-plot and a Kolmogorov-Smirnov statistic. A diagonal QQ-plot means the single-exponential
role-Hawkes captures the temporal structure; systematic curvature would flag a missing time
scale (cf. the sum-of-exponentials / Omori caveat in the Discussion).

Uses the possession-reset construction and a single shared decay beta (the clean, unambiguous
kernel normalisation of Eq. (loglik)). Writes fig_gof.pdf/.png.
Usage: python -I 11_goodness_of_fit.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(max(1, (os.cpu_count() or 2)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline import positions as pos
from openhawkes.inference import fit_hawkes

SEASON = "2020/2021"
TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC",
         "Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
PCAP = 400
DEV = torch.device("cpu")
D = pos.N_TYPES
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})


def rescaled_increments(mu, alpha, beta, st, sy):
    """Compensator increments between consecutive same-type events, pooled over possessions."""
    inc = []
    for ts, ys in zip(st, sy):
        ts = np.asarray(ts, float); ys = np.asarray(ys, int)
        if len(ts) < 2:
            continue
        last_comp = np.zeros(D)        # Lambda_i at the previous type-i event (0 at possession start)
        for k in range(len(ts)):
            t = ts[k]; i = ys[k]
            prev = ts[:k]; prevy = ys[:k]
            # Lambda_i(t) = mu_i t + sum_{j<k} alpha[i, y_j] (1 - exp(-beta (t - t_j)))
            exc = alpha[i, prevy] * (1.0 - np.exp(-beta * (t - prev)))
            Li = mu[i] * t + exc.sum()
            inc.append(max(Li - last_comp[i], 0.0))
            last_comp[i] = Li
    return np.asarray(inc)


def main():
    rng = np.random.default_rng(0)
    # Match-long construction: long observation windows per match, with many events of each
    # type -- the textbook setting for time rescaling, where the censored final interval is
    # negligible (unlike the short possession-reset sequences, where most types appear once).
    MCAP = int(os.environ.get("MCAP", "10"))
    print("loading match-long role streams...", flush=True)
    st_all, sy_all = [], []
    for t in TEAMS:
        st, sy, _, _ = pos.team_season_streams(SEASON, t)
        for s, y in zip(st[:MCAP], sy[:MCAP]):
            if len(s) > 1:
                t0 = min(s)
                st_all.append([x - t0 for x in s]); sy_all.append(list(y))
    print(f"pooled {len(st_all)} match streams; fitting single-beta match-long role-Hawkes "
          f"to convergence...", flush=True)
    # NB: time rescaling only yields Exp(1) at the MLE (where the fitted compensator integral
    # equals the event count). The match-long fit must therefore be run to convergence -- a
    # loosely-stopped fit gives a mis-scaled mean increment. We use a higher lr and many epochs.
    model = fit_hawkes(nb_types=D, seq_times=st_all, seq_types=sy_all,
                       beta_unique=True, lambda_l1=0.0, lr=2e-3,
                       max_epochs=int(os.environ.get("EPOCHS", "1500")),
                       start_plateau=5, epsilon_plateau=1e-4, log_b=True, device=DEV)
    mu = np.clip(model.mu.detach().cpu().numpy(), 1e-9, None)
    alpha = np.clip(model.alpha.detach().cpu().numpy(), 0.0, None)
    beta = float(model.beta.detach().cpu().numpy())
    print(f"  beta={beta:.3f}, rho(alpha)={np.max(np.abs(np.linalg.eigvals(alpha))):.3f}", flush=True)

    inc = rescaled_increments(mu, alpha, beta, st_all, sy_all)
    inc = inc[np.isfinite(inc)]
    n = len(inc)
    print(f"  {n} rescaled increments", flush=True)

    # KS statistic vs Exp(1): compare empirical CDF of inc to 1 - e^{-x}
    xs = np.sort(inc)
    ecdf = np.arange(1, n + 1) / n
    tcdf = 1.0 - np.exp(-xs)
    ks = float(np.max(np.abs(ecdf - tcdf)))
    mean_inc = float(inc.mean())
    print(f"  mean increment = {mean_inc:.3f} (Exp(1) -> 1.0),  KS = {ks:.3f}", flush=True)

    # QQ-plot: empirical quantiles of inc vs Exp(1) theoretical quantiles
    pp = (np.arange(1, n + 1) - 0.5) / n
    theo = -np.log(1.0 - pp)                       # Exp(1) quantile function
    fig, (axQ, axH) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    hi = float(np.quantile(theo, 0.999))
    axQ.plot([0, hi], [0, hi], color="#c2641c", lw=1.5, zorder=1, label="$y=x$ (Exp(1))")
    axQ.scatter(theo, xs, s=8, color="#3b6ea5", alpha=0.5, zorder=2)
    axQ.set_xlim(0, hi); axQ.set_ylim(0, hi)
    axQ.set_xlabel("theoretical Exp(1) quantile")
    axQ.set_ylabel("rescaled inter-event increment")
    axQ.set_title(f"Time-rescaling QQ-plot (KS$=${ks:.3f})")
    axQ.legend(frameon=False, loc="upper left")

    axH.hist(inc[inc < 6], bins=40, density=True, color="#3b6ea5", alpha=0.6)
    gx = np.linspace(0, 6, 200)
    axH.plot(gx, np.exp(-gx), color="#c2641c", lw=1.5, label="Exp(1) density")
    axH.set_xlabel("rescaled increment"); axH.set_ylabel("density")
    axH.set_title(f"n$=${n}, mean$=${mean_inc:.2f}")
    axH.legend(frameon=False)
    fig.suptitle("Goodness-of-fit: rescaled inter-event times vs Exp(1)", y=1.02)
    fig.savefig(FIGDIR / "fig_gof.pdf"); fig.savefig(FIGDIR / "fig_gof.png"); plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig_gof.png'}", flush=True)


if __name__ == "__main__":
    main()
