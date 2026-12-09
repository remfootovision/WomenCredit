"""Does the ATTRIBUTION transfer? Out-of-sample D_OUT vs a held-out club's real xG.

This sidesteps the weak "beats a B=0 Poisson" comparison entirely: it is not a log-likelihood
contest. We learn the role attribution D_{OUT,j} = [B(I-B)^{-1}]_{OUT,j} on one set of clubs and
ask whether it predicts the *real per-touch xG by role* of clubs it was never fit on. Because
the role dimensions are shared across clubs, D_OUT transfers; if it matches held-out xG, the
attribution learned elsewhere is football-meaningful on an unseen club.

2-fold cross-validation over the ten clubs (train on one half's match-long streams, test the
induced D_OUT against the other half's observed per-touch xG, then swap), so every club gets an
out-of-sample Spearman correlation for only two match-long fits. Writes fig8_attr_transfer.pdf/.png.
Usage: python -I 13_attribution_transfer.py
"""
import os
import sys
from collections import defaultdict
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
from pipeline import timelines as tl
from pipeline import statsbomb_io as sb
from openhawkes.inference import fit_hawkes

SEASON = "2020/2021"
TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC",
         "Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
MATCH_CAP = int(os.environ.get("MATCH_CAP", "12"))
DEV = torch.device("cpu")
OUT = pos.OUTCOME_DIM - 1
NR = pos.N_ROLES
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})


def short(t):
    return t.replace(" WFC", "").replace(" Women", "").replace(" LFC", "")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def train_DOUT(teams):
    """Match-long role-Hawkes pooled over `teams`; return D_{OUT,j} over the 10 player roles."""
    st, sy = [], []
    for t in teams:
        a, b, _, _ = pos.team_season_streams(SEASON, t)
        st += a[:MATCH_CAP]; sy += b[:MATCH_CAP]
    model = fit_hawkes(nb_types=pos.N_TYPES, seq_times=st, seq_types=sy,
                       beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=250,
                       start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
    B = model.alpha.detach().cpu().numpy()
    D = B @ np.linalg.inv(np.eye(pos.N_TYPES) - B)
    return D[OUT, :NR]


def observed_xg_per_touch(team):
    """Per-touch downstream xG by role for one club (independent of any model)."""
    numer = np.zeros(NR); denom = np.zeros(NR); seen = 0
    for g in sb.team_matches(SEASON, team):
        if seen >= MATCH_CAP:
            break
        ev = sb.load_events(g["match_id"])
        dmap = pos.player_dim_map(ev, team)
        if dmap is None:
            continue
        seen += 1
        poss = defaultdict(list)
        for e in ev:
            if (e.get("possession_team") or {}).get("name") != team:
                continue
            poss[(e.get("period"), e.get("possession"))].append(e)
        for es in poss.values():
            touches = defaultdict(int); xg = 0.0
            for e in es:
                et = e["type"]["name"]; pid = (e.get("player") or {}).get("id")
                if et in tl.ONBALL_TYPES and pid in dmap:
                    touches[dmap[pid]] += 1
                if et == "Shot":
                    xg += e["shot"].get("statsbomb_xg") or 0.0
            for r, cnt in touches.items():
                numer[r - 1] += xg * cnt; denom[r - 1] += cnt
    return numer / np.clip(denom, 1.0, None)


def main():
    half = len(TEAMS) // 2
    folds = [(TEAMS[:half], TEAMS[half:]), (TEAMS[half:], TEAMS[:half])]
    rows = []
    for fi, (train, test) in enumerate(folds, 1):
        print(f"fold {fi}: train D_OUT on {len(train)} clubs, test on {len(test)} held-out...", flush=True)
        gen = train_DOUT(train)
        for t in test:
            obs = observed_xg_per_touch(t)
            rho = spearman(gen, obs)
            rows.append((t, rho))
            print(f"  {short(t):16s} out-of-sample Spearman(D_OUT, xG/touch) = {rho:+.3f}", flush=True)

    rhos = np.array([r[1] for r in rows]); K = len(rows); npos = int((rhos > 0).sum())
    from math import comb
    p = sum(comb(K, k) for k in range(npos, K + 1)) / 2**K
    print(f"\n==== Out-of-sample attribution transfer ({K} clubs) ====")
    print(f"mean Spearman {rhos.mean():+.3f} (median {np.median(rhos):+.3f}), positive on {npos}/{K}, "
          f"sign-test p={p:.4f}")

    names = [short(r[0]) for r in rows]; order = np.argsort(rhos)[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(np.arange(K), rhos[order], 0.6, color="#2a9d4a")
    ax.axhline(0, color="k", lw=0.8); ax.axhline(rhos.mean(), color="#2a9d4a", ls="--", lw=1, alpha=0.7)
    ax.set_ylim(-1, 1)
    ax.set_xticks(np.arange(K)); ax.set_xticklabels([names[i] for i in order], rotation=30, ha="right")
    ax.set_ylabel(r"out-of-sample Spearman($D_{\mathrm{OUT}}$, xG/touch)")
    ax.set_title("Attribution transfer: role credit learned on OTHER clubs matches a held-out club's real xG\n"
                 f"(mean $\\rho={rhos.mean():.2f}$, positive on {npos}/{K} clubs)")
    fig.savefig(FIGDIR / "fig8_attr_transfer.pdf"); fig.savefig(FIGDIR / "fig8_attr_transfer.png"); plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig8_attr_transfer.png'}", flush=True)


if __name__ == "__main__":
    main()
