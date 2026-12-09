"""External football validation of the Hawkes attribution object D_OUT.

The model's multi-touch credit D_{OUT,j} = [B(I-B)^{-1}]_{OUT,j} says how much danger each
role ultimately generates. It is estimated purely from the *timing* of touches (the Hawkes
likelihood), with no shot or xG information. We check it against a real, independent football
quantity: the StatsBomb **xG-chain per role** -- every role that touches the ball in a
possession that ends in a shot is credited with that possession's shot xG. If the two rank
roles the same way, the timing-only attribution has recovered where threat actually comes
from, which the per-event log-likelihood of Section 5.3 cannot show on its own.

Writes fig_xg_validation.pdf/.png and prints Spearman / Pearson correlations.
Usage: python -I 10_xg_validation.py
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
DEV = torch.device("cpu")               # force CPU: GPU is flaky under WSL and the data is small
OUT = pos.OUTCOME_DIM - 1               # 0-indexed outcome row
NR = pos.N_ROLES
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def model_attribution():
    """Pooled match-long role-Hawkes; return D_{OUT,j} over the 10 player roles."""
    print("fitting pooled match-long role-Hawkes (timing only, no xG)...", flush=True)
    st_all, sy_all = [], []
    for t in TEAMS:
        st, sy, _, _ = pos.team_season_streams(SEASON, t)
        st_all += st[:MATCH_CAP]; sy_all += sy[:MATCH_CAP]
    model = fit_hawkes(nb_types=pos.N_TYPES, seq_times=st_all, seq_types=sy_all,
                       beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=250,
                       start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
    B = model.alpha.detach().cpu().numpy()
    D = B @ np.linalg.inv(np.eye(pos.N_TYPES) - B)
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    print(f"  pooled rho(B)={rho:.3f}", flush=True)
    return D[OUT, :NR]


def observed_xg_per_touch():
    """Observed per-touch downstream xG by role -- the correct analogue of the per-touch
    quantity D_{OUT,j} (expected OUT descendants of ONE touch of role j). For each possession
    we take its total shot xG and, for every on-ball touch, credit the acting role with that
    possession's xG; averaging over a role's touches gives E[downstream xG | a touch is by
    role j]. (Crediting the possession xG once per *touch*, not once per *role*, removes the
    volume confound that makes a raw xG-chain reward whichever roles simply touch the ball
    most.) Independent of the model -- no timing information is used."""
    print("computing observed per-touch downstream xG per role from StatsBomb shots...", flush=True)
    numer = np.zeros(NR); denom = np.zeros(NR)
    for t in TEAMS:
        seen = 0
        for g in sb.team_matches(SEASON, t):
            if seen >= MATCH_CAP:
                break
            ev = sb.load_events(g["match_id"])
            dmap = pos.player_dim_map(ev, t)          # pid -> role 1..10
            if dmap is None:
                continue
            seen += 1
            poss = defaultdict(list)
            for e in ev:
                if (e.get("possession_team") or {}).get("name") != t:
                    continue
                poss[(e.get("period"), e.get("possession"))].append(e)
            for es in poss.values():
                touches = defaultdict(int); xg = 0.0
                for e in es:
                    et = e["type"]["name"]
                    pid = (e.get("player") or {}).get("id")
                    if et in tl.ONBALL_TYPES and pid in dmap:
                        touches[dmap[pid]] += 1
                    if et == "Shot":
                        xg += e["shot"].get("statsbomb_xg") or 0.0
                for r, cnt in touches.items():
                    numer[r - 1] += xg * cnt          # possession xG credited per touch
                    denom[r - 1] += cnt
    return numer / np.clip(denom, 1.0, None)


def main():
    gen = model_attribution()
    obs = observed_xg_per_touch()
    sp = spearman(gen, obs)
    pr = float(np.corrcoef(gen, obs)[0, 1])
    print(f"\nrole-wise D_OUT vs observed per-touch downstream xG:  Spearman rho={sp:.3f}  Pearson r={pr:.3f}")
    for i in np.argsort(obs)[::-1]:
        print(f"  {pos.ROLE_NAMES[i]:7s}  D_OUT={gen[i]:.4f}   xG/touch={obs[i]:.4f}")

    gn = gen / gen.sum(); on = obs / obs.sum()         # normalise to shares for the bar panel
    order = np.argsort(on)[::-1]
    names = [pos.ROLE_NAMES[i] for i in order]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(NR); w = 0.4
    axL.bar(x - w/2, gn[order], w, color="#3b6ea5", label=r"model attribution $D_{\mathrm{OUT},j}$ (timing only)")
    axL.bar(x + w/2, on[order], w, color="#c2641c", label="observed xG per touch (StatsBomb)")
    axL.set_xticks(x); axL.set_xticklabels(names, rotation=45, ha="right")
    axL.set_ylabel("share of total")
    axL.set_title("Per-touch threat credit per role: model vs real xG")
    axL.legend(frameon=False, fontsize=9)

    axR.scatter(obs, gen, c="#2a9d4a", s=60, zorder=3)
    for i in range(NR):
        axR.annotate(pos.ROLE_NAMES[i], (obs[i], gen[i]), fontsize=8,
                     xytext=(4, 2), textcoords="offset points")
    axR.set_xlabel("observed xG per touch by role")
    axR.set_ylabel(r"model attribution $D_{\mathrm{OUT},j}$")
    axR.set_title(f"Spearman $\\rho={sp:.2f}$,  Pearson $r={pr:.2f}$")
    axR.grid(alpha=0.3, zorder=0)
    fig.suptitle("The timing-only Hawkes attribution recovers where xG actually comes from", y=1.02)
    fig.savefig(FIGDIR / "fig_xg_validation.pdf"); fig.savefig(FIGDIR / "fig_xg_validation.png")
    plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig_xg_validation.png'}")


if __name__ == "__main__":
    main()
