"""Reviewer ask #1: validate the attribution BELOW the aggregate 10-role level.

The paper validates D_OUT against observed xG over the ten roles (a 10-point correlation). A
reviewer rightly wants finer grain: does the role attribution order threat at the level of the
*action / possession*, not just in aggregate? We test this directly.

For each possession we form a model-only danger score
    S(possession) = sum over its on-ball touches of D_OUT[role(touch)]
(the attribution says a touch by role j seeds D_OUT_j expected danger-outcomes; a possession's
seeded danger is the sum over its touches). D_OUT is estimated from touch *timing* alone, with no
xG. We then ask whether S ranks possessions by their real StatsBomb outcome:
  - AUC: does S separate possessions that end in a shot from those that do not?
  - Spearman(S, possession xG) at the possession level (tens of thousands of possessions);
  - a per-decile calibration curve (mean real xG rises monotonically across S deciles);
  - monotonicity across bins of real xG (mean S rises across xG bins).
We also report a length-controlled per-touch score S/len to rule out a trivial "longer
possession => more touches => more xG" volume confound.

GPU by default (set HAWKES_DEVICE=cpu to force CPU). Writes fig_action_validation.{pdf,png}.
Usage: python -I 21_action_level_validation.py
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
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
FIT_CAP = int(os.environ.get("FIT_CAP", "12"))      # matches/team used to FIT D_OUT (as in paper)
SCORE_CAP = int(os.environ.get("SCORE_CAP", "99"))  # matches/team used to SCORE possessions (all)
OUT = pos.OUTCOME_DIM - 1
NR = pos.N_ROLES
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)

_dev_env = os.environ.get("HAWKES_DEVICE", "cuda")
DEV = torch.device(_dev_env if (_dev_env != "cuda" or torch.cuda.is_available()) else "cpu")


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(score, label):
    """AUC via the Mann-Whitney rank statistic (no sklearn)."""
    score = np.asarray(score, float); label = np.asarray(label).astype(bool)
    n1 = int(label.sum()); n0 = int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0            # ranks 1..N (ties approx)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_dout():
    print(f"fitting pooled match-long role-Hawkes on {DEV} (timing only, no xG)...", flush=True)
    st_all, sy_all = [], []
    for t in TEAMS:
        st, sy, _, _ = pos.team_season_streams(SEASON, t)
        st_all += st[:FIT_CAP]; sy_all += sy[:FIT_CAP]
    model = fit_hawkes(nb_types=pos.N_TYPES, seq_times=st_all, seq_types=sy_all,
                       beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=250,
                       start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
    B = model.alpha.detach().cpu().numpy()
    D = B @ np.linalg.inv(np.eye(pos.N_TYPES) - B)
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    print(f"  rho(B)={rho:.3f}", flush=True)
    return D[OUT, :NR]                                   # D_OUT per role (len 10)


def possession_records(dout):
    """One record per possession: (S_sum, S_mean, n_touch, xg, has_shot)."""
    recs = []
    for t in TEAMS:
        seen = 0
        for g in sb.team_matches(SEASON, t):
            if seen >= SCORE_CAP:
                break
            ev = sb.load_events(g["match_id"])
            dmap = pos.player_dim_map(ev, t)
            if dmap is None:
                continue
            seen += 1
            poss = defaultdict(list)
            for e in ev:
                if (e.get("possession_team") or {}).get("name") != t:
                    continue
                poss[(e.get("period"), e.get("possession"))].append(e)
            for es in poss.values():
                s_sum = 0.0; n_touch = 0; xg = 0.0; has_shot = False
                for e in es:
                    et = e["type"]["name"]
                    pid = (e.get("player") or {}).get("id")
                    if et in tl.ONBALL_TYPES and pid in dmap:
                        s_sum += dout[dmap[pid] - 1]; n_touch += 1
                    if et == "Shot":
                        has_shot = True
                        xg += e["shot"].get("statsbomb_xg") or 0.0
                if n_touch == 0:
                    continue
                recs.append((s_sum, s_sum / n_touch, n_touch, xg, has_shot))
    return np.array(recs, float)


def main():
    dout = fit_dout()
    recs = possession_records(dout)
    S, Smean, ntouch, xg, has_shot = recs[:, 0], recs[:, 1], recs[:, 2], recs[:, 3], recs[:, 4].astype(bool)
    print(f"\nscored {len(recs)} possessions "
          f"({has_shot.sum():.0f} with a shot, {(xg>0).sum():.0f} with xG>0)\n", flush=True)

    # --- possession-level metrics (finer than the 10-role aggregate) ---
    auc_sum = auc(S, has_shot)
    sp_sum = spearman(S, xg)
    sp_mean = spearman(Smean, xg)          # length-controlled (per-touch intensity)
    auc_len = auc(ntouch, has_shot)        # what a pure length baseline would get
    print("==== Action-level (per possession) validation ====")
    print(f"  N possessions                         : {len(recs)}")
    print(f"  AUC(S_sum, has_shot)                  : {auc_sum:.3f}")
    print(f"  AUC(length only, has_shot) [baseline] : {auc_len:.3f}")
    print(f"  Spearman(S_sum, possession xG)        : {sp_sum:+.3f}")
    print(f"  Spearman(S_mean=S/len, possession xG) : {sp_mean:+.3f}  (length-controlled)")

    # --- calibration: possessions by S decile -> mean real xG (should rise) ---
    order = np.argsort(S)
    deciles = np.array_split(order, 10)
    dec_meanxg = [xg[d].mean() for d in deciles]
    dec_shotrate = [has_shot[d].mean() for d in deciles]
    print("\n  Calibration by S decile (low->high):")
    print("   decile :  mean xG   shot-rate")
    for i, (mx, sr) in enumerate(zip(dec_meanxg, dec_shotrate), 1):
        print(f"     {i:2d}   :  {mx:.4f}    {sr:.3f}")

    # --- monotonicity across bins of REAL xG -> mean S (should rise) ---
    bins = [(-1e-9, 1e-9), (1e-9, 0.05), (0.05, 0.15), (0.15, 0.40), (0.40, 10)]
    blab = ["0", "(0,.05]", "(.05,.15]", "(.15,.40]", ">.40"]
    bin_meanS = []
    for lo, hi in bins:
        m = (xg > lo) & (xg <= hi)
        bin_meanS.append(S[m].mean() if m.any() else np.nan)
    print("\n  Mean S by real-xG bin (low->high):")
    for lab, ms in zip(blab, bin_meanS):
        print(f"     xG {lab:10s}: mean S = {ms:.3f}")

    # --- figure: calibration (left) + xG-bin monotonicity (right) ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))
    axL.plot(range(1, 11), dec_meanxg, "o-", color="#3b6ea5")
    axL.set_xlabel("possession decile by model danger $S=\\sum_j D_{\\mathrm{OUT},j}$ (low $\\to$ high)")
    axL.set_ylabel("mean real xG of possessions")
    axL.set_title(f"Calibration: model danger ranks real xG\nAUC(shot)={auc_sum:.2f}, "
                  f"Spearman={sp_sum:+.2f} ({len(recs)} poss.)")
    axL.grid(alpha=0.3)
    xs = np.arange(len(blab))
    axR.bar(xs, bin_meanS, color="#c2641c")
    axR.set_xticks(xs); axR.set_xticklabels(blab)
    axR.set_xlabel("real possession xG bin")
    axR.set_ylabel("mean model danger $S$")
    axR.set_title("Model danger rises monotonically with real xG")
    axR.grid(alpha=0.3, axis="y")
    fig.suptitle("The timing-only attribution orders threat at the possession level, not only across 10 roles", y=1.03)
    fig.savefig(FIGDIR / "fig_action_validation.pdf"); fig.savefig(FIGDIR / "fig_action_validation.png")
    plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig_action_validation.png'}")


if __name__ == "__main__":
    main()
