"""Does TACTICAL STYLE distance explain how well the attribution transfers?

Idea #1 (the only one with real new-result potential, caveat n=10): the per-club
out-of-sample attribution agreement (fig8) ranges 0.29..0.92. Is a club where the borrowed
role-credit agrees *less* a club whose playing style is *further* from the clubs it was fit on?

We build per-club style indicators from StatsBomb (possession/passing/pressing), z-score them,
define a Euclidean style distance between clubs, and test two things:

  (A) 10-point, tied to fig8: for each held-out club, correlate its 2-fold attribution Spearman
      with its mean style distance to the 5 training clubs of its fold. Expect NEGATIVE.
  (B) 90-point pairwise (more power): fit a single-club D_OUT for every club, Spearman it against
      every OTHER club's per-touch xG, and correlate that with the pairwise style distance.

Writes fig9_style_distance.pdf/.png. Usage: python -I 14_style_distance.py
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

STYLE_NAMES = ["passes/poss", "long-pass%", "fwd prog/pass", "directness",
               "width", "touches/match", "press height"]


def short(t):
    return t.replace(" WFC", "").replace(" Women", "").replace(" LFC", "")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def train_DOUT(teams):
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


def style_features(team):
    """Seven tactical-style indicators for one club, from its own possessions."""
    n_pass = 0; long_pass = 0; fwd_sum = 0.0; direct_sum = 0.0
    pass_y = []; n_poss = 0; n_touch = 0; n_match = 0
    rec_x = []  # pressing / recovery height
    for g in sb.team_matches(SEASON, team):
        if n_match >= MATCH_CAP:
            break
        ev = sb.load_events(g["match_id"])
        if pos.player_dim_map(ev, team) is None:
            continue
        n_match += 1
        seen_poss = set()
        for e in ev:
            own = (e.get("possession_team") or {}).get("name") == team
            et = e["type"]["name"]
            loc = e.get("location")
            if et in ("Ball Recovery", "Pressure") and own and loc:
                rec_x.append(loc[0])
            if not own:
                continue
            key = (e.get("period"), e.get("possession"))
            if key not in seen_poss:
                seen_poss.add(key); n_poss += 1
            if et in tl.ONBALL_TYPES:
                n_touch += 1
            if et == "Pass":
                p = e.get("pass") or {}
                length = p.get("length")
                end = p.get("end_location")
                if length:
                    n_pass += 1
                    if length >= 30.0:
                        long_pass += 1
                    if loc and end:
                        dx = end[0] - loc[0]
                        fwd_sum += dx
                        direct_sum += dx / max(length, 1e-6)
                        pass_y.append(loc[1])
    f = np.array([
        n_pass / max(n_poss, 1),                 # passes per possession
        long_pass / max(n_pass, 1),              # long-pass share
        fwd_sum / max(n_pass, 1),                # forward progression per pass
        direct_sum / max(n_pass, 1),             # directness (forward fraction)
        float(np.std(pass_y)) if pass_y else 0.0,  # width of use
        n_touch / max(n_match, 1),               # touches per match (dominance)
        float(np.mean(rec_x)) if rec_x else 0.0,   # pressing / recovery height
    ])
    return f


def main():
    print("computing per-club style features...", flush=True)
    F = np.array([style_features(t) for t in TEAMS])            # (10,7)
    Z = (F - F.mean(0)) / (F.std(0) + 1e-9)                      # z-score each feature
    for t, row in zip(TEAMS, F):
        print(f"  {short(t):16s} " + "  ".join(f"{v:7.2f}" for v in row), flush=True)
    Dist = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))  # (10,10) style distance

    print("\ncomputing per-club xG/touch and single-club D_OUT...", flush=True)
    xg = {t: observed_xg_per_touch(t) for t in TEAMS}
    Dsingle = {}
    for t in TEAMS:
        Dsingle[t] = train_DOUT([t])
        print(f"  fitted single-club D_OUT for {short(t)}", flush=True)

    # (B) pairwise: style distance vs attribution agreement
    pd, ps = [], []
    for i, a in enumerate(TEAMS):
        for j, b in enumerate(TEAMS):
            if i == j:
                continue
            pd.append(Dist[i, j]); ps.append(spearman(Dsingle[a], xg[b]))
    pd = np.array(pd); ps = np.array(ps)
    r_pair = pearson(pd, ps); rho_pair = spearman(pd, ps)
    # permutation p-value (shuffle agreement vs distance)
    rng = np.random.default_rng(0)
    perm = np.array([pearson(pd, rng.permutation(ps)) for _ in range(5000)])
    p_pair = float((np.abs(perm) >= abs(r_pair)).mean())

    # (A) 10-point, tied to fig8: 2-fold held-out attribution vs distance to training pool
    half = len(TEAMS) // 2
    folds = [(TEAMS[:half], TEAMS[half:]), (TEAMS[half:], TEAMS[:half])]
    held_rho = {}; held_dist = {}
    for train, test in folds:
        gen = train_DOUT(train)
        tr_idx = [TEAMS.index(t) for t in train]
        for t in test:
            held_rho[t] = spearman(gen, xg[t])
            held_dist[t] = float(np.mean([Dist[TEAMS.index(t), k] for k in tr_idx]))
    hx = np.array([held_dist[t] for t in TEAMS]); hy = np.array([held_rho[t] for t in TEAMS])
    r_held = pearson(hx, hy); rho_held = spearman(hx, hy)

    print("\n==== Idea #1: style distance vs attribution transfer ====")
    print(f"(A) 10 held-out clubs: Pearson(dist_to_pool, Spearman) = {r_held:+.3f}, "
          f"Spearman = {rho_held:+.3f}")
    print(f"(B) 90 pairwise:       Pearson(dist, agreement) = {r_pair:+.3f}, "
          f"Spearman = {rho_pair:+.3f}, perm p = {p_pair:.4f}")

    # figure: two panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.scatter(hx, hy, s=60, color="#2a9d4a", zorder=3)
    for t in TEAMS:
        ax1.annotate(short(t), (held_dist[t], held_rho[t]), fontsize=7,
                     xytext=(3, 3), textcoords="offset points")
    if len(hx) > 1:
        m, c = np.polyfit(hx, hy, 1)
        xs = np.linspace(hx.min(), hx.max(), 50); ax1.plot(xs, m * xs + c, "k--", lw=1, alpha=0.6)
    ax1.set_xlabel("style distance to training pool"); ax1.set_ylabel("held-out attribution Spearman")
    ax1.set_title(f"(A) 10 held-out clubs\nPearson $r={r_held:+.2f}$")

    ax2.scatter(pd, ps, s=22, color="#2a6fb0", alpha=0.6, zorder=3)
    m, c = np.polyfit(pd, ps, 1); xs = np.linspace(pd.min(), pd.max(), 50)
    ax2.plot(xs, m * xs + c, "k--", lw=1.2, alpha=0.7)
    ax2.set_xlabel("pairwise style distance"); ax2.set_ylabel("pairwise attribution Spearman")
    ax2.set_title(f"(B) 90 club pairs\nPearson $r={r_pair:+.2f}$, perm $p={p_pair:.3f}$")
    fig.suptitle("Does tactical style distance explain attribution transfer? (n=10 clubs)")
    fig.savefig(FIGDIR / "fig9_style_distance.pdf"); fig.savefig(FIGDIR / "fig9_style_distance.png")
    plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig9_style_distance.png'}", flush=True)


if __name__ == "__main__":
    main()
