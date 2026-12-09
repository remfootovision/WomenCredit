"""Reviewer ask #3: sensitivity of the attribution to the output-proxy threshold.

The OUTCOME event is "ball enters the opponent box, OR a shot with StatsBomb xG >= T".
The box-entry trigger is threshold-free; T only tunes which *shots* additionally count.
We re-estimate the timing-only attribution D_OUT for T in {0.20, 0.25, 0.30} (0.25 is the
value used in the paper) and check that it still ranks the ten roles the same way against the
*fixed*, threshold-independent observed per-touch xG. If the role ordering and the
D_OUT-vs-xG rank agreement are stable across T, the attribution does not hinge on the choice.

Usage: python -I 19_threshold_sensitivity.py
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(max(1, (os.cpu_count() or 2)))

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
THRESHOLDS = [0.20, 0.25, 0.30]
MATCH_CAP = int(os.environ.get("MATCH_CAP", "12"))
DEV = torch.device("cpu")
OUT = pos.OUTCOME_DIM - 1
NR = pos.N_ROLES


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def model_attribution(threshold):
    """Pooled match-long role-Hawkes at a given xG threshold; return (D_OUT[10], n_out)."""
    tl.XG_THRESHOLD = threshold                      # live monkeypatch, read at build time
    st_all, sy_all = [], []
    n_out = 0
    for t in TEAMS:
        st, sy, _, _ = pos.team_season_streams(SEASON, t)
        st_all += st[:MATCH_CAP]; sy_all += sy[:MATCH_CAP]
    for sy in sy_all:
        n_out += sum(1 for d in sy if d == OUT)
    model = fit_hawkes(nb_types=pos.N_TYPES, seq_times=st_all, seq_types=sy_all,
                       beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=250,
                       start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
    B = model.alpha.detach().cpu().numpy()
    D = B @ np.linalg.inv(np.eye(pos.N_TYPES) - B)
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    return D[OUT, :NR], n_out, rho


def observed_xg_per_touch():
    """Threshold-INDEPENDENT target: observed per-touch downstream xG by role."""
    numer = np.zeros(NR); denom = np.zeros(NR)
    for t in TEAMS:
        seen = 0
        for g in sb.team_matches(SEASON, t):
            if seen >= MATCH_CAP:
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
                touches = defaultdict(int); xg = 0.0
                for e in es:
                    et = e["type"]["name"]
                    pid = (e.get("player") or {}).get("id")
                    if et in tl.ONBALL_TYPES and pid in dmap:
                        touches[dmap[pid]] += 1
                    if et == "Shot":
                        xg += e["shot"].get("statsbomb_xg") or 0.0
                for r, cnt in touches.items():
                    numer[r - 1] += xg * cnt
                    denom[r - 1] += cnt
    return numer / np.clip(denom, 1.0, None)


def main():
    print("computing threshold-independent observed per-touch xG (target)...", flush=True)
    obs = observed_xg_per_touch()
    obs_order = [pos.ROLE_NAMES[i] for i in np.argsort(obs)[::-1]]
    print("  observed xG/touch role order:", " > ".join(obs_order), "\n", flush=True)

    rows = []
    top3_ref = None
    for thr in THRESHOLDS:
        print(f"=== threshold T = {thr:.2f} ===", flush=True)
        d, n_out, rho = model_attribution(thr)
        sp = spearman(d, obs)
        pr = float(np.corrcoef(d, obs)[0, 1])
        top3 = tuple(pos.ROLE_NAMES[i] for i in np.argsort(d)[::-1][:3])
        if top3_ref is None and abs(thr - 0.25) < 1e-9:
            top3_ref = top3
        rows.append((thr, n_out, rho, sp, pr, top3))
        print(f"  n_outcome={n_out}  rho(B)={rho:.3f}  Spearman={sp:+.3f}  Pearson={pr:+.3f}")
        print(f"  top-3 D_OUT roles: {', '.join(top3)}\n", flush=True)

    ref = top3_ref or rows[0][5]
    print("==== Sensitivity summary (paper uses T=0.25) ====")
    print(f"{'T':>6}{'n_out':>8}{'rho(B)':>9}{'Spearman':>10}{'Pearson':>9}   top-3 D_OUT roles")
    for thr, n_out, rho, sp, pr, top3 in rows:
        same = "=" if set(top3) == set(ref) else "~"
        print(f"{thr:6.2f}{n_out:8d}{rho:9.3f}{sp:+10.3f}{pr:+9.3f}   {same} {', '.join(top3)}")
    sps = [r[3] for r in rows]
    print(f"\nSpearman range across T: [{min(sps):+.3f}, {max(sps):+.3f}]  (spread {max(sps)-min(sps):.3f})")
    print("top-3 danger roles identical across all thresholds:" ,
          all(set(r[5]) == set(ref) for r in rows))


if __name__ == "__main__":
    main()
