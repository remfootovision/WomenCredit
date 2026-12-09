"""WS-A go/no-go: do exogenous features improve *predictive* attribution?

Train on a diverse set of teams (strong + weak), then predict the dynamics of 3 teams never
seen during training and evaluate held-out per-event log-likelihood. Heterogeneous training
teams mean a single pooled "average" alpha is a weak baseline, so features that encode player
role/position can actually help (the test AYHr asked for).

Models evaluated on each held-out team:
  - Poisson        : background rates only (alpha = 0)
  - Featureless    : one pooled Hawkes alpha fitted on the training teams
  - Features       : alpha(X) = sigmoid(gamma + theta . X), transfers via player features

Fixes vs the first attempt: gamma init = -3 (alpha starts ~0.05, not 0.5), L1 on theta,
more epochs. Higher per-event log-likelihood = better.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipeline import dataset as ds
from pipeline import features as ft
from pipeline import positions as pos
from openhawkes.inference import fit_hawkes
from openhawkes.utils import event_batching

# 10 fully-covered FA WSL teams (Aston Villa / Man United dropped: incomplete lineup data).
# Heterogeneous split: strong + mid + weak on both sides.
TRAIN_TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
               "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC"]
TEST_TEAMS = ["Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
ALL_TEAMS = TRAIN_TEAMS + TEST_TEAMS
SEASON = "2020/2021"
EPOCHS = 100
TRAIN_CAP = 500  # max possessions per training team (speed; keeps 7-team heterogeneity)
L1 = 0.3
NB_TYPES = pos.N_TYPES
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tensors(seq_times, seq_types):
    bt, by, bm = event_batching([list(s) for s in seq_times], [list(s) for s in seq_types])
    et = torch.tensor(bt, dtype=torch.float32, device=DEV)
    ey = torch.tensor(by, dtype=torch.long, device=DEV)
    m = torch.tensor(bm, dtype=torch.float32, device=DEV)
    t0 = torch.tensor([[min(s) if len(s) else 0.0 for s in seq_times]], dtype=torch.float32, device=DEV)
    t1 = torch.tensor([[max(s) if len(s) else 0.0 for s in seq_times]], dtype=torch.float32, device=DEV)
    return et, ey, m, t0, t1


def eval_ll(model, seq_times, seq_types, feats=None):
    et, ey, m, t0, t1 = _tensors(seq_times, seq_types)
    with torch.no_grad():
        if feats is None:
            ll = model(et, ey, m, t0, t1)
        else:
            ll = model(et, ey, m, t0, t1, torch.tensor(feats, dtype=torch.float32, device=DEV))
    n = int(sum(len(s) for s in seq_types))
    return ll.sum().item(), n


def poisson_ll(mu, seq_times, seq_types):
    total, n = 0.0, 0
    for ts, ys in zip(seq_times, seq_types):
        if not ts:
            continue
        dur = max(ts) - min(ts)
        total += sum(np.log(mu[y]) for y in ys) - dur * mu.sum()
        n += len(ys)
    return total, n


def main():
    data = ds.leave_one_team_out(SEASON, ALL_TEAMS)  # per-team (st, sy, feats), feats z-scored over ALL
    for t in ALL_TEAMS:
        st, sy, fe = data[t]
        tag = "train" if t in TRAIN_TEAMS else "TEST "
        print(f"  [{tag}] {t:26s}: {len(st):4d} poss, {sum(len(s) for s in sy):5d} evts")

    # pool training teams, capping possessions per team so the fit stays fast while keeping
    # the heterogeneity across all 7 teams (featureless and feature models see the same pool,
    # so the comparison remains fair).
    rng = np.random.default_rng(0)
    tr_t, tr_y, tr_f = [], [], []
    for t in TRAIN_TEAMS:
        st, sy, fe = data[t]
        if len(st) > TRAIN_CAP:
            idx = sorted(rng.choice(len(st), TRAIN_CAP, replace=False))
            st = [st[i] for i in idx]
            sy = [sy[i] for i in idx]
            fe = fe[idx]
        tr_t += st
        tr_y += sy
        tr_f.append(fe)
    tr_f = np.concatenate(tr_f, axis=0)
    print(f"\nTrain pool: {len(tr_t)} possessions, {sum(len(s) for s in tr_y)} evts\n", flush=True)

    # Poisson rates
    counts, dur = np.zeros(NB_TYPES), 0.0
    for ts, ys in zip(tr_t, tr_y):
        if not ts:
            continue
        for y in ys:
            counts[y] += 1
        dur += max(ts) - min(ts)
    mu_pois = np.clip(counts / max(dur, 1e-6), 1e-9, None)

    print("Fitting featureless pooled Hawkes ...", flush=True)
    m0 = fit_hawkes(nb_types=NB_TYPES, seq_times=tr_t, seq_types=tr_y,
                    beta_unique=False, lr=5e-3, max_epochs=EPOCHS, log_b=True)
    rho0 = float(np.max(np.abs(np.linalg.eigvals(m0.alpha.detach().cpu().numpy()))))

    print("Fitting feature Hawkes (per-pair theta, legacy) ...", flush=True)
    mF = fit_hawkes(nb_types=NB_TYPES, seq_times=tr_t, seq_types=tr_y, seq_feats=tr_f,
                    nb_of_features=ft.N_FEATURES, beta_unique=False, lr=5e-3,
                    max_epochs=EPOCHS, log_b=True, lambda_l1=L1)

    print("Fitting feature Hawkes (shared theta, paper link) ...", flush=True)
    mS = fit_hawkes(nb_types=NB_TYPES, seq_times=tr_t, seq_types=tr_y, seq_feats=tr_f,
                    nb_of_features=ft.N_FEATURES, beta_unique=False, lr=5e-3,
                    max_epochs=EPOCHS, log_b=True, lambda_l1=0.0, shared_theta=True)

    print(f"\nfeatureless rho(B) = {rho0:.3f}")
    print("\n==== Per-event held-out log-likelihood (higher = better) ====")
    print(f"{'Held-out team':26s} {'n':>6s} {'Poisson':>9s} {'Featless':>9s} "
          f"{'Feat-pp':>9s} {'Feat-sh':>9s} {'Δpp':>8s} {'Δsh':>8s}")
    d_pp, d_sh = [], []
    for held in TEST_TEAMS:
        ho_t, ho_y, ho_f = data[held]
        pll, n = poisson_ll(mu_pois, ho_t, ho_y)
        f0ll, _ = eval_ll(m0, ho_t, ho_y)
        fFll, _ = eval_ll(mF, ho_t, ho_y, feats=ho_f)
        fSll, _ = eval_ll(mS, ho_t, ho_y, feats=ho_f)
        dpp = (fFll - f0ll) / n
        dsh = (fSll - f0ll) / n
        d_pp.append(dpp); d_sh.append(dsh)
        print(f"{held:26s} {n:6d} {pll/n:9.4f} {f0ll/n:9.4f} "
              f"{fFll/n:9.4f} {fSll/n:9.4f} {dpp:+8.4f} {dsh:+8.4f}", flush=True)
    mpp, msh = float(np.mean(d_pp)), float(np.mean(d_sh))
    print(f"\nMean Δ per-pair theta  = {mpp:+.4f}  "
          f"({'GO ✓' if mpp > 0 else 'NO-GO ✗'})")
    print(f"Mean Δ shared theta    = {msh:+.4f}  "
          f"({'GO ✓ features help (paper link)' if msh > 0 else 'NO-GO ✗'})")


if __name__ == "__main__":
    main()
