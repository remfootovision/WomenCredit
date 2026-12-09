"""WS-A (explanatory): do player features carry interpretable signal for excitation?

This is a DIFFERENT question from 03_go_nogo (which asked about cross-team predictive
transfer and was negative). Here we ask the paper's actual question: conditional on the
role-structured excitation already captured by the featureless model, do individual player
covariates improve the fit *in distribution*, and are their coefficients stable and
interpretable?

Design:
  - pool possessions from all teams, random 80/20 split BY POSSESSION (same teams on both
    sides) -> isolates "features improve fit" from "features transfer to unseen teams".
  - featureless role Hawkes is the baseline.
  - shared-theta feature model, WARM-STARTED at gamma = logit(featureless alpha), so it
    starts from the best role model and features only have to add value on top. theta1/theta2
    are 12-vectors (one coefficient per feature) -> directly interpretable.
  - report in-sample and held-out-within-distribution per-event log-likelihood, the
    likelihood gain, and the theta coefficients with a small bootstrap for stability/sign.

Positive outcome: features improve held-out-within-distribution LL AND theta is stable with
sensible signs -> features are usable as an explanatory layer. Negative: no LL gain / theta
unstable -> interpreting theta would be unsound.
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

TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC",
         "Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
SEASON = "2020/2021"
CAP = 350           # possessions per team (speed)
EPOCHS = 120
BOOT = 3            # bootstrap refits for theta stability
BOOT_EPOCHS = 70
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


def fit_feature(tr_t, tr_y, tr_f, gamma_init, epochs):
    return fit_hawkes(nb_types=NB_TYPES, seq_times=tr_t, seq_types=tr_y, seq_feats=tr_f,
                      nb_of_features=ft.N_FEATURES, beta_unique=False, lr=5e-3,
                      max_epochs=epochs, log_b=True, shared_theta=True, gamma_init=gamma_init)


def main():
    data = ds.leave_one_team_out(SEASON, TEAMS)
    rng = np.random.default_rng(0)

    # pool (capped) then split 80/20 by possession, same teams both sides
    T, Y, F = [], [], []
    for t in TEAMS:
        st, sy, fe = data[t]
        if len(st) > CAP:
            idx = sorted(rng.choice(len(st), CAP, replace=False))
            st = [st[i] for i in idx]; sy = [sy[i] for i in idx]; fe = fe[idx]
        T += st; Y += sy; F.append(fe)
    F = np.concatenate(F, axis=0)
    perm = rng.permutation(len(T))
    cut = int(0.8 * len(T))
    tr, te = perm[:cut], perm[cut:]
    tr_t = [T[i] for i in tr]; tr_y = [Y[i] for i in tr]; tr_f = F[tr]
    te_t = [T[i] for i in te]; te_y = [Y[i] for i in te]; te_f = F[te]
    print(f"pool {len(T)} poss -> train {len(tr_t)} / test {len(te_t)} "
          f"({sum(len(s) for s in te_y)} held-out evts)\n", flush=True)

    # featureless baseline
    print("Fitting featureless ...", flush=True)
    m0 = fit_hawkes(nb_types=NB_TYPES, seq_times=tr_t, seq_types=tr_y,
                    beta_unique=False, lr=5e-3, max_epochs=EPOCHS, log_b=True)
    a0 = m0.alpha.detach().cpu().numpy()
    gamma_init = np.log(np.clip(a0, 1e-4, 1 - 1e-4) / (1 - np.clip(a0, 1e-4, 1 - 1e-4)))  # logit

    print("Fitting shared-theta features (warm-started at role baseline) ...", flush=True)
    mS = fit_feature(tr_t, tr_y, tr_f, gamma_init, EPOCHS)

    tr0, ntr = eval_ll(m0, tr_t, tr_y)
    trS, _ = eval_ll(mS, tr_t, tr_y, feats=tr_f)
    te0, nte = eval_ll(m0, te_t, te_y)
    teS, _ = eval_ll(mS, te_t, te_y, feats=te_f)
    print("\n==== Per-event log-likelihood (higher = better) ====")
    print(f"{'':16s}{'in-sample':>12s}{'held-out(in-dist)':>20s}")
    print(f"{'featureless':16s}{tr0/ntr:12.4f}{te0/nte:20.4f}")
    print(f"{'+features(sh)':16s}{trS/ntr:12.4f}{teS/nte:20.4f}")
    print(f"{'Δ (feat-base)':16s}{(trS-tr0)/ntr:+12.4f}{(teS-te0)/nte:+20.4f}")
    verdict = "features ADD in-dist value" if (teS - te0) > 0 else "features add NO in-dist value"
    print(f"\n==> held-out-in-distribution Δ = {(teS-te0)/nte:+.4f}  ({verdict})")

    # theta coefficients + bootstrap stability
    print("\n==== Interpretable coefficients (shared theta) ====", flush=True)
    boot1, boot2 = [], []
    for b in range(BOOT):
        bidx = rng.integers(0, len(tr_t), len(tr_t))
        bt = [tr_t[i] for i in bidx]; by = [tr_y[i] for i in bidx]; bf = tr_f[bidx]
        mb = fit_feature(bt, by, bf, gamma_init, BOOT_EPOCHS)
        boot1.append(mb.theta1.detach().cpu().numpy())
        boot2.append(mb.theta2.detach().cpu().numpy())
        print(f"  bootstrap {b+1}/{BOOT} done", flush=True)
    b1 = np.stack([mS.theta1.detach().cpu().numpy()] + boot1)
    b2 = np.stack([mS.theta2.detach().cpu().numpy()] + boot2)
    print(f"\n{'feature':20s}{'theta1(src)':>22s}{'theta2(tgt)':>22s}")
    for k, name in enumerate(ft.FEATURE_NAMES):
        s1 = "stable" if abs(b1[:, k].mean()) > 2 * (b1[:, k].std() + 1e-9) else ""
        s2 = "stable" if abs(b2[:, k].mean()) > 2 * (b2[:, k].std() + 1e-9) else ""
        print(f"{name:20s}{b1[:,k].mean():+10.3f}±{b1[:,k].std():5.3f} {s1:6s}"
              f"{b2[:,k].mean():+10.3f}±{b2[:,k].std():5.3f} {s2:6s}")


if __name__ == "__main__":
    main()
