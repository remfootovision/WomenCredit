"""Negative control for the cross-season study: the MATCH-LONG (concatenated-timestamp)
construction should NOT transfer, unlike possession-reset. Extends the construction contrast to
the cross-season regime.

For each season we pool match-long streams (concatenated timestamps), fit a match-long Hawkes,
and cross-score Delta_exc(A->B) = (Hawkes(A) - Poisson(A rate)) / N on season B's match-long
streams. Expectation: diagonal (train A, test A, in-sample) positive; off-diagonal (true
cross-season transfer) negative -- i.e. match-long does not generalise, while possession-reset
(exp 15) does. Usage: python -I 16_cross_season_matchlong.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(max(1, (os.cpu_count() or 2)))

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline import positions as pos
from pipeline import statsbomb_io as sb
from openhawkes.inference import fit_hawkes
from openhawkes.utils import event_batching

SEASONS = ["2018/2019", "2019/2020", "2020/2021", "2023/2024"]
LABEL = {"2018/2019": "18/19", "2019/2020": "19/20", "2020/2021": "20/21", "2023/2024": "23/24"}
CAP = int(os.environ.get("CAP_PER_TEAM", "5"))
DEV = torch.device("cpu")
D = pos.N_TYPES


def _tensors(st, sy):
    bt, by, bm = event_batching([list(s) for s in st], [list(s) for s in sy])
    et = torch.tensor(bt, dtype=torch.float32, device=DEV)
    ey = torch.tensor(by, dtype=torch.long, device=DEV)
    m = torch.tensor(bm, dtype=torch.float32, device=DEV)
    a = torch.tensor([[min(s) if len(s) else 0.0 for s in st]], dtype=torch.float32, device=DEV)
    b = torch.tensor([[max(s) if len(s) else 0.0 for s in st]], dtype=torch.float32, device=DEV)
    return et, ey, m, a, b


def hawkes_ll(model, st, sy):
    et, ey, m, a, b = _tensors(st, sy)
    with torch.no_grad():
        ll = model(et, ey, m, a, b)
    return ll.sum().item(), int(sum(len(s) for s in sy))


def counts_dur(st, sy):
    c = np.zeros(D); dur = 0.0
    for ts, ys in zip(st, sy):
        for y in ys:
            c[y] += 1
        dur += (max(ts) - min(ts)) if len(ts) > 1 else 0.0
    return c, dur


def poisson_ll(mu, st, sy):
    tot, n = 0.0, 0
    for ts, ys in zip(st, sy):
        if len(ts) < 2:
            continue
        tot += sum(np.log(mu[y]) for y in ys) - (max(ts) - min(ts)) * mu.sum(); n += len(ys)
    return tot, n


def season_matchlong(season):
    ml_t, ml_y = [], []
    for team in sb.list_teams(season):
        try:
            a, b, _, _ = pos.team_season_streams(season, team)
        except Exception:
            continue
        ml_t += a[:CAP]; ml_y += b[:CAP]
    return ml_t, ml_y


def main():
    ML, MODEL, MU = {}, {}, {}
    for s in SEASONS:
        print(f"[{LABEL[s]}] building match-long streams...", flush=True)
        ML[s] = season_matchlong(s)
        print(f"[{LABEL[s]}] {len(ML[s][0])} match-long streams; fitting...", flush=True)
        MODEL[s] = fit_hawkes(nb_types=D, seq_times=ML[s][0], seq_types=ML[s][1],
                              beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=250,
                              start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
        c, dur = counts_dur(*ML[s]); MU[s] = np.clip(c / max(dur, 1e-6), 1e-9, None)
        print(f"[{LABEL[s]}] done.", flush=True)

    n = len(SEASONS)
    Dexc = np.full((n, n), np.nan)
    for i, A in enumerate(SEASONS):
        for j, B in enumerate(SEASONS):
            h, N = hawkes_ll(MODEL[A], *ML[B])
            pg, _ = poisson_ll(MU[A], *ML[B])
            Dexc[i, j] = (h - pg) / N

    off = Dexc[~np.eye(n, dtype=bool)]
    print("\n==== MATCH-LONG cross-season Delta_exc (rows=train A, cols=test B) ====")
    print(np.array_str(Dexc, precision=3, suppress_small=True))
    print(f"  diagonal (in-sample) mean {np.diag(Dexc).mean():+.3f} | "
          f"off-diagonal (cross-season transfer) mean {off.mean():+.3f} | "
          f"off-diagonal positive {int((off > 0).sum())}/{n*(n-1)}")
    print("\nContrast: possession-reset (exp 15) off-diagonal was +0.263 (12/12 positive); "
          "match-long here should be << that, confirming it does not transfer.")


if __name__ == "__main__":
    main()
