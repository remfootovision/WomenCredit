"""Forward expanding-window transfer: train on PAST seasons, predict the NEXT one.

This is the only directional transfer that makes sense as a forecasting claim (training on future
seasons to 'predict' the past is meaningless). We chain consecutive WSL seasons:

  train {18/19}                 -> test 19/20   (next consecutive season)
  train {18/19,19/20}           -> test 20/21   (next consecutive season)
  train {18/19,19/20,20/21}     -> test 23/24   (future season, after a 2-season gap: a strong test)

For each fold, on the held-out future season we report:
  Delta_exc    = Hawkes(past) - Poisson        (possession-reset)
  Delta_markov = Hawkes(past) - Markov(past)
  Spearman     = corr( D_OUT(past), future season per-touch xG )   (match-long attribution)

Usage: python -I 18_forward.py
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
from openhawkes.utils import event_batching

SEASONS = ["2018/2019", "2019/2020", "2020/2021", "2023/2024"]
LABEL = {"2018/2019": "18/19", "2019/2020": "19/20", "2020/2021": "20/21", "2023/2024": "23/24"}
# expanding-window forward folds: (train seasons, test season)
FOLDS = [
    (["2018/2019"], "2019/2020"),
    (["2018/2019", "2019/2020"], "2020/2021"),
    (["2018/2019", "2019/2020", "2020/2021"], "2023/2024"),
]
CAP = int(os.environ.get("CAP_PER_TEAM", "5"))
DEV = torch.device("cpu")
D = pos.N_TYPES
OUT = pos.OUTCOME_DIM - 1
NR = pos.N_ROLES


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _tensors(st, sy):
    bt, by, bm = event_batching([list(s) for s in st], [list(s) for s in sy])
    et = torch.tensor(bt, dtype=torch.float32, device=DEV); ey = torch.tensor(by, dtype=torch.long, device=DEV)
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


def markov_fit(st, sy, eps=0.5):
    T = np.full((D, D), eps); pi = np.full(D, eps); gaps = 0; tsum = 0.0
    for ts, ys in zip(st, sy):
        if len(ys) < 1:
            continue
        pi[ys[0]] += 1.0
        for k in range(1, len(ys)):
            T[ys[k - 1], ys[k]] += 1.0; gaps += 1; tsum += max(ts[k] - ts[k - 1], 0.0)
    T /= T.sum(axis=1, keepdims=True); pi /= pi.sum()
    return T, pi, gaps / max(tsum, 1e-9)


def markov_ll(mk, st, sy):
    T, pi, rho = mk; tot, n = 0.0, 0
    for ts, ys in zip(st, sy):
        if len(ys) < 2:
            continue
        tot += np.log(pi[ys[0]])
        for k in range(1, len(ys)):
            tot += np.log(T[ys[k - 1], ys[k]]) + np.log(rho) - rho * max(ts[k] - ts[k - 1], 0.0)
        n += len(ys)
    return tot, n


def season_data(season):
    pr_t, pr_y, ml_t, ml_y = [], [], [], []
    numer = np.zeros(NR); denom = np.zeros(NR)
    for team in sb.list_teams(season):
        try:
            a, b, _, _ = pos.team_season_streams(season, team)
        except Exception:
            continue
        ml_t += a[:CAP]; ml_y += b[:CAP]
        seen = 0
        for g in sb.team_matches(season, team):
            if seen >= CAP:
                break
            ev = sb.load_events(g["match_id"]); dmap = pos.player_dim_map(ev, team)
            if dmap is None:
                continue
            seen += 1
            st, sy = pos.match_to_sequences(ev, team); pr_t += st; pr_y += sy
            poss = defaultdict(list)
            for e in ev:
                if (e.get("possession_team") or {}).get("name") == team:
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
    return (pr_t, pr_y), (ml_t, ml_y), numer / np.clip(denom, 1.0, None)


def main():
    PR, ML, XG = {}, {}, {}
    for s in SEASONS:
        print(f"[{LABEL[s]}] building...", flush=True)
        PR[s], ML[s], XG[s] = season_data(s)
    print("all seasons built; running forward expanding-window folds...", flush=True)

    rows = []
    for tr, H in FOLDS:
        pr_t = sum((PR[s][0] for s in tr), []); pr_y = sum((PR[s][1] for s in tr), [])
        ml_t = sum((ML[s][0] for s in tr), []); ml_y = sum((ML[s][1] for s in tr), [])
        print(f"[-> {LABEL[H]}] train {'+'.join(LABEL[s] for s in tr)} "
              f"({len(pr_t)} poss, {len(ml_t)} streams)...", flush=True)
        model = fit_hawkes(nb_types=D, seq_times=pr_t, seq_types=pr_y,
                           beta_unique=False, lr=5e-3, max_epochs=120, log_b=True, device=DEV)
        c, dur = counts_dur(pr_t, pr_y); mu = np.clip(c / max(dur, 1e-6), 1e-9, None)
        mk = markov_fit(pr_t, pr_y)
        dmdl = fit_hawkes(nb_types=D, seq_times=ml_t, seq_types=ml_y, beta_unique=True,
                          lambda_l1=2.0, lr=5e-4, max_epochs=250, start_plateau=5,
                          epsilon_plateau=0.01, log_b=True, device=DEV)
        B = dmdl.alpha.detach().cpu().numpy(); Dd = B @ np.linalg.inv(np.eye(D) - B); dout = Dd[OUT, :NR]

        h, N = hawkes_ll(model, *PR[H]); pg, _ = poisson_ll(mu, *PR[H]); mkl, _ = markov_ll(mk, *PR[H])
        de = (h - pg) / N; dmk = (h - mkl) / N; sp = spearman(dout, XG[H])
        rows.append(("+".join(LABEL[s] for s in tr), LABEL[H], de, dmk, sp))
        print(f"[-> {LABEL[H]}] Delta_exc={de:+.3f}  Delta_markov={dmk:+.3f}  Spearman={sp:+.3f}", flush=True)

    de = np.array([r[2] for r in rows]); dmk = np.array([r[3] for r in rows]); sp = np.array([r[4] for r in rows])
    print("\n==== Forward expanding-window (train past -> predict next season) ====")
    for tr, H, a, b, c in rows:
        print(f"  {tr:>20s} -> {H}:  Delta_exc={a:+.3f}  Delta_markov={b:+.3f}  Spearman(D_OUT,xG)={c:+.3f}")
    print(f"  MEAN over {len(rows)} forward folds:  Delta_exc={de.mean():+.3f}  "
          f"Delta_markov={dmk.mean():+.3f}  Spearman={sp.mean():+.3f}  "
          f"(Spearman positive {int((sp>0).sum())}/{len(rows)})")


if __name__ == "__main__":
    main()
