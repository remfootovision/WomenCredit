"""Temporal transfer: predict the rest of the season from its start (same teams, same style).

The leave-one-team-out protocol mixes two things -- generalisation AND a change of playing
style between clubs. This experiment removes the style confound: for each club we split its
matches chronologically (earlier 60% train / later 40% test), so train and test are the SAME
teams. We pool across clubs, fit the possession-reset role-Hawkes on the early-season half, and
score the late-season half with the same three baselines as the cross-team study, in per-event
log-likelihood (nat/event):

  Delta_exc    = Hawkes - Poisson(train rate)      : excitation over a memoryless baseline
  Delta_markov = Hawkes - Markov-renewal(train)    : excitation over the role-transition grammar
  Delta_oracle = Hawkes - Poisson(test rate)       : gain beyond pure (future) base rates

Writes fig7_temporal.pdf/.png. Usage: python -I 12_temporal_transfer.py
"""
import os
import sys
from math import comb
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
from pipeline import statsbomb_io as sb
from openhawkes.inference import fit_hawkes
from openhawkes.utils import event_batching

SEASON = "2020/2021"
TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC",
         "Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
TRAIN_FRAC = 0.6
DEV = torch.device("cpu")
D = pos.N_TYPES
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})


def short(t):
    return t.replace(" WFC", "").replace(" Women", "").replace(" LFC", "")


def _tensors(seq_times, seq_types):
    bt, by, bm = event_batching([list(s) for s in seq_times], [list(s) for s in seq_types])
    et = torch.tensor(bt, dtype=torch.float32, device=DEV)
    ey = torch.tensor(by, dtype=torch.long, device=DEV)
    m = torch.tensor(bm, dtype=torch.float32, device=DEV)
    a = torch.tensor([[min(s) if len(s) else 0.0 for s in seq_times]], dtype=torch.float32, device=DEV)
    b = torch.tensor([[max(s) if len(s) else 0.0 for s in seq_times]], dtype=torch.float32, device=DEV)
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
            T[ys[k - 1], ys[k]] += 1.0
            gaps += 1; tsum += max(ts[k] - ts[k - 1], 0.0)
    T /= T.sum(axis=1, keepdims=True); pi /= pi.sum()
    return T, pi, gaps / max(tsum, 1e-9)


def markov_ll(mk, st, sy):
    T, pi, rho = mk
    tot, n = 0.0, 0
    for ts, ys in zip(st, sy):
        if len(ys) < 2:
            continue
        tot += np.log(pi[ys[0]])
        for k in range(1, len(ys)):
            tot += np.log(T[ys[k - 1], ys[k]]) + np.log(rho) - rho * max(ts[k] - ts[k - 1], 0.0)
        n += len(ys)
    return tot, n


def team_split(team):
    """Possession sequences for a team, split chronologically into (train, test) by match date."""
    games = sorted(sb.team_matches(SEASON, team), key=lambda g: g.get("match_date", ""))
    tr_t, tr_y, te_t, te_y = [], [], [], []
    n_tr = int(round(len(games) * TRAIN_FRAC))
    for i, g in enumerate(games):
        ev = sb.load_events(g["match_id"])
        st, sy = pos.match_to_sequences(ev, team)
        if i < n_tr:
            tr_t += st; tr_y += sy
        else:
            te_t += st; te_y += sy
    return tr_t, tr_y, te_t, te_y


def main():
    print(f"loading temporal splits ({int(TRAIN_FRAC*100)}% early / rest late)...", flush=True)
    data = {t: team_split(t) for t in TEAMS}

    # pooled league-level early -> late
    tr_t, tr_y, te_t, te_y = [], [], [], []
    for t in TEAMS:
        a, b, c, d = data[t]
        tr_t += a; tr_y += b; te_t += c; te_y += d
    print(f"pooled train {len(tr_t)} poss / test {len(te_t)} poss; fitting on early season...", flush=True)
    model = fit_hawkes(nb_types=D, seq_times=tr_t, seq_types=tr_y,
                       beta_unique=False, lr=5e-3, max_epochs=120, log_b=True, device=DEV)
    c_tr, dur_tr = counts_dur(tr_t, tr_y)
    mu_tr = np.clip(c_tr / max(dur_tr, 1e-6), 1e-9, None)
    mk = markov_fit(tr_t, tr_y)

    def deltas(st, sy):
        h, n = hawkes_ll(model, st, sy)
        c_te, _ = counts_dur(st, sy); mu_te = np.clip(c_te / max(counts_dur(st, sy)[1], 1e-6), 1e-9, None)
        pg, _ = poisson_ll(mu_tr, st, sy); mkl, _ = markov_ll(mk, st, sy); po, _ = poisson_ll(mu_te, st, sy)
        return (h - pg) / n, (h - mkl) / n, (h - po) / n, n

    dxe, dxm, dxo, N = deltas(te_t, te_y)
    print(f"\n==== Pooled temporal transfer (early -> late season) ====")
    print(f"Delta_exc    (vs train-rate Poisson)   = {dxe:+.3f} nat/event")
    print(f"Delta_markov (vs Markov-renewal)       = {dxm:+.3f} nat/event")
    print(f"Delta_oracle (vs late-rate Poisson)    = {dxo:+.3f} nat/event   (N={N})")

    # per-team late-season Delta_exc (uses the SAME pooled early-season model)
    rows = []
    for t in TEAMS:
        _, _, c, d = data[t]
        if sum(len(s) for s in d) < 50:
            continue
        de, dm, do, n = deltas(c, d)
        rows.append((t, de, dm, n))
        print(f"  {short(t):14s} Dexc={de:+.3f}  Dmarkov={dm:+.3f}  (N={n})", flush=True)
    exc = np.array([r[1] for r in rows]); K = len(rows)
    npos = int((exc > 0).sum())
    p = sum(comb(K, k) for k in range(npos, K + 1)) / 2**K
    print(f"\nper-team late-season Dexc: mean {exc.mean():+.3f}, positive {npos}/{K}, sign-test p={p:.4f}")

    # figure: per-team late-season Delta_exc, sorted
    names = [short(r[0]) for r in rows]; order = np.argsort(exc)[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(np.arange(K), exc[order], 0.6, color="#2a9d4a")
    ax.axhline(0, color="k", lw=0.8); ax.axhline(exc.mean(), color="#2a9d4a", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(np.arange(K)); ax.set_xticklabels([names[i] for i in order], rotation=30, ha="right")
    ax.set_ylabel(r"$\Delta$ log-likelihood / event")
    ax.set_title("Temporal transfer: early-season role-Hawkes predicts each club's late season\n"
                 f"(vs memoryless Poisson; mean {exc.mean():+.2f}, {npos}/{K} clubs positive)")
    fig.savefig(FIGDIR / "fig7_temporal.pdf"); fig.savefig(FIGDIR / "fig7_temporal.png"); plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig7_temporal.png'}", flush=True)


if __name__ == "__main__":
    main()
