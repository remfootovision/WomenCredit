"""Cross-SEASON transfer: does the role attribution learned in past WSL seasons carry to a
future one? This is the strong generalisation test -- across YEARS, not just clubs.

StatsBomb open data has four FA WSL seasons (2018/19, 2019/20, 2020/21, 2023/24), all public.
We build, per season, a pooled possession-reset role-Hawkes (for the likelihood transfer) and a
pooled match-long fit (for the attribution D_OUT), then cross-score every (train-season A ->
test-season B) pair:

  (1) LL transfer:   Delta_exc = Hawkes(A) - Poisson(B rate)   on B's possession-reset streams.
                     Delta_markov = Hawkes(A) - Markov(A)       (the honest baseline).
  (2) Attribution:   Spearman( D_OUT(A), observed per-touch xG(B) ).

The off-diagonal (A != B) entries are the cross-season transfer; the diagonal is the within-season
reference. Writes fig10_cross_season.pdf/.png. Usage: python -I 15_cross_season.py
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
from openhawkes.utils import event_batching

SEASONS = ["2018/2019", "2019/2020", "2020/2021", "2023/2024"]
LABEL = {"2018/2019": "18/19", "2019/2020": "19/20", "2020/2021": "20/21", "2023/2024": "23/24"}
CAP = int(os.environ.get("CAP_PER_TEAM", "5"))      # matches per team per season
DEV = torch.device("cpu")
D = pos.N_TYPES
OUT = pos.OUTCOME_DIM - 1
NR = pos.N_ROLES
FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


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


def season_data(season):
    """Pooled possession-reset streams, pooled match-long streams, and observed xG/touch by role."""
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
            ev = sb.load_events(g["match_id"])
            dmap = pos.player_dim_map(ev, team)
            if dmap is None:
                continue
            seen += 1
            st, sy = pos.match_to_sequences(ev, team)
            pr_t += st; pr_y += sy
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
    xg = numer / np.clip(denom, 1.0, None)
    return (pr_t, pr_y), (ml_t, ml_y), xg


def fit_pr(pr):
    m = fit_hawkes(nb_types=D, seq_times=pr[0], seq_types=pr[1],
                   beta_unique=False, lr=5e-3, max_epochs=120, log_b=True, device=DEV)
    c, dur = counts_dur(pr[0], pr[1]); mu = np.clip(c / max(dur, 1e-6), 1e-9, None)
    return m, mu, markov_fit(pr[0], pr[1])


def fit_dout(ml):
    m = fit_hawkes(nb_types=D, seq_times=ml[0], seq_types=ml[1],
                   beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=250,
                   start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
    B = m.alpha.detach().cpu().numpy()
    Dd = B @ np.linalg.inv(np.eye(D) - B)
    return Dd[OUT, :NR]


def main():
    PR, ML, XG, MODEL, MU, MK, DOUT = {}, {}, {}, {}, {}, {}, {}
    for s in SEASONS:
        print(f"[{LABEL[s]}] building season data (cap {CAP}/team)...", flush=True)
        pr, ml, xg = season_data(s)
        PR[s], ML[s], XG[s] = pr, ml, xg
        print(f"[{LABEL[s]}] {len(pr[0])} possessions, {len(ml[0])} match-long streams; fitting...", flush=True)
        MODEL[s], MU[s], MK[s] = fit_pr(pr)
        DOUT[s] = fit_dout(ml)
        print(f"[{LABEL[s]}] done.", flush=True)

    n = len(SEASONS)
    Dexc = np.full((n, n), np.nan); Dmk = np.full((n, n), np.nan); Sp = np.full((n, n), np.nan)
    for i, A in enumerate(SEASONS):
        for j, B in enumerate(SEASONS):
            h, N = hawkes_ll(MODEL[A], *PR[B])
            pg, _ = poisson_ll(MU[A], *PR[B])
            mkl, _ = markov_ll(MK[A], *PR[B])
            Dexc[i, j] = (h - pg) / N
            Dmk[i, j] = (h - mkl) / N
            Sp[i, j] = spearman(DOUT[A], XG[B])

    def offdiag(M):
        return M[~np.eye(n, dtype=bool)]

    print("\n==== Cross-season transfer (rows=train A, cols=test B) ====")
    print("Delta_exc (vs Poisson):")
    print(np.array_str(Dexc, precision=3, suppress_small=True))
    print(f"  diagonal mean {np.diag(Dexc).mean():+.3f} | off-diagonal (cross-season) mean {offdiag(Dexc).mean():+.3f} "
          f"| cross-season positive {int((offdiag(Dexc) > 0).sum())}/{n*(n-1)}")
    print("Delta_markov (vs Markov):")
    print(f"  off-diagonal mean {offdiag(Dmk).mean():+.3f}")
    print("Attribution Spearman(D_OUT(A), xG(B)):")
    print(np.array_str(Sp, precision=3, suppress_small=True))
    print(f"  diagonal mean {np.diag(Sp).mean():+.3f} | off-diagonal (cross-season) mean {offdiag(Sp).mean():+.3f} "
          f"| cross-season positive {int((offdiag(Sp) > 0).sum())}/{n*(n-1)}")

    labels = [LABEL[s] for s in SEASONS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, M, title, cmap in [
        (ax1, Dexc, r"LL transfer $\Delta_{\mathrm{exc}}$ (nat/event)", "Greens"),
        (ax2, Sp, r"Attribution Spearman($D_{\mathrm{OUT}}$, xG)", "Blues")]:
        im = ax.imshow(M, cmap=cmap, vmin=np.nanmin(M), vmax=np.nanmax(M))
        ax.set_xticks(range(n)); ax.set_xticklabels(labels); ax.set_yticks(range(n)); ax.set_yticklabels(labels)
        ax.set_xlabel("test season B"); ax.set_ylabel("train season A"); ax.set_title(title)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Cross-season transfer across four FA WSL seasons (off-diagonal = across years)")
    fig.savefig(FIGDIR / "fig10_cross_season.pdf"); fig.savefig(FIGDIR / "fig10_cross_season.png")
    plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig10_cross_season.png'}", flush=True)


if __name__ == "__main__":
    main()
