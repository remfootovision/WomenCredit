"""Bulletproof transfer validation: full leave-one-team-out (LOTO), 10 folds.

Three claims, each measured in continuous-time per-event log-likelihood (nat/event), all via
the SAME likelihood (model forward / matched Poisson), so they are directly comparable:

  (1) Excitation transfers. Possession-reset role-Hawkes vs a Poisson with the SAME fitted
      baseline mu (B present vs B=0). The gain isolates the excitation matrix B, not the
      rates. Expect Delta_exc > 0 on every held-out team.
  (2) The pass/transition network does NOT transfer. Match-long role-Hawkes (whose alpha
      absorbs the transition network) vs its matched Poisson. Expect Delta_ml < 0 -- the
      interpretable feeding matrix over-fits a squad. This is our Markov/transition baseline,
      done correctly in continuous time (match-long alpha ~ lag-1 transition matrix).
  (3) Honesty on rates. Delta_oracle compares the zero-shot Hawkes against a Poisson whose mu
      is fit on the held-out team itself (an oracle rate baseline) -- shows how much of the
      remaining gap is pure base-rate knowledge rather than dynamics.

Reports per-team table, mean +/- std, #positive / 10, and a sign-test p-value; writes
fig6_loto.pdf. Usage: python -I 07_transfer_robust.py
"""
import os
import sys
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
from openhawkes.inference import fit_hawkes
from openhawkes.utils import event_batching

FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
TEAMS = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC",
         "Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
SEASON = "2020/2021"
PCAP = 400          # possessions / team
MCAP = 12           # matches / team (match-long)
# Match-long is the slow, secondary "the pass network does NOT transfer" check (Delta_ml<<0,
# a different scale from the main result). Off by default; set MATCHLONG=1 to include it.
MATCHLONG = os.environ.get("MATCHLONG", "0") == "1"
DEV = torch.device("cpu")   # force CPU: GPU is flaky under WSL and data is small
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


def counts_dur(st, sy, D):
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


def markov_fit(st, sy, D, eps=0.5):
    """Fit a Markov-renewal baseline: a first-order role->role transition matrix T (the
    pass/transition network, *without* self-excitation), an initial-type distribution pi,
    and a single exponential inter-event rate rho. Strictly richer than the memoryless
    Poisson on the type side, so beating it certifies the gain is genuine self-excitation
    dynamics, not merely the transition structure."""
    T = np.full((D, D), eps); pi = np.full(D, eps); gaps = 0; tsum = 0.0
    for ts, ys in zip(st, sy):
        if len(ys) < 1:
            continue
        pi[ys[0]] += 1.0
        for k in range(1, len(ys)):
            T[ys[k - 1], ys[k]] += 1.0
            gaps += 1; tsum += max(ts[k] - ts[k - 1], 0.0)
    T /= T.sum(axis=1, keepdims=True)
    pi /= pi.sum()
    rho = gaps / max(tsum, 1e-9)                 # exponential inter-event rate (type-free timing)
    return T, pi, rho


def markov_ll(mk, st, sy):
    """Per-possession log-likelihood of the Markov-renewal model: log pi(first type) +
    sum_k [ log T[prev,cur] + log rho - rho*dt_k ]. Same events, same nat/event scale as the
    Hawkes likelihood, but with transitions + a single timing rate in place of excitation."""
    T, pi, rho = mk
    tot, n = 0.0, 0
    for ts, ys in zip(st, sy):
        if len(ys) < 2:
            continue
        tot += np.log(pi[ys[0]])
        for k in range(1, len(ys)):
            dt = max(ts[k] - ts[k - 1], 0.0)
            tot += np.log(T[ys[k - 1], ys[k]]) + np.log(rho) - rho * dt
        n += len(ys)
    return tot, n


def main():
    rng = np.random.default_rng(0)
    D = pos.N_TYPES
    print(f"loading possession-reset data for {len(TEAMS)} teams"
          f"{' + match-long' if MATCHLONG else ''}...", flush=True)
    pdata, mdata = {}, {}
    for t in TEAMS:
        st, sy, _, _ = pos.team_season_sequences(SEASON, t)
        if len(st) > PCAP:
            idx = sorted(rng.choice(len(st), PCAP, replace=False)); st = [st[i] for i in idx]; sy = [sy[i] for i in idx]
        pdata[t] = (st, sy)
        if MATCHLONG:
            mst, msy, _, _ = pos.team_season_streams(SEASON, t)
            mdata[t] = (mst[:MCAP], msy[:MCAP])

    rows = []
    for s in TEAMS:
        tr = [t for t in TEAMS if t != s]
        # ---- possession-reset fold: does the excitation transfer to this unseen team?
        ptr_t, ptr_y = [], []
        for t in tr:
            ptr_t += pdata[t][0]; ptr_y += pdata[t][1]
        mp = fit_hawkes(nb_types=D, seq_times=ptr_t, seq_types=ptr_y,
                        beta_unique=False, lr=5e-3, max_epochs=120, log_b=True, device=DEV)
        c_tr, dur_tr = counts_dur(ptr_t, ptr_y, D)
        mu_g = np.clip(c_tr / max(dur_tr, 1e-6), 1e-9, None)
        st_s, sy_s = pdata[s]
        c_s, dur_s = counts_dur(st_s, sy_s, D)
        mu_s = np.clip(c_s / max(dur_s, 1e-6), 1e-9, None)         # oracle rate (fit on held-out team)
        mk = markov_fit(ptr_t, ptr_y, D)                           # transferred transition model
        h, n = hawkes_ll(mp, st_s, sy_s)
        pg, _ = poisson_ll(mu_g, st_s, sy_s)
        po, _ = poisson_ll(mu_s, st_s, sy_s)
        mkl, _ = markov_ll(mk, st_s, sy_s)
        d_exc = (h - pg) / n              # vs transferred-rate Poisson: isolates excitation B
        d_oracle = (h - po) / n           # vs own-rate Poisson: gain beyond pure base rates
        d_markov = (h - mkl) / n          # vs transferred Markov-renewal: gain beyond transitions
        d_ml = None
        if MATCHLONG:
            mtr_t, mtr_y = [], []
            for t in tr:
                mtr_t += mdata[t][0]; mtr_y += mdata[t][1]
            mm = fit_hawkes(nb_types=D, seq_times=mtr_t, seq_types=mtr_y,
                            beta_unique=True, lambda_l1=2.0, lr=5e-4, max_epochs=80,
                            start_plateau=5, epsilon_plateau=0.01, log_b=True, device=DEV)
            c_mtr, dur_mtr = counts_dur(mtr_t, mtr_y, D)
            mu_mg = np.clip(c_mtr / max(dur_mtr, 1e-6), 1e-9, None)
            mst_s, msy_s = mdata[s]
            hm, nm = hawkes_ll(mm, mst_s, msy_s)
            pmg, _ = poisson_ll(mu_mg, mst_s, msy_s)
            d_ml = (hm - pmg) / nm
        rows.append((s, d_exc, d_oracle, d_markov, d_ml, n))
        tail = f"  Dmatchlong={d_ml:+.3f}" if d_ml is not None else ""
        print(f"{short(s):14s} Dexc={d_exc:+.3f}  Dmarkov={d_markov:+.3f}  Doracle={d_oracle:+.3f}{tail}  (N={n})", flush=True)

    exc = np.array([r[1] for r in rows]); orc = np.array([r[2] for r in rows])
    mkv = np.array([r[3] for r in rows])
    npos = int((exc > 0).sum()); npos_o = int((orc > 0).sum()); npos_m = int((mkv > 0).sum())
    from math import comb
    K = len(rows)
    sign_p = lambda k: sum(comb(K, j) for j in range(k, K + 1)) / 2**K   # one-sided sign test
    p_sign = sign_p(npos)
    print(f"\n==== LOTO summary ({K} folds) ====")
    print(f"Delta_excitation (vs transferred-rate Poisson): mean {exc.mean():+.3f} +/- {exc.std():.3f}, "
          f"positive on {npos}/{K}, sign-test p={p_sign:.4f}")
    print(f"Delta_markov (vs transferred Markov-renewal):   mean {mkv.mean():+.3f} +/- {mkv.std():.3f}, "
          f"positive on {npos_m}/{K}, sign-test p={sign_p(npos_m):.4f}")
    print(f"Delta_oracle (vs own-rate Poisson):             mean {orc.mean():+.3f} +/- {orc.std():.3f}, "
          f"positive on {npos_o}/{K}")
    if MATCHLONG:
        ml = np.array([r[4] for r in rows])
        print(f"Delta_matchlong (pass/transition net):          mean {ml.mean():+.3f} +/- {ml.std():.3f}, "
              f"positive on {int((ml>0).sum())}/{K}  (<<0: the pass network does NOT transfer)")

    # ---- fig6: leave-one-team-out transfer, every held-out club (two baselines) ----
    names = [short(r[0]) for r in rows]
    order = np.argsort(exc)[::-1]
    x = np.arange(K); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b1 = ax.bar(x - w/2, exc[order], w, color="#2a9d4a", label=r"vs memoryless Poisson ($\Delta_{\mathrm{exc}}$)")
    b2 = ax.bar(x + w/2, mkv[order], w, color="#c2641c", label=r"vs Markov-renewal transition model ($\Delta_{\mathrm{markov}}$)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(mkv.mean(), color="#c2641c", ls="--", lw=1, alpha=0.7)
    ax.text(K - 0.4, mkv.mean(), f" mean {mkv.mean():+.2f}", va="bottom", ha="right",
            color="#9c4e13", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([names[i] for i in order], rotation=30, ha="right")
    ax.set_ylabel(r"$\Delta$ log-likelihood / event")
    # No embedded title: the LaTeX caption carries the description (and avoids text that can drift
    # out of sync with the paper, e.g. who beats whom).
    ax.legend(frameon=False, loc="upper right")
    ax.margins(y=0.18)
    # Cache the per-club bars so the figure can be re-drawn later WITHOUT re-fitting the models.
    np.savez(FIGDIR / "fig6_loto_data.npz", exc=exc, mkv=mkv,
             names=np.array(names, dtype=object), order=order)
    fig.savefig(FIGDIR / "fig6_loto.pdf"); fig.savefig(FIGDIR / "fig6_loto.png"); plt.close(fig)
    print(f"\nfigure written to {FIGDIR/'fig6_loto.png'}")


if __name__ == "__main__":
    main()
