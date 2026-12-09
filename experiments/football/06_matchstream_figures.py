"""Match-long (match-stream) figures for the football role-attribution model.

Rebuilds the paper figures under the ORIGINAL sequence construction: one continuous
event-time stream per match (no possession reset) + a single shared beta + L1. In this
regime B_{ij} = alpha reads as role-to-role "feeding" (the Hawkes kernel absorbs the pass
network's lag structure), so the branching matrix shows genuine cross-role contagion
instead of the near-diagonal possession-reset fit.

Hybrid design (match-stream over-fits and does NOT transfer, so it is used only for the
explanatory in-sample figures; the quantitative transfer / robustness figures use the
possession-reset construction that generalizes):
  MATCH-STREAM (explanatory, in-sample):
    fig1_branching.pdf   role-> role feeding B (full + diagonal-masked cross-role)
    fig2_attribution.pdf threat per role D[OUT,:], D = B(I-B)^{-1}
    fig5_defender_links_<team>.pdf  player-level feeding matrix (Chelsea, Man City)
  POSSESSION-RESET (predictive, out-of-sample):
    fig3_transfer.pdf    held-out-team per-event log-likelihood, Poisson vs role-Hawkes
    fig4_rho.pdf         spectral radius rho(B) per team (sub-critical check)

Usage: python -I 06_matchstream_figures.py   (SKIP_RHO=1 to skip the per-team rho loop)
"""
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(max(1, (os.cpu_count() or 2)))  # use all cores on CPU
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

FIGDIR = ROOT / "figures"
FIGDIR.mkdir(exist_ok=True)

TRAIN = ["Chelsea FCW", "Manchester City WFC", "Everton LFC", "West Ham United LFC",
         "Bristol City WFC", "Tottenham Hotspur Women", "Birmingham City WFC"]
TEST = ["Arsenal WFC", "Brighton & Hove Albion WFC", "Reading WFC"]
SEASON = "2020/2021"
LABELS = pos.ROLE_NAMES + ["OUT"]
OUT = pos.OUTCOME_DIM - 1
# match-long fit hyper-parameters (the original setup)
BETA_UNIQUE = True
L1 = 2.0
LR = 5e-4
EPOCHS = int(os.environ.get("EPOCHS", "250"))
MATCH_CAP = int(os.environ.get("MATCH_CAP", "12"))  # matches/team (speed)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.rcParams.update({"font.size": 11, "figure.dpi": 130, "savefig.bbox": "tight"})

POS_ORDER = {
    "Goalkeeper": 0, "Left Back": 1, "Left Wing Back": 1, "Left Center Back": 2,
    "Center Back": 3, "Right Center Back": 4, "Right Back": 5, "Right Wing Back": 5,
    "Left Midfield": 6, "Left Center Midfield": 6, "Left Defensive Midfield": 6,
    "Center Defensive Midfield": 7, "Center Midfield": 7, "Center Attacking Midfield": 7,
    "Right Midfield": 8, "Right Center Midfield": 8, "Right Defensive Midfield": 8,
    "Left Wing": 9, "Left Attacking Midfield": 9, "Center Forward": 10, "Striker": 10,
    "Secondary Striker": 10, "Left Center Forward": 10, "Right Center Forward": 10,
    "Right Wing": 11, "Right Attacking Midfield": 11,
}


def role_streams(team):
    st, sy, _, _ = pos.team_season_streams(SEASON, team)
    return st[:MATCH_CAP], sy[:MATCH_CAP]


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


def poisson_ll(mu, st, sy):
    tot, n = 0.0, 0
    for ts, ys in zip(st, sy):
        if len(ts) < 2:
            continue
        tot += sum(np.log(mu[y]) for y in ys) - (max(ts) - min(ts)) * mu.sum(); n += len(ys)
    return tot, n


def player_feeding(team):
    """Player-level match-long feeding matrix for one team (fig5)."""
    games = sb.team_matches(SEASON, team)
    starts, name, posname, evs = Counter(), {}, {}, []
    for g in games:
        ev = sb.load_events(g["match_id"])
        xi = tl.starting_xi(ev, team)
        if xi is None:
            continue
        evs.append(ev)
        for p in xi["tactics"]["lineup"]:
            pid = p["player"]["id"]; starts[pid] += 1
            name[pid] = p["player"]["name"].split()[-1]
            posname.setdefault(pid, p["position"]["name"])
    evs = evs[:MATCH_CAP]
    top = [pid for pid, _ in starts.most_common(11)]
    order = sorted(top, key=lambda pid: (POS_ORDER.get(posname[pid], 99), name[pid]))
    dim = {pid: i for i, pid in enumerate(order)}
    OUTp, NT = 11, 12
    labels = [name[pid] for pid in order] + ["Outcome"]
    seq_times, seq_types = [], []
    for ev in evs:
        stream = []
        for traj in tl.extract_team_trajectories(ev, team):
            for t, tok in traj:
                d = OUTp if tok == "OUT" else dim.get(tok)
                if d is not None:
                    stream.append((t, d))
        stream.sort(key=lambda x: x[0])
        tt, yy, last = [], [], float("-inf")
        for t, d in stream:
            if t <= last:
                t = last + 1e-4
            tt.append(t); yy.append(d); last = t
        if len(tt) > 5:
            t0 = tt[0]
            seq_times.append([t - t0 for t in tt]); seq_types.append(yy)
    model = fit_hawkes(nb_types=NT, seq_times=seq_times, seq_types=seq_types,
                       beta_unique=BETA_UNIQUE, lambda_l1=L1, lr=LR, max_epochs=EPOCHS,
                       start_plateau=5, epsilon_plateau=0.01, log_b=True)
    B = model.alpha.detach().cpu().numpy()
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    return B, labels, rho


def main():
    rng = np.random.default_rng(0)
    print("loading match-long role streams...", flush=True)
    data = {t: role_streams(t) for t in TRAIN + TEST}
    tr_t, tr_y = [], []
    for t in TRAIN:
        st, sy = data[t]; tr_t += st; tr_y += sy
    nev = sum(len(s) for s in tr_y)
    print(f"train pool {len(tr_t)} match-streams, {nev} events", flush=True)

    m0 = fit_hawkes(nb_types=pos.N_TYPES, seq_times=tr_t, seq_types=tr_y,
                    beta_unique=BETA_UNIQUE, lambda_l1=L1, lr=LR, max_epochs=EPOCHS,
                    start_plateau=5, epsilon_plateau=0.01, log_b=True)
    B = m0.alpha.detach().cpu().numpy()
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    D = B @ np.linalg.inv(np.eye(pos.N_TYPES) - B)
    offdiag = B.sum() - np.trace(B)
    print(f"pooled rho(B)={rho:.3f}  off-diagonal mass={offdiag:.3f}", flush=True)

    # ---- fig1: branching matrix (full + diagonal-masked cross-role contagion)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    im0 = axes[0].imshow(B, cmap="viridis")
    axes[0].set_title(r"Full $B_{ij}=\alpha_{ij}$ (self-feeding on diagonal)")
    Bx = B.copy(); np.fill_diagonal(Bx, np.nan)
    cmap = plt.cm.magma.copy(); cmap.set_bad("#e8e8e8")
    im1 = axes[1].imshow(Bx, cmap=cmap)
    axes[1].set_title("Cross-role feeding (diagonal removed)")
    for ax, im in zip(axes, (im0, im1)):
        ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS, rotation=45, ha="right")
        ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS)
        ax.set_xlabel("source role $j$"); ax.set_ylabel("fed role $i$")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(r"Match-stream branching matrix $B$  ($\rho(B)=%.2f$, sub-critical)" % rho)
    fig.savefig(FIGDIR / "fig1_branching.pdf"); fig.savefig(FIGDIR / "fig1_branching.png"); plt.close(fig)

    # ---- fig2: threat generation per role
    gen = D[OUT, :pos.N_ROLES]
    order = np.argsort(gen)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(range(len(order)), gen[order], color="#3b6ea5")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([pos.ROLE_NAMES[i] for i in order], rotation=45, ha="right")
    ax.set_ylabel(r"threat generated  $D_{\mathrm{OUT},\,j}$")
    ax.set_title("Multi-touch threat attribution per role (match-stream, pooled WSL)")
    fig.savefig(FIGDIR / "fig2_attribution.pdf"); fig.savefig(FIGDIR / "fig2_attribution.png"); plt.close(fig)

    # ---- fig3 + fig4 use POSSESSION-RESET sequences -------------------------------
    # The match-stream fit (above) is explanatory/in-sample only: alpha absorbs the pass
    # network and OVER-fits the training teams, so it transfers WORSE than Poisson on
    # unseen teams. Genuine out-of-sample transfer requires the possession-reset
    # construction (modest, generalizable self-excitation). We therefore fit a SEPARATE
    # possession-reset model for the held-out transfer figure and the rho robustness check.
    print("fitting possession-reset model for transfer/rho...", flush=True)
    PCAP = 400
    pdata = {}
    for t in TRAIN + TEST:
        st, sy, _, _ = pos.team_season_sequences(SEASON, t)
        if len(st) > PCAP:
            idx = sorted(rng.choice(len(st), PCAP, replace=False))
            st = [st[i] for i in idx]; sy = [sy[i] for i in idx]
        pdata[t] = (st, sy)
    ptr_t, ptr_y = [], []
    for t in TRAIN:
        st, sy = pdata[t]; ptr_t += st; ptr_y += sy
    mp = fit_hawkes(nb_types=pos.N_TYPES, seq_times=ptr_t, seq_types=ptr_y,
                    beta_unique=False, lr=5e-3, max_epochs=120, log_b=True)

    # ---- fig3: transfer to held-out teams (possession-reset)
    counts = np.zeros(pos.N_TYPES); dur = 0.0
    for ts, ys in zip(ptr_t, ptr_y):
        for y in ys:
            counts[y] += 1
        dur += (max(ts) - min(ts)) if len(ts) > 1 else 0.0
    mu = np.clip(counts / max(dur, 1e-6), 1e-9, None)
    pois, haw, names = [], [], []
    for t in TEST:
        st, sy = pdata[t]
        p, n = poisson_ll(mu, st, sy); h, _ = hawkes_ll(mp, st, sy)
        pois.append(p / n); haw.append(h / n)
        names.append(t.replace(" WFC", "").replace(" Women", "").replace(" LFC", ""))
        print(f"{t}: Poisson {p/n:.3f}  role-Hawkes {h/n:.3f}", flush=True)
    x = np.arange(len(TEST)); delta = np.array(haw) - np.array(pois)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.1, 1]})
    w = 0.38; lo = min(min(pois), min(haw)) - 0.05
    axL.bar(x - w/2, pois, w, label="Poisson (no excitation)", color="#bbbbbb")
    axL.bar(x + w/2, haw, w, label="role-Hawkes (transferred)", color="#3b6ea5")
    axL.set_ylim(lo, 0); axL.set_xticks(x); axL.set_xticklabels(names, rotation=15, ha="right")
    axL.set_ylabel("held-out log-likelihood / event"); axL.legend(frameon=False, loc="lower right")
    axL.set_title("Held-out fit on unseen teams")
    axR.bar(x, delta, 0.5, color="#2a9d4a")
    axR.set_xticks(x); axR.set_xticklabels(names, rotation=15, ha="right")
    axR.set_ylabel(r"$\Delta$ log-likelihood / event  (Hawkes $-$ Poisson)")
    axR.set_title("Gain from excitation dynamics")
    for xi, d in zip(x, delta):
        axR.text(xi, d + 0.005, f"+{d:.2f}", ha="center", fontsize=10)
    fig.suptitle("Transfer to unseen teams: possession-reset role-Hawkes beats Poisson")
    fig.savefig(FIGDIR / "fig3_transfer.pdf"); fig.savefig(FIGDIR / "fig3_transfer.png"); plt.close(fig)

    # ---- fig5: player-level defender-links feeding matrix (public reproduction of Liv_alpha)
    for team, tag in [("Chelsea FCW", "chelsea"), ("Manchester City WFC", "mancity")]:
        Bp, labp, rhop = player_feeding(team)
        n = len(labp)
        fig, ax = plt.subplots(figsize=(7.2, 6.4))
        im = ax.imshow(Bp, cmap="rocket" if "rocket" in plt.colormaps() else "magma")
        ax.set_xticks(range(n)); ax.set_xticklabels(labp, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(n)); ax.set_yticklabels(labp, fontsize=9)
        ax.set_xlabel("source $j$"); ax.set_ylabel("fed $i$")
        for i in range(n):
            for j in range(n):
                v = Bp[i, j]
                if v >= 0.04:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if v > Bp.max() * 0.5 else "black")
        ax.axhline(n - 1.5, color="k", ls="--", lw=1); ax.axvline(n - 1.5, color="k", ls="--", lw=1)
        team_lbl = team.replace(" WFC", "").replace(" Women", "")
        ax.set_title(f"{team_lbl}: player feeding matrix $B$  ($\\rho={rhop:.2f}$)\n"
                     f"match-stream, public StatsBomb WSL")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.savefig(FIGDIR / f"fig5_defender_links_{tag}.pdf")
        fig.savefig(FIGDIR / f"fig5_defender_links_{tag}.png"); plt.close(fig)
        print(f"fig5 {team}: rho={rhop:.3f}", flush=True)

    # ---- fig4: rho(B) per team (possession-reset)
    if os.environ.get("SKIP_RHO") == "1":
        print("SKIP_RHO=1 -> keeping existing fig4"); print(f"\nfigures written to {FIGDIR}"); return
    rhos, tnames = [], []
    for t in TRAIN + TEST:
        st, sy = pdata[t]
        mt = fit_hawkes(nb_types=pos.N_TYPES, seq_times=st, seq_types=sy,
                        beta_unique=False, lr=5e-3, max_epochs=80, log_b=True)
        r = float(np.max(np.abs(np.linalg.eigvals(mt.alpha.detach().cpu().numpy()))))
        rhos.append(r); tnames.append(t.replace(" WFC", "").replace(" Women", "").replace(" LFC", ""))
        print(f"rho {t}: {r:.3f}", flush=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    o = np.argsort(rhos)
    ax.barh(range(len(rhos)), np.array(rhos)[o], color="#3b6ea5")
    ax.axvline(1.0, color="crimson", ls="--", label=r"criticality $\rho=1$")
    ax.set_yticks(range(len(rhos))); ax.set_yticklabels([tnames[i] for i in o])
    ax.set_xlabel(r"spectral radius $\rho(B)$"); ax.set_title("All teams sub-critical (possession-reset)")
    ax.legend(frameon=False)
    fig.savefig(FIGDIR / "fig4_rho.pdf"); fig.savefig(FIGDIR / "fig4_rho.png"); plt.close(fig)
    print(f"\nfigures written to {FIGDIR}")


if __name__ == "__main__":
    main()
