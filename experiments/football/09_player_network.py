"""fig5, redesigned: the player-level feeding matrix as a network on a football pitch.

The match-long fit makes B_{ij}=alpha read as player-to-player "feeding" (the kernel absorbs
the pass network). A heatmap buries the structure under the self-excitation diagonal; here we
drop the diagonal and draw the off-diagonal excitation as directed edges between players placed
at their pitch positions. Defender->defender links (the build-up cluster that first motivated
this check) are highlighted, and edges into the Outcome node show who drives threat.

Writes fig5_defender_links_<team>.pdf/.png (same names the paper includes). Usage:
  python -I 09_player_network.py
"""
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(max(1, (os.cpu_count() or 2)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline import timelines as tl
from pipeline import statsbomb_io as sb
from openhawkes.inference import fit_hawkes

FIGDIR = ROOT / "figures"; FIGDIR.mkdir(exist_ok=True)
SEASON = "2020/2021"
MATCH_CAP = int(os.environ.get("MATCH_CAP", "12"))
BETA_UNIQUE, L1, LR, EPOCHS = True, 2.0, 5e-4, int(os.environ.get("EPOCHS", "250"))
TEAMS = [("Chelsea FCW", "chelsea"), ("Manchester City WFC", "mancity")]
TOP_EDGES = 16          # strongest player->player links to draw (keeps it readable)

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
# StatsBomb position -> schematic pitch coordinate (x in [0,120] attack right, y in [0,80]).
POS_XY = {
    "Goalkeeper": (8, 40),
    "Right Back": (30, 12), "Right Wing Back": (34, 9), "Right Center Back": (27, 27),
    "Center Back": (26, 40), "Left Center Back": (27, 53), "Left Back": (30, 68),
    "Left Wing Back": (34, 71),
    "Right Defensive Midfield": (48, 27), "Center Defensive Midfield": (46, 40),
    "Left Defensive Midfield": (48, 53),
    "Right Midfield": (62, 14), "Right Center Midfield": (62, 29), "Center Midfield": (60, 40),
    "Left Center Midfield": (62, 51), "Left Midfield": (62, 66),
    "Right Attacking Midfield": (78, 28), "Center Attacking Midfield": (78, 40),
    "Left Attacking Midfield": (78, 52),
    "Right Wing": (92, 14), "Left Wing": (92, 66),
    "Right Center Forward": (100, 30), "Center Forward": (104, 40), "Striker": (104, 40),
    "Secondary Striker": (90, 40), "Left Center Forward": (100, 50),
}
OUTCOME_XY = (116, 40)


def line_of(posname):
    """Coarse unit line for colouring/highlighting."""
    if posname == "Goalkeeper":
        return "GK"
    if "Back" in posname:
        return "DEF"
    if "Wing" in posname or "Forward" in posname or "Striker" in posname:
        return "FWD"
    if "Midfield" in posname:
        return "MID"
    return "MID"


LINE_COLOR = {"GK": "#6b7280", "DEF": "#2563eb", "MID": "#16a34a", "FWD": "#dc2626"}


def player_feeding(team):
    """Match-long player feeding matrix B, player surnames, positions, spectral radius."""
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
    labels = [name[pid] for pid in order]
    poss = [posname[pid] for pid in order]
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
    return B, labels, poss, rho


def draw_pitch(ax):
    ax.set_xlim(-2, 122); ax.set_ylim(-3, 83); ax.set_aspect("equal"); ax.axis("off")
    green = "#f3f7f2"
    ax.add_patch(plt.Rectangle((0, 0), 120, 80, facecolor=green, edgecolor="#9fb8a3", lw=1.5, zorder=0))
    line = dict(color="#9fb8a3", lw=1.3, zorder=1)
    ax.plot([60, 60], [0, 80], **line)
    ax.add_patch(Circle((60, 40), 9.15, fill=False, **line))
    for x0 in (0, 102):                              # penalty boxes
        ax.add_patch(plt.Rectangle((x0, 18), 18, 44, fill=False, **line))
    ax.add_patch(plt.Rectangle((0, 30), 6, 20, fill=False, **line))
    ax.add_patch(plt.Rectangle((114, 30), 6, 20, fill=False, **line))


def place(positions):
    """Pitch (x,y) per node, jittering exact duplicates so nodes never overlap."""
    used, xy = {}, []
    for p in positions:
        base = POS_XY.get(p, (60, 40))
        k = used.get(base, 0); used[base] = k + 1
        dx, dy = (0, 0) if k == 0 else ((-1) ** k * 4 * ((k + 1) // 2), (-1) ** k * 4 * ((k + 1) // 2))
        xy.append((base[0] + dx, base[1] + dy))
    return xy


def draw_network(ax, B, labels, positions, rho, title):
    draw_pitch(ax)
    n = len(labels)
    xy = place(positions)
    lines = [line_of(p) for p in positions]
    Boff = B[:n, :n].copy(); np.fill_diagonal(Boff, 0.0)      # drop self-excitation
    threat = B[11, :n] if B.shape[0] > n else np.zeros(n)     # feeding into Outcome

    # ---- edges: the TOP_EDGES strongest player->player links (j feeds i) ----
    pairs = [(Boff[i, j], j, i) for i in range(n) for j in range(n) if i != j]
    pairs.sort(reverse=True)
    wmax = pairs[0][0] if pairs else 1.0
    for w, j, i in pairs[:TOP_EDGES]:
        if w <= 0:
            continue
        dd = lines[i] in ("DEF", "GK") and lines[j] in ("DEF", "GK")
        col = "#d97706" if dd else "#8a94a6"                  # defender-build-up links in amber
        a = FancyArrowPatch(xy[j], xy[i], arrowstyle="-|>", mutation_scale=11,
                            lw=0.6 + 5.0 * w / wmax, color=col,
                            alpha=0.85 if dd else 0.5, zorder=3,
                            connectionstyle="arc3,rad=0.12",
                            shrinkA=11, shrinkB=12)
        ax.add_patch(a)

    # ---- threat edges into the goal (Outcome) ----
    if threat.max() > 0:
        for i in np.argsort(threat)[::-1][:4]:
            if threat[i] <= 0:
                continue
            a = FancyArrowPatch(xy[i], OUTCOME_XY, arrowstyle="-|>", mutation_scale=12,
                                lw=0.6 + 4.0 * threat[i] / threat.max(), color="#b91c1c",
                                alpha=0.55, zorder=2, connectionstyle="arc3,rad=0.05",
                                shrinkA=12, shrinkB=12, linestyle=(0, (4, 2)))
            ax.add_patch(a)

    # ---- nodes ----
    outstr = Boff.sum(axis=0) + Boff.sum(axis=1)              # total feeding activity
    smax = outstr.max() if outstr.max() > 0 else 1.0
    for i in range(n):
        r = 2.6 + 3.2 * outstr[i] / smax
        ax.add_patch(Circle(xy[i], r, facecolor=LINE_COLOR[lines[i]], edgecolor="white",
                            lw=1.4, zorder=5))
        ax.text(xy[i][0], xy[i][1] - r - 1.6, labels[i], ha="center", va="top", fontsize=8,
                zorder=6, color="#1f2937")
    # Outcome / goal node
    ax.add_patch(Circle(OUTCOME_XY, 3.0, facecolor="#111827", edgecolor="white", lw=1.4, zorder=5))
    ax.text(OUTCOME_XY[0], OUTCOME_XY[1] - 4.6, "Goal", ha="center", va="top", fontsize=8,
            color="#111827", zorder=6)
    ax.set_title(f"{title}   ($\\rho={rho:.2f}$)", fontsize=12)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax, (team, tag) in zip(axes, TEAMS):
        print(f"fitting {team}...", flush=True)
        B, labels, poss, rho = player_feeding(team)
        lbl = team.replace(" WFC", "").replace(" Women", "").replace(" FCW", "")
        draw_network(ax, B, labels, poss, rho, lbl)
        print(f"  {team}: rho={rho:.3f}", flush=True)
    # legend
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=l)
               for l, c in [("Goalkeeper", LINE_COLOR["GK"]), ("Defender", LINE_COLOR["DEF"]),
                            ("Midfielder", LINE_COLOR["MID"]), ("Forward", LINE_COLOR["FWD"])]]
    handles += [Line2D([0], [0], color="#d97706", lw=3, label="defender build-up link"),
                Line2D([0], [0], color="#b91c1c", lw=3, ls="--", label="threat into goal")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Player feeding networks (match-long $B=\\alpha$), public StatsBomb WSL",
                 fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGDIR / "fig5_player_networks.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / "fig5_player_networks.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figures written to {FIGDIR}")


if __name__ == "__main__":
    main()
