"""Per-player features computed from StatsBomb event data (public, reproducible).

These replace the proprietary Footovision features. Features that genuinely require
tracking data (distance covered, movements received) are NOT reproducible from StatsBomb
open data and are deliberately omitted; we document this. VAEP (via the public
`socceraction` library) is a planned addition (TODO).

Features mix offensive-involvement rates with strongly role-discriminative positional and
defensive signals (average pitch position, final-third share, defensive actions), so the
logistic kernel has something to distinguish a defender from a forward and can transfer
across teams. All features are rates per appearance (or shares), then z-scored across
players so the coefficients are comparable.
"""
from __future__ import annotations

import collections
import numpy as np

from . import statsbomb_io as sb

FEATURE_NAMES = [
    "involvement",       # on-ball touches per match
    "pass_completion",   # completed / attempted passes
    "prog_pass",         # progressive completed passes per match
    "cross",             # crosses per match
    "shot_assist",       # passes leading to a shot per match
    "dribble_success",   # completed dribbles per match
    "prog_carry",        # progressive carries per match
    "shot",              # shots per match
    "xg",                # summed shot xG per match
    "avg_x",             # mean pitch x of the player's actions (0-120): how advanced
    "final_third_share", # share of actions in the final third (x >= 80)
    "def_actions",       # defensive actions per match (recoveries, interceptions, ...)
]
N_FEATURES = len(FEATURE_NAMES)

_PROG_PASS_DX = 10.0
_PROG_CARRY_DX = 5.0
_FINAL_THIRD_X = 80.0
_DEF_TYPES = {"Interception", "Ball Recovery", "Clearance", "Block", "Pressure", "Duel"}


def _match_player_stats(events: list[dict], team: str, acc: dict[int, collections.Counter]):
    appeared: set[int] = set()
    for e in events:
        if (e.get("team") or {}).get("name") != team:
            continue
        pl = e.get("player") or {}
        pid = pl.get("id")
        if pid is None:
            continue
        appeared.add(pid)
        c = acc[pid]
        etype = e["type"]["name"]
        loc = e.get("location")
        if loc:
            c["x_sum"] += loc[0]
            c["loc_n"] += 1
            if loc[0] >= _FINAL_THIRD_X:
                c["final_third"] += 1
        if etype in _DEF_TYPES:
            c["def"] += 1
        if etype == "Pass":
            c["passes"] += 1
            if e["pass"].get("outcome") is None:
                c["passes_ok"] += 1
                end = e["pass"].get("end_location")
                if loc and end and (end[0] - loc[0]) >= _PROG_PASS_DX:
                    c["prog_pass"] += 1
            if e["pass"].get("cross"):
                c["cross"] += 1
            if e["pass"].get("shot_assist") or e["pass"].get("goal_assist"):
                c["shot_assist"] += 1
            c["touch"] += 1
        elif etype == "Carry":
            end = (e.get("carry") or {}).get("end_location")
            if loc and end and (end[0] - loc[0]) >= _PROG_CARRY_DX:
                c["prog_carry"] += 1
            c["touch"] += 1
        elif etype == "Dribble":
            if (e.get("dribble") or {}).get("outcome", {}).get("name") == "Complete":
                c["dribble_ok"] += 1
            c["touch"] += 1
        elif etype == "Shot":
            c["shot"] += 1
            c["xg"] += e["shot"].get("statsbomb_xg") or 0.0
            c["touch"] += 1
    for pid in appeared:
        acc[pid]["apps"] += 1


def player_window_features(season: str, teams: list[str], window: str = "first_half"):
    acc: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for team in teams:
        games = sorted(sb.team_matches(season, team), key=lambda g: g["match_date"])
        if window == "first_half":
            games = games[: len(games) // 2]
        elif window == "second_half":
            games = games[len(games) // 2:]
        for g in games:
            _match_player_stats(sb.load_events(g["match_id"]), team, acc)

    pids, rows = [], []
    for pid, c in acc.items():
        apps = max(c["apps"], 1)
        passes = max(c["passes"], 1)
        loc_n = max(c["loc_n"], 1)
        rows.append([
            c["touch"] / apps,
            c["passes_ok"] / passes,
            c["prog_pass"] / apps,
            c["cross"] / apps,
            c["shot_assist"] / apps,
            c["dribble_ok"] / apps,
            c["prog_carry"] / apps,
            c["shot"] / apps,
            c["xg"] / apps,
            c["x_sum"] / loc_n,
            c["final_third"] / loc_n,
            c["def"] / apps,
        ])
        pids.append(pid)
    return pids, np.asarray(rows, dtype=np.float64)


def zscore_table(pids, raw):
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-8] = 1.0
    z = (raw - mean) / std
    return {pid: z[i] for i, pid in enumerate(pids)}, mean, std
