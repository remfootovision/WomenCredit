"""Assign players to a formation-agnostic ROLE taxonomy from the Starting XI.

The paper's rigid 1..11 scheme only mapped cleanly onto two formations (4-2-3-1 and
4-3-3). In the FA WSL most teams use a back three (3-4-3, 3-4-2-1, 3-5-1-1, ...) or a
flat 4-4-2 / 4-1-2-1-2, so a 4231/433 whitelist discards the majority of matches and
biases the sample toward a few homogeneous top teams. That kills the heterogeneity that
gives exogenous features a chance, and an arbitrary whitelist is hard to defend to a
reviewer.

Instead every StatsBomb position maps onto a 3x3 lane x line grid plus a goalkeeper:

    1  GK
    2  DEF_L     3  DEF_C     4  DEF_R      (full/wing backs, all central defenders)
    5  MID_L     6  MID_C     7  MID_R      (holding + central/attacking mids)
    8  FWD_L     9  FWD_C    10  FWD_R      (wingers / wide AMs / strikers)
    11 OUTCOME   (ball enters opponent box or high-xG shot)

The map is deliberately MANY-TO-ONE: a back three puts three centre-backs on DEF_C, two
strikers share FWD_C, etc. Dimensions are therefore *roles*, not individual slots, which
is what makes the scheme work for every formation. A role may be empty in a given match
(e.g. no DEF_L in a pure 3-4-3) -- that dimension simply receives no events that match.

Center Attacking Midfield is folded into MID_C, matching the paper's choice to keep
CAM/CM/CDM on the central dimension. Substitutes inherit the role of the player they
replace, so a match is used in full (no truncation at the first substitution).
"""
from __future__ import annotations

from typing import Optional

from . import timelines as tl

# 1-indexed role dimensions
ROLE_NAMES = ["GK", "DEF_L", "DEF_C", "DEF_R", "MID_L", "MID_C", "MID_R",
              "FWD_L", "FWD_C", "FWD_R"]
N_ROLES = len(ROLE_NAMES)          # 10 player roles
OUTCOME_DIM = N_ROLES + 1          # 11 (1-indexed)
N_TYPES = N_ROLES + 1              # total Hawkes types (10 roles + outcome)

_ROLE_INDEX = {name: i + 1 for i, name in enumerate(ROLE_NAMES)}  # name -> 1..10

# Every StatsBomb position name seen in the FA WSL maps to exactly one role.
POSITION_TO_ROLE: dict[str, str] = {
    "Goalkeeper": "GK",
    # back line
    "Left Back": "DEF_L", "Left Wing Back": "DEF_L",
    "Right Back": "DEF_R", "Right Wing Back": "DEF_R",
    "Center Back": "DEF_C", "Left Center Back": "DEF_C", "Right Center Back": "DEF_C",
    # midfield line
    "Left Midfield": "MID_L", "Left Center Midfield": "MID_L",
    "Left Defensive Midfield": "MID_L",
    "Right Midfield": "MID_R", "Right Center Midfield": "MID_R",
    "Right Defensive Midfield": "MID_R",
    "Center Midfield": "MID_C", "Center Defensive Midfield": "MID_C",
    "Center Attacking Midfield": "MID_C",
    # forward line
    "Left Wing": "FWD_L", "Left Attacking Midfield": "FWD_L",
    "Right Wing": "FWD_R", "Right Attacking Midfield": "FWD_R",
    "Center Forward": "FWD_C", "Striker": "FWD_C", "Secondary Striker": "FWD_C",
    "Left Center Forward": "FWD_C", "Right Center Forward": "FWD_C",
}


def _position_dim(position_name: str) -> Optional[int]:
    role = POSITION_TO_ROLE.get(position_name)
    return _ROLE_INDEX[role] if role is not None else None


def player_dim_map(events: list[dict], team: str) -> Optional[dict[int, int]]:
    """player_id -> role dimension (1..N_ROLES), including substitutes who inherit the
    role of the player they replace. Returns None only if there is no usable Starting XI
    or some starter has an unknown position (so the match would be partly unmapped)."""
    xi = tl.starting_xi(events, team)
    if xi is None:
        return None
    mapping: dict[int, int] = {}
    for p in xi["tactics"]["lineup"]:
        dim = _position_dim(p["position"]["name"])
        if dim is None:
            return None  # unknown position -> cannot map this match safely
        mapping[p["player"]["id"]] = dim
    if len(mapping) < N_ROLES:  # need the full XI mapped (10 outfield roles + GK = 11 players)
        return None
    # substitutes inherit the role of the outgoing player
    for e in events:
        if e["type"]["name"] != "Substitution" or (e.get("team") or {}).get("name") != team:
            continue
        out = (e.get("player") or {}).get("id")
        rep = ((e.get("substitution") or {}).get("replacement") or {}).get("id")
        if out in mapping and rep is not None:
            mapping[rep] = mapping[out]
    return mapping


# A real possession lasts seconds; anything longer is a StatsBomb timestamp glitch
# (e.g. an event mislabelled with the wrong period / a 00:00:00 timestamp mid-possession).
MAX_POSSESSION_SECONDS = 120.0


def match_to_sequences(events: list[dict], team: str):
    """Return (seq_times, seq_types) for one match: lists of possession trajectories with
    0-indexed role types (0..N_ROLES), times relative to each possession's start.
    Uses the full match (substitutes inherit roles). Returns ([], []) if discarded.

    Guards against corrupt timestamps: events that go backwards in time within a
    possession are dropped, and any possession whose span is implausibly long is discarded.
    """
    dim_map = player_dim_map(events, team)
    if dim_map is None:
        return [], []

    seq_times: list[list[float]] = []
    seq_types: list[list[int]] = []
    for traj in tl.extract_team_trajectories(events, team):
        times, types = [], []
        last_t = float("-inf")
        for t, token in traj:
            if t < last_t:
                continue  # out-of-order timestamp (data glitch) -> skip
            if token == "OUT":
                dim = OUTCOME_DIM
            else:
                dim = dim_map.get(token)
                if dim is None:
                    continue  # touch by an unmapped player -> skip token
            times.append(t)
            types.append(dim - 1)  # 0-indexed for fit_hawkes
            last_t = t
        if times and (times[-1] - times[0]) <= MAX_POSSESSION_SECONDS:
            t0 = times[0]
            seq_times.append([t - t0 for t in times])
            seq_types.append(types)
    return seq_times, seq_types


def match_to_stream(events: list[dict], team: str):
    """Return (seq_times, seq_types) for one match as a SINGLE match-long sequence.

    Unlike :func:`match_to_sequences` (which resets time per possession), this keeps every
    on-ball touch of the match in one continuous event-time stream (0-indexed role types).
    In this regime the exponential Hawkes kernel absorbs the lag structure of the pass /
    transition network into alpha, so B_{ij} reads as role-to-role "feeding". The
    possession-reset variant instead pushes that circulation into the per-possession
    baseline and leaves only same-actor micro-bursts on the diagonal.

    Returns ([], []) if the match cannot be mapped, else a one-element list per side so the
    caller can concatenate matches into a batched corpus.
    """
    dim_map = player_dim_map(events, team)
    if dim_map is None:
        return [], []

    stream: list[tuple[float, int]] = []
    for traj in tl.extract_team_trajectories(events, team):
        for t, token in traj:
            if token == "OUT":
                dim = OUTCOME_DIM
            else:
                dim = dim_map.get(token)
                if dim is None:
                    continue
            stream.append((t, dim - 1))
    if len(stream) <= 5:
        return [], []
    stream.sort(key=lambda x: x[0])
    times, types, last = [], [], float("-inf")
    for t, dim in stream:
        if t <= last:
            t = last + 1e-4  # enforce strict ordering for the kernel
        times.append(t)
        types.append(dim)
        last = t
    t0 = times[0]
    return [[t - t0 for t in times]], [types]


def team_season_streams(season: str, team: str):
    """Match-long streams for a team over a WSL season (one sequence per usable match).
    Returns (seq_times, seq_types, n_matches_used, n_matches_total)."""
    from . import statsbomb_io as sb

    games = sb.team_matches(season, team)
    all_times: list[list[float]] = []
    all_types: list[list[int]] = []
    used = 0
    for g in games:
        events = sb.load_events(g["match_id"])
        st, sy = match_to_stream(events, team)
        if st:
            used += 1
            all_times.extend(st)
            all_types.extend(sy)
    return all_times, all_types, used, len(games)


def role_player_map(events: list[dict], team: str) -> Optional[dict[int, list[int]]]:
    """role dimension (1..N_ROLES) -> list of player_ids assigned to it this match."""
    dim_map = player_dim_map(events, team)
    if dim_map is None:
        return None
    out: dict[int, list[int]] = {d: [] for d in range(1, N_ROLES + 1)}
    for pid, dim in dim_map.items():
        out[dim].append(pid)
    return out


def team_season_sequences(season: str, team: str):
    """Concatenate possession trajectories for a team over a WSL season.
    Returns (seq_times, seq_types, n_matches_used, n_matches_total)."""
    from . import statsbomb_io as sb

    games = sb.team_matches(season, team)
    all_times: list[list[float]] = []
    all_types: list[list[int]] = []
    used = 0
    for g in games:
        events = sb.load_events(g["match_id"])
        st, sy = match_to_sequences(events, team)
        if st:
            used += 1
            all_times.extend(st)
            all_types.extend(sy)
    return all_times, all_types, used, len(games)
