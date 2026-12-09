"""Assemble fit-ready data: possession sequences + per-role feature tensors.

Feature window (first half of season) is disjoint from the modelling window (second half),
avoiding leakage between the features X and the Hawkes fit (as in the paper).

Roles can be shared by several players (a back three -> three centre-backs on DEF_C), so a
role's feature vector is the mean of the z-scored features of the players filling it in that
match. Empty roles and the outcome dimension get zeros.
"""
from __future__ import annotations

import numpy as np

from . import statsbomb_io as sb
from . import positions as pos
from . import features as ft


def team_model_data(season: str, team: str, player_feats: dict, n_features: int,
                    window: str = "second_half"):
    """Return (seq_times, seq_types, feats) for a team's modelling-window matches.

    seq_times/seq_types: lists of possession trajectories (0-indexed role types).
    feats: ndarray (S, n_features, N_TYPES); per-role player features (z-scored), repeated
           across the trajectories of each match; outcome dimension = zeros.
    """
    games = sorted(sb.team_matches(season, team), key=lambda g: g["match_date"])
    games = games[len(games) // 2:] if window == "second_half" else games[: len(games) // 2]

    all_t, all_y, feat_rows = [], [], []
    for g in games:
        events = sb.load_events(g["match_id"])
        role_map = pos.role_player_map(events, team)  # dim(1..N_ROLES) -> [player_ids]
        if role_map is None:
            continue
        st, sy = pos.match_to_sequences(events, team)
        if not st:
            continue
        dim_feat = np.zeros((n_features, pos.N_TYPES), dtype=np.float32)
        for dim in range(1, pos.N_ROLES + 1):
            vecs = [player_feats[pid] for pid in role_map[dim] if pid in player_feats]
            if vecs:
                dim_feat[:, dim - 1] = np.mean(vecs, axis=0)
        all_t.extend(st)
        all_y.extend(sy)
        feat_rows.extend([dim_feat] * len(st))

    feats = (np.stack(feat_rows, axis=0) if feat_rows
             else np.zeros((0, n_features, pos.N_TYPES), np.float32))
    return all_t, all_y, feats


def leave_one_team_out(season: str, teams: list[str], feature_window: str = "first_half"):
    """Build per-team modelling data with a shared z-scored feature table.

    Returns dict team -> (seq_times, seq_types, feats) over each team's second-half matches,
    with features computed on the first-half window across all teams.
    """
    pids, raw = ft.player_window_features(season, teams, window=feature_window)
    player_feats, _, _ = ft.zscore_table(pids, raw)
    data = {}
    for team in teams:
        data[team] = team_model_data(season, team, player_feats, ft.N_FEATURES,
                                      window="second_half")
    return data
