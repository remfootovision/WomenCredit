"""Validation: extract a full team-season of possession timelines and report statistics.

Run:  python experiments/01_extract_season.py "Chelsea FCW" 2020/2021
Downloads (and caches) all of the team's WSL matches for the season.
"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline import statsbomb_io as sb
from pipeline import timelines as tl


def main(team: str, season: str) -> None:
    games = sb.team_matches(season, team)
    print(f"{team} — {season}: {len(games)} matchs")

    formations = collections.Counter()
    n_traj = n_touch = n_out = n_traj_with_out = 0
    traj_lengths = []

    for g in games:
        mid = g["match_id"]
        events = sb.load_events(mid)
        xi = tl.starting_xi(events, team)
        if xi is not None:
            formations[xi["tactics"]["formation"]] += 1
        trajs = tl.extract_team_trajectories(events, team)
        n_traj += len(trajs)
        for t in trajs:
            touches = [tok for _, tok in t if tok != "OUT"]
            outs = [tok for _, tok in t if tok == "OUT"]
            n_touch += len(touches)
            n_out += len(outs)
            traj_lengths.append(len(t))
            if outs:
                n_traj_with_out += 1

    print(f"  possessions (trajectoires) : {n_traj}")
    print(f"  touches totales            : {n_touch}")
    print(f"  outcomes                   : {n_out}")
    print(f"  possessions avec outcome   : {n_traj_with_out} ({100*n_traj_with_out/max(n_traj,1):.1f}%)")
    print(f"  longueur moyenne trajectoire: {sum(traj_lengths)/max(len(traj_lengths),1):.2f} evts")
    print(f"  formations de depart        : {dict(formations.most_common())}")


if __name__ == "__main__":
    team = sys.argv[1] if len(sys.argv) > 1 else "Chelsea FCW"
    season = sys.argv[2] if len(sys.argv) > 2 else "2020/2021"
    main(team, season)
