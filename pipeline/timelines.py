"""Turn StatsBomb events into ball-perspective, possession-level timelines.

For a given team, each StatsBomb *possession* becomes one trajectory: a time-ordered list
of (time_seconds, token) where ``token`` is the acting player's id for an on-ball touch, or
the string ``"OUT"`` for an outcome event. Outcome = the ball entering the opponent penalty
box, or a shot with StatsBomb xG >= XG_THRESHOLD (a reproducible public substitute for the
proprietary Footovision outcome model).

StatsBomb normalises coordinates so the team in possession always attacks toward x=120 on a
120x80 pitch; this is verified empirically (both teams yield non-trivial outcome counts).
"""
from __future__ import annotations

from typing import Optional

# Opponent penalty box on the 120x80 StatsBomb pitch (attacking team shoots toward x=120).
BOX_X_MIN = 102.0
BOX_Y_MIN = 18.0
BOX_Y_MAX = 62.0
XG_THRESHOLD = 0.25

# On-ball event types that count as a "touch" by the acting player.
ONBALL_TYPES = frozenset({
    "Pass", "Carry", "Shot", "Dribble", "Ball Recovery",
    "Miscontrol", "Clearance", "Goal Keeper", "Foul Won",
})

Token = object  # int player id or "OUT"
Trajectory = list  # list[tuple[float, Token]]


def event_time(e: dict) -> float:
    """Absolute time in seconds from kick-off (periods assumed 45 min for alignment).

    Uses StatsBomb's millisecond ``timestamp`` ("HH:MM:SS.mmm", time within the period)
    rather than the integer minute/second fields: the latter collapses many events onto
    the same second, creating Δt=0 ties that make the Hawkes likelihood ill-defined.
    """
    ts = e.get("timestamp")
    if ts:
        h, m, s = ts.split(":")
        within = int(h) * 3600 + int(m) * 60 + float(s)
    else:  # fallback to integer fields
        within = e["minute"] * 60 + e["second"]
    # Period base must exceed any within-period time (incl. stoppage): otherwise first-half
    # added time (within ~2800s) would overlap the second-half offset and make times
    # non-monotonic across the break. Possessions are also split on period change below.
    return (e["period"] - 1) * 100_000 + within


def _in_box(loc: Optional[list]) -> bool:
    return (
        loc is not None
        and loc[0] >= BOX_X_MIN
        and BOX_Y_MIN <= loc[1] <= BOX_Y_MAX
    )


def extract_team_trajectories(events: list[dict], team_name: str) -> list[Trajectory]:
    """Possession-level trajectories for ``team_name`` from one match's events.

    Returns a list of non-empty trajectories; each is a list of (t_seconds, token).
    """
    trajectories: list[Trajectory] = []
    current: Trajectory = []
    current_possession = None
    current_period = None
    reached_box = False

    for e in events:
        possession = e.get("possession")
        period = e.get("period")
        if possession != current_possession or period != current_period:
            if current:
                trajectories.append(current)
            current, current_possession, current_period, reached_box = [], possession, period, False

        if (e.get("possession_team") or {}).get("name") != team_name:
            continue

        etype = e["type"]["name"]
        player = e.get("player") or {}
        pid = player.get("id")

        if etype in ONBALL_TYPES and pid is not None:
            current.append((event_time(e), pid))

        # Outcome detection: first box entry of the possession, or a high-xG shot.
        end_loc = None
        if etype == "Pass" and (e["pass"].get("outcome") is None):
            end_loc = e["pass"].get("end_location")
        elif etype == "Carry":
            end_loc = (e.get("carry") or {}).get("end_location")

        entered_box = (_in_box(e.get("location")) or _in_box(end_loc)) and not reached_box
        high_xg = etype == "Shot" and (e["shot"].get("statsbomb_xg") or 0.0) >= XG_THRESHOLD
        if entered_box or high_xg:
            current.append((event_time(e), "OUT"))
            reached_box = True

    if current:
        trajectories.append(current)
    return [t for t in trajectories if t]


def starting_xi(events: list[dict], team_name: str) -> Optional[dict]:
    """Return the Starting XI event dict (formation + lineup) for ``team_name``, if present."""
    for e in events:
        if e["type"]["name"] == "Starting XI" and e["team"]["name"] == team_name:
            return e
    return None
