"""Loaders for StatsBomb open data with a local, re-downloadable cache.

Only reads JSON *as data* (never imports it), so planted-module risks do not apply.
All files are fetched from the public StatsBomb open-data GitHub mirror on first use
and cached under ``data/statsbomb/``.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

# FA Women's Super League identifiers (competition 37)
FA_WSL_COMPETITION = 37
FA_WSL_SEASONS = {
    "2018/2019": 4,
    "2019/2020": 42,
    "2020/2021": 90,
    "2023/2024": 281,
}

_RAW_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "statsbomb"


def _cached(rel_path: str) -> Any:
    """Return parsed JSON for ``rel_path`` (e.g. 'events/3775563.json'), downloading if absent."""
    local = _DATA_DIR / rel_path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        url = f"{_RAW_BASE}/{rel_path}"
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (trusted host)
            data = resp.read()
        local.write_bytes(data)
    with open(local, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_competitions() -> list[dict]:
    return _cached("competitions.json")


def load_matches(competition_id: int, season_id: int) -> list[dict]:
    return _cached(f"matches/{competition_id}/{season_id}.json")


def load_events(match_id: int) -> list[dict]:
    return _cached(f"events/{match_id}.json")


def load_lineups(match_id: int) -> list[dict]:
    return _cached(f"lineups/{match_id}.json")


def wsl_matches(season: str) -> list[dict]:
    """All FA WSL matches for a season label like '2020/2021'."""
    if season not in FA_WSL_SEASONS:
        raise KeyError(f"Unknown WSL season {season!r}; options: {list(FA_WSL_SEASONS)}")
    return load_matches(FA_WSL_COMPETITION, FA_WSL_SEASONS[season])


def team_matches(season: str, team_name: str) -> list[dict]:
    """WSL matches in ``season`` involving ``team_name`` (home or away)."""
    out = []
    for g in wsl_matches(season):
        if team_name in (g["home_team"]["home_team_name"], g["away_team"]["away_team_name"]):
            out.append(g)
    return out


def list_teams(season: str) -> list[str]:
    teams: set[str] = set()
    for g in wsl_matches(season):
        teams.add(g["home_team"]["home_team_name"])
        teams.add(g["away_team"]["away_team_name"])
    return sorted(teams)
