# Data

## Football — StatsBomb open data (auto-downloaded)

The football experiments use the **public StatsBomb open data** (FA Women's Super League).
Nothing needs to be downloaded by hand: `pipeline/statsbomb_io.py` fetches each match /
event / lineup file from the public GitHub mirror on first use and caches it under
`data/statsbomb/`. That folder is git-ignored and fully re-downloadable.

- Source: https://github.com/statsbomb/open-data
- Competition used: FA WSL (competition id `37`).
- First run of an experiment populates `data/statsbomb/{matches,events,lineups}/`.

The JSON files are only ever read *as data* (never imported), so untrusted-code risks do
not apply.

## Seismicity — USGS Southern California catalogue

`seismicity/socal_2019.csv` is a Southern California earthquake catalogue (USGS ComCat,
2019, magnitude ≥ 3, includes the Ridgecrest M7.1 sequence). Columns: `time`, `mag`
(plus others). Used by `experiments/seismicity/fit_etas.py` and `fit_etas_framework.py`.

- Source: USGS Earthquake Catalog, https://earthquake.usgs.gov/
