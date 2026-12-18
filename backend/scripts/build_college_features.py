"""Build college production and college-team competition features per Sleeper player.

Sources (all public, fetched over GitHub):
- SportsDataverse cfbfastR-data ``player_stats/csv/player_stats_<year>.csv``
  (CFBD play-level player stats, FBS games, 2014-2025; CC BY 4.0,
  "Data: SportsDataverse (sportsdataverse.org)").
- nflverse ``draft_picks.csv`` (every NFL pick with college).
- DynastyProcess ``db_playerids.csv`` (Sleeper id -> college, draft year, birthdate).

The play-level file credits a passing touchdown to the passer in
``touchdown_player`` and carries the receiver on the same row, so receiving
and rushing touchdowns are counted as touchdown rows with that player as
receiver or rusher. Some postseason games are missing, so season totals run a
little under official ones; shares are taken against the same team's totals
over the same games, so they are consistent.

Output: one row per Sleeper player drafted (or first in the data) 2015 on,
with the matched college player id and these features (NaN when unmatched):

- ``col_share_final`` / ``col_share_best``: production share in the final /
  best college season. WR/TE: mean of share of team receiving yards and of
  receiving TDs (dominator rating). RB: same on scrimmage yards and TDs. QB:
  share of team passing + rushing yards accounted for by the player.
- ``col_breakout_age``: age (Sept 1) in the first season with share >= 0.20
  (WR/TE/RB); 25 when never.
- ``col_seasons``: college seasons with any production in the data.
- ``col_mates_drafted``: same-position-group teammates on the final college
  team (that season or the one before) drafted in the NFL, any year.
- ``col_mates_capital``: their summed pick value (``1 / sqrt(pick)``, pick 1 = 1).
- ``col_school_skill_5y``: QB/RB/WR/TE draftees from the final school in the
  five drafts before the player's own draft (prestige of the offense).
- ``col_school_top100_5y``: all-position top-100 picks from the school over
  the same five drafts (overall programme strength).
- ``col_school``: the final college team, normalised (used by the school
  track-record feature in ``college_eval.py``, which is built per fold).
- ``col_power``: 1 when the final college conference is SEC, Big Ten, Big 12,
  ACC or Pac-12.

    python -m scripts.build_college_features --cache /tmp/cfb_cache \\
        --out predictor_v5/data/college_features.csv
"""

import argparse
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor_v5.whatif_v2 import read_season_stats_v2  # noqa: E402

CFB_URL = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/player_stats/csv/player_stats_{y}.csv"
DRAFT_URL = "https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv"
IDS_URL = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv"
CFB_YEARS = range(2014, 2026)
POWER = {"SEC", "Big Ten", "Big 12", "ACC", "Pac-12"}
GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "REC", "TE": "REC"}
ALIASES = {
    "ole miss": "mississippi", "nc st": "north carolina st", "miami": "miami (fl)", "app st": "appalachian st",
    "byu": "brigham young", "ucf": "central florida", "smu": "southern methodist", "tcu": "texas christian",
    "umass": "massachusetts", "uconn": "connecticut", "pitt": "pittsburgh", "lsu": "louisiana st",
    "usc": "southern california", "utsa": "texas-san antonio", "utep": "texas-el paso", "fiu": "florida international",
    "fau": "florida atlantic", "unlv": "nevada-las vegas", "southern miss": "southern mississippi",
}
CFB_COLS = [
    "game_id", "season", "team", "conference", "reception_player_id", "reception_player", "reception_yds",
    "completion_player_id", "completion_player", "completion_yds", "rush_player_id", "rush_player", "rush_yds",
    "touchdown_player_id",
]


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def norm_name(s) -> str:
    s = str(s).lower().replace("-", " ")
    s = re.sub(r"[^a-z ]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return " ".join(s.split())


def norm_team(s) -> str:
    s = str(s).lower().replace(".", "").replace("'", "").replace("&", "and")
    s = re.sub(r"\bstate\b", "st", s)
    s = " ".join(s.split())
    return ALIASES.get(s, s)


def same_school(a: str, b: str) -> bool:
    return bool(a) and bool(b) and (a == b or a.startswith(b + " ") or b.startswith(a + " "))


def college_player_seasons(cache: Path) -> pd.DataFrame:
    """One row per (season, college player id): yards/TDs by type, modal team, team totals."""
    out = []
    for y in CFB_YEARS:
        d = pd.read_csv(fetch(CFB_URL.format(y=y), cache / f"player_stats_{y}.csv"), usecols=CFB_COLS, low_memory=False, na_values=["NA"])
        d["td"] = d["touchdown_player_id"].notna().astype(int)
        parts = []
        for idc, namec, ydc, pre in (
            ("reception_player_id", "reception_player", "reception_yds", "rec"),
            ("rush_player_id", "rush_player", "rush_yds", "rush"),
            ("completion_player_id", "completion_player", "completion_yds", "pass"),
        ):
            g = d[d[idc].notna()]
            parts.append(
                g.groupby(idc).agg(
                    **{
                        f"{pre}_yds": (ydc, "sum"),
                        f"{pre}_td": ("td", "sum"),
                        f"name_{pre}": (namec, "first"),
                        f"team_{pre}": ("team", lambda s: s.mode().iloc[0]),
                    }
                )
            )
        m = pd.concat(parts, axis=1)
        m["name"] = m["name_rec"].fillna(m["name_rush"]).fillna(m["name_pass"])
        m["team"] = m["team_rec"].fillna(m["team_rush"]).fillna(m["team_pass"])
        m = m.drop(columns=[c for c in m.columns if c.startswith(("name_", "team_"))]).fillna(0.0)
        m.index.name = "cfb_pid"
        m = m.reset_index()
        rec, rush = d[d["reception_player_id"].notna()], d[d["rush_player_id"].notna()]
        team = pd.DataFrame(
            {
                "team_rec_yds": rec.groupby("team")["reception_yds"].sum(),
                "team_rec_td": rec.groupby("team")["td"].sum(),
                "team_rush_yds": rush.groupby("team")["rush_yds"].sum(),
                "team_rush_td": rush.groupby("team")["td"].sum(),
                "conference": d.groupby("team")["conference"].agg(lambda s: s.mode().iloc[0]),
            }
        ).reset_index()
        m = m.merge(team, on="team", how="left")
        m["season"] = y
        out.append(m)
    cfb = pd.concat(out, ignore_index=True)
    cfb["n"] = cfb["name"].map(norm_name)
    cfb["t"] = cfb["team"].map(norm_team)
    return cfb


def share(row: pd.Series, group: str) -> float:
    def r(a, b):
        return a / b if b > 0 else 0.0

    if group == "REC":
        return 0.5 * (r(row.rec_yds, row.team_rec_yds) + r(row.rec_td, row.team_rec_td))
    if group == "RB":
        return 0.5 * (
            r(row.rush_yds + row.rec_yds, row.team_rush_yds + row.team_rec_yds)
            + r(row.rush_td + row.rec_td, row.team_rush_td + row.team_rec_td)
        )
    return r(row.pass_yds + row.rush_yds, row.team_rec_yds + row.team_rush_yds)


def match_players(players: pd.DataFrame, cfb: pd.DataFrame) -> dict[str, float]:
    """Sleeper player id -> college player id, by name within six seasons before the draft."""
    found = {}
    for r in players.itertuples():
        window = cfb[(cfb["season"] < r.dy) & (cfb["season"] >= r.dy - 6)]
        college = norm_team(r.college) if isinstance(r.college, str) else ""
        c = window[window["n"] == norm_name(r.name)]
        if c["cfb_pid"].nunique() > 1 and college:
            at_school = c[c["t"].map(lambda t: same_school(t, college))]
            if at_school["cfb_pid"].nunique() == 1:
                c = at_school
        if c["cfb_pid"].nunique() > 1:
            total = c.groupby("cfb_pid")[["rec_yds", "rush_yds", "pass_yds"]].sum().sum(axis=1)
            c = c[c["cfb_pid"] == total.idxmax()] if total.max() > 3 * total.drop(total.idxmax()).max() else c.iloc[0:0]
        if c.empty and college:
            parts = norm_name(r.name).split()
            if parts:
                c = window[
                    (window["n"].str.split().str[-1] == parts[-1])
                    & (window["n"].str[:1] == parts[0][:1])
                    & window["t"].map(lambda t: same_school(t, college))
                ]
                if c["cfb_pid"].nunique() != 1:
                    c = c.iloc[0:0]
        if not c.empty:
            found[r.player_id] = c["cfb_pid"].iloc[0]
    return found


def build(cache: Path) -> pd.DataFrame:
    cfb = college_player_seasons(cache)
    draft = pd.read_csv(fetch(DRAFT_URL, cache / "draft_picks.csv"))
    draft = draft[draft["season"] >= 2012].copy()
    draft["n"] = draft["pfr_player_name"].map(norm_name)
    draft["t"] = draft["college"].map(norm_team)
    draft["group"] = draft["position"].map(GROUP)
    ids = pd.read_csv(fetch(IDS_URL, cache / "db_playerids.csv"), dtype=str, na_values=["NA"])
    ids = ids[ids["sleeper_id"].notna()].drop_duplicates("sleeper_id")

    stats = read_season_stats_v2()
    players = stats.groupby("player_id").agg(name=("name", "first"), position=("position", "first"), first=("season", "min")).reset_index()
    players = players.merge(
        ids[["sleeper_id", "college", "draft_year", "draft_ovr", "birthdate"]], left_on="player_id", right_on="sleeper_id", how="left"
    )
    players["dy"] = pd.to_numeric(players["draft_year"], errors="coerce").fillna(players["first"]).astype(int)
    players = players[players["dy"] >= 2015].copy()
    pid_map = match_players(players, cfb)
    players["cfb_pid"] = players["player_id"].map(pid_map)

    rows = []
    for p in players.itertuples():
        row = {"player_id": p.player_id, "cfb_pid": p.cfb_pid, "draft_year": p.dy, "draft_ovr": pd.to_numeric(p.draft_ovr, errors="coerce")}
        if pd.isna(p.cfb_pid):
            rows.append(row)
            continue
        group = GROUP[p.position]
        seasons = cfb[(cfb["cfb_pid"] == p.cfb_pid) & (cfb["season"] < p.dy)].sort_values("season")
        shares = seasons.apply(lambda s: share(s, group), axis=1).to_numpy()
        final = seasons.iloc[-1]
        row.update(
            col_share_final=float(shares[-1]),
            col_share_best=float(shares.max()),
            col_seasons=int(len(seasons)),
            col_power=float(final["conference"] in POWER),
            col_school=final["t"],
        )
        birth = pd.to_datetime(p.birthdate, errors="coerce")
        if group != "QB" and pd.notna(birth):
            hit = seasons["season"].to_numpy()[shares >= 0.20]
            row["col_breakout_age"] = (
                float((pd.Timestamp(int(hit[0]), 9, 1) - birth).days / 365.25) if len(hit) else 25.0
            )
        # Same-group teammates on the final team (final season or the one before) who were drafted.
        team_seasons = cfb[(cfb["t"] == final["t"]) & cfb["season"].isin([final["season"], final["season"] - 1]) & (cfb["cfb_pid"] != p.cfb_pid)]
        mates = set(team_seasons["n"])
        pool = draft[(draft["group"] == group) & draft["n"].isin(mates) & (draft["season"] > final["season"] - 1) & (draft["season"] <= final["season"] + 4)]
        pool = pool[pool["n"] != norm_name(p.name)]
        # A teammate counts when the draft lists the same school, or the name is unique in that window.
        unique = pool.groupby("n")["n"].transform("size") == 1
        pool = pool[pool["t"].map(lambda t: same_school(t, final["t"])) | unique].drop_duplicates("n")
        row["col_mates_drafted"] = int(len(pool))
        row["col_mates_capital"] = float((1.0 / np.sqrt(pool["pick"].astype(float))).sum())
        school = draft[draft["t"].map(lambda t: same_school(t, final["t"])) & draft["season"].between(p.dy - 5, p.dy - 1)]
        row["col_school_skill_5y"] = int(school["group"].notna().sum())
        row["col_school_top100_5y"] = int((school["pick"] <= 100).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("/tmp/cfb_cache"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "predictor_v5/data/college_features.csv")
    args = ap.parse_args(argv)
    out = build(args.cache)
    out.to_csv(args.out, index=False, float_format="%.4f")
    matched = out["cfb_pid"].notna()
    print(f"{len(out)} players drafted 2015+, {matched.sum()} matched to college stats ({matched.mean():.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
