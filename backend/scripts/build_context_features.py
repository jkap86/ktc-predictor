"""Build injury, team-context, role and contract features dated as of week 1.

Writes ``predictor_v5/data/context_features.csv``: one row per (Sleeper
player_id, season) for seasons 2019-2025, read by
``predictor_v5/context_eval.py``. Every column uses only what was public by
the start of the season's value window (KTC week 1 / early September):

- injury: week-1 roster status and injury report, and the prior regular
  season's injured-reserve and "Out" weeks.
- context: team change, new head coach, new starting quarterback (all
  week 1 versus the prior season).
- role: week-1 depth-chart rank at the player's position.
- contract: final year of the contract in force at week 1, cap share.

One column is deliberately not a week-1 fact: ``outcome_end_res`` (on
injured reserve in the last regular-season week). It is an outcome, scored
separately as a what-if scenario input beside points and games.

Sources (all nflverse, free, through the GitHub allowlist), downloaded to a
folder given as ``--src``:

    B=https://github.com/nflverse/nflverse-data/releases/download
    roster_weekly_<y>.csv   $B/weekly_rosters/  (2018-2025)
    injuries_<y>.csv        $B/injuries/        (2018-2025)
    depth_charts_<y>.csv    $B/depth_charts/    (2019-2025; 2025 is daily snapshots)
    historical_contracts.parquet  $B/contracts/
    games.csv               raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv
    db_playerids.csv        raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv

    cd backend
    python scripts/build_context_features.py --src /tmp/nfl
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = range(2019, 2026)
OUT = Path(__file__).resolve().parents[1] / "predictor_v5" / "data" / "context_features.csv"
SKILL = {"QB", "RB", "WR", "TE"}
# Injuries the market treats as long-term (a season-ending stint with one of these).
MAJOR_TERMS = ("knee", "acl", "achilles", "lisfranc", "patella", "mcl", "pcl", "foot", "hip")


def read(src: Path, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(src / name, low_memory=False, **kw)


def id_map(src: Path) -> dict[str, str]:
    """gsis_id -> sleeper_id from every weekly roster plus DynastyProcess ids."""
    pairs = []
    for y in range(2018, 2026):
        r = read(src, f"roster_weekly_{y}.csv", usecols=["gsis_id", "sleeper_id"], dtype=str).dropna()
        pairs.append(r)
    dp = read(src, "db_playerids.csv", usecols=["gsis_id", "sleeper_id"], dtype=str).dropna()
    pairs.append(dp)
    m = pd.concat(pairs).drop_duplicates()
    m["sleeper_id"] = m["sleeper_id"].str.replace(r"\.0$", "", regex=True)
    return dict(zip(m["gsis_id"], m["sleeper_id"]))


def team_context(games: pd.DataFrame, season: int) -> pd.DataFrame:
    """Per team: week-1 head coach and starting QB vs the prior season's."""
    def long(g):
        a = g[["week", "gameday", "away_team", "away_coach", "away_qb_id"]].set_axis(["week", "gameday", "team", "coach", "qb"], axis=1)
        h = g[["week", "gameday", "home_team", "home_coach", "home_qb_id"]].set_axis(["week", "gameday", "team", "coach", "qb"], axis=1)
        return pd.concat([a, h]).sort_values("gameday")

    cur = long(games[(games["season"] == season) & (games["game_type"] == "REG")])
    prev = long(games[(games["season"] == season - 1) & (games["game_type"] == "REG")])
    first = cur.groupby("team").first()
    last_coach = prev.groupby("team")["coach"].last()
    main_qb = prev.groupby("team")["qb"].agg(lambda s: s.value_counts().index[0])
    out = pd.DataFrame({"wk1_coach": first["coach"], "wk1_qb": first["qb"]})
    out["coach_change"] = (out["wk1_coach"] != out.index.map(last_coach)).astype(float)
    out["qb_change"] = (out["wk1_qb"] != out.index.map(main_qb)).astype(float)
    return out


def depth_ranks(src: Path, season: int, games: pd.DataFrame) -> pd.Series:
    """gsis_id -> week-1 depth rank within team and position (1 = top)."""
    d = read(src, f"depth_charts_{season}.csv")
    if "dt" in d.columns:  # 2025+: daily snapshots; take the last one before the first game
        kickoff = games.loc[(games["season"] == season) & (games["game_type"] == "REG"), "gameday"].min()
        d = d[d["dt"].str[:10] < kickoff]
        d = d[d["dt"] == d["dt"].max()]
        d = d[d["pos_abb"].isin(SKILL)]
        return d.groupby("gsis_id")["pos_rank"].min().astype(float)
    d = d[(d["week"] == 1) & (d["formation"] == "Offense")].copy()
    d["position"] = d["position"].replace({"HB": "RB"})
    d = d[d["position"].isin(SKILL)].reset_index()
    d = d.sort_values(["club_code", "position", "depth_team", "index"]).drop_duplicates(["club_code", "gsis_id"])
    d["rank"] = d.groupby(["club_code", "position"]).cumcount() + 1
    return d.groupby("gsis_id")["rank"].min().astype(float)


def injury_features(src: Path, season: int) -> pd.DataFrame:
    """Per gsis_id: week-1 status and prior-season injury history."""
    ros = read(src, f"roster_weekly_{season}.csv")
    ros = ros[ros["game_type"] == "REG"]
    wk1 = ros[ros["week"] == ros["week"].min()].drop_duplicates("gsis_id").set_index("gsis_id")
    inj = read(src, f"injuries_{season}.csv")
    inj1 = inj[(inj["game_type"] == "REG") & (inj["week"] == 1)].drop_duplicates("gsis_id").set_index("gsis_id")

    status = pd.Series(0.0, index=wk1.index)
    rep = inj1["report_status"].reindex(wk1.index)
    status[rep == "Questionable"] = 1.0
    status[rep.isin(["Doubtful", "Out"])] = 2.0
    status[wk1["status"] == "RES"] = 3.0

    pr = read(src, f"roster_weekly_{season - 1}.csv")
    pr = pr[pr["game_type"] == "REG"]
    pinj = read(src, f"injuries_{season - 1}.csv")
    pinj = pinj[pinj["game_type"] == "REG"]
    res_weeks = pr[pr["status"] == "RES"].groupby("gsis_id")["week"].nunique()
    out_weeks = pinj[pinj["report_status"].isin(["Out", "Doubtful"])].groupby("gsis_id")["week"].nunique()
    last_week = pr["week"].max()
    last = pr[pr["week"] == last_week].drop_duplicates("gsis_id").set_index("gsis_id")
    ended_res = (last["status"] == "RES").astype(float)
    # Last reported injury before (or during) an IR stint, for the "major" flag.
    pinj = pinj.sort_values("week")
    text = (pinj["report_primary_injury"].fillna("") + " " + pinj["practice_primary_injury"].fillna("")).str.lower()
    pinj = pinj.assign(text=text)
    last_text = pinj[pinj["text"].str.strip() != ""].groupby("gsis_id")["text"].last()
    major_text = last_text.apply(lambda t: any(k in t for k in MAJOR_TERMS))

    ids = wk1.index.union(last.index)
    out = pd.DataFrame(index=ids)
    out["inj_start"] = status.reindex(ids)
    out["inj_prior_res_weeks"] = res_weeks.reindex(ids).fillna(0.0)
    out["inj_prior_missed"] = out["inj_prior_res_weeks"] + out_weeks.reindex(ids).fillna(0.0)
    out["inj_prior_end_res"] = ended_res.reindex(ids)
    out["inj_major"] = ((out["inj_prior_res_weeks"] >= 6) & major_text.reindex(ids).fillna(False).astype(bool)).astype(float)
    # The week-1 IR stint itself with a long-term injury named in the prior season or preseason report.
    out.loc[(out["inj_start"] == 3) & major_text.reindex(ids).fillna(False).astype(bool), "inj_major"] = 1.0
    out["wk1_team"] = wk1["team"].reindex(ids)
    out["prior_team"] = last["team"].reindex(ids)
    out["position"] = wk1["position"].reindex(ids).fillna(last["position"].reindex(ids))
    out["on_wk1_roster"] = out.index.isin(wk1.index)
    # NOT a week-1 fact: on injured reserve in the season's last regular week. Kept apart as a
    # what-if scenario input ("he finishes the season on IR"), like points and games are.
    end = ros[ros["week"] == ros["week"].max()].drop_duplicates("gsis_id").set_index("gsis_id")
    out["outcome_end_res"] = (end["status"] == "RES").astype(float).reindex(ids)
    return out


def contract_features(src: Path) -> pd.DataFrame:
    """(gsis_id, season) -> contract in force at week 1: final-year flag, cap share."""
    c = pd.read_parquet(src / "historical_contracts.parquet", columns=["gsis_id", "contract_history", "season_history"])
    c = c.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id")
    rows = []
    for r in c.itertuples():
        hist = [h for h in (r.contract_history if r.contract_history is not None else []) if h.get("year_signed") and h.get("yrs")]
        caps = {int(s["year"]): s.get("cap_percent") for s in (r.season_history if r.season_history is not None else []) if str(s.get("year", "")).isdigit()}
        for y in SEASONS:
            # Contracts signed in the season's own year count as known. OverTheCap gives only the
            # year, so an in-season extension leaks a little; skill players almost always sign in the
            # offseason (leaving them out lost Chase 2025, McCaffrey 2024 and the like).
            known = [h for h in hist if h["year_signed"] <= y]
            covering = [h for h in known if h["year_signed"] <= y < h["year_signed"] + h["yrs"]]
            if not covering:
                continue
            h = max(covering, key=lambda h: h["year_signed"])
            rows.append(
                {
                    "gsis_id": r.gsis_id,
                    "season": y,
                    "contract_final_year": float(h["year_signed"] + h["yrs"] - 1 == y),
                    "contract_rookie_deal": float(h.get("contract_type") == "Drafted"),
                    "cap_pct": caps.get(y),
                }
            )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    src = args.src
    ids = id_map(src)
    games = read(src, "games.csv")
    contracts = contract_features(src)
    frames = []
    for y in SEASONS:
        f = injury_features(src, y)
        f = f[f["position"].isin(SKILL)]
        ctx = team_context(games, y)
        f["team_change"] = np.where(f["prior_team"].isna() | f["wk1_team"].isna(), np.nan, (f["wk1_team"] != f["prior_team"]).astype(float))
        f["coach_change"] = f["wk1_team"].map(ctx["coach_change"])
        f["qb_change"] = f["wk1_team"].map(ctx["qb_change"])
        wk1_qb = f["wk1_team"].map(ctx["wk1_qb"])
        f["is_wk1_qb"] = np.where(f["position"] == "QB", (wk1_qb == f.index).astype(float), np.nan)
        # A QB's own team getting a new QB is himself or his replacement; keep qb_change for non-QBs.
        f.loc[f["position"] == "QB", "qb_change"] = np.nan
        f["new_env"] = f[["team_change", "coach_change", "qb_change"]].max(axis=1)
        f["depth_rank"] = depth_ranks(src, y, games).reindex(f.index)
        f["season"] = y
        frames.append(f.reset_index(names="gsis_id"))
    out = pd.concat(frames, ignore_index=True)
    out = out.merge(contracts, on=["gsis_id", "season"], how="left")
    out["player_id"] = out["gsis_id"].map(ids)
    out = out.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season"])
    cols = [
        "player_id", "season", "gsis_id", "inj_start", "inj_prior_res_weeks", "inj_prior_missed", "inj_prior_end_res",
        "inj_major", "team_change", "coach_change", "qb_change", "is_wk1_qb", "new_env", "depth_rank",
        "contract_final_year", "contract_rookie_deal", "cap_pct", "outcome_end_res",
    ]
    out[cols].sort_values(["season", "player_id"]).to_csv(args.out, index=False)
    print(f"wrote {len(out)} rows to {args.out}")
    print(out.groupby("season")[cols[3:]].mean(numeric_only=True).round(3).T)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
