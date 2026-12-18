"""Do injuries, coaching/QB/team changes, role or contract status help v2?

Adds week-1-dated "qualitative" facts (``data/context_features.csv``, built
by ``scripts/build_context_features.py`` from nflverse) to the v2 what-if
model and scores them on v2's chronological folds (train on seasons < Y,
test on Y). The setting is chosen on the pooled 2022-24 folds (all players),
then frozen and scored on 2025. Skill is also reported on the rows the facts
are about (injured at or before week 1; new team, coach or QB), where a gain
would show first.

Feature groups (all known by week 1, the start of the value window):

- ``inj``: week-1 status (0 healthy, 1 questionable, 2 doubtful/out, 3 on
  IR/PUP), prior regular season IR weeks and weeks missed, ended the prior
  season on IR, major injury (6+ IR weeks with knee/Achilles/foot/hip named).
- ``env``: changed team, new head coach, new starting QB (non-QBs), any of the three.
- ``role``: week-1 depth-chart rank at the position, QB named week-1 starter.
- ``contract``: final contract year, still on rookie deal, cap share.

``end_ir`` (on IR in the last regular week) is NOT a week-1 fact. It is a
what-if scenario input, like points and games, and is reported apart.

    cd backend
    python -m predictor_v5.context_eval --labels ktc
    python -m predictor_v5.context_eval --labels csv:predictor_v5/data/backchannel_labels_2019_2025_mfl_full.csv \\
        --min-trades 5 --min-season 2020
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from predictor_v5.evaluate import _mae, season_folds
from predictor_v5.labels import get_label_source
from predictor_v5.model import HGB_PARAMS
from predictor_v5.whatif_v2 import ARTIFACTS, MONOTONIC_V2, WhatIfModelV2, build_dataset_v2, make_features_v2

CONTEXT_CSV = Path(__file__).resolve().parent / "data" / "context_features.csv"
GROUPS = {
    "inj": ["inj_start", "inj_prior_res_weeks", "inj_prior_missed", "inj_prior_end_res", "inj_major"],
    "env": ["team_change", "coach_change", "qb_change", "new_env"],
    "role": ["depth_rank", "is_wk1_qb"],
    "contract": ["contract_final_year", "contract_rookie_deal", "cap_pct"],
}
# Compact versions: one or two columns, in case the full groups overfit.
COMPACT = {
    "inj_lite": ["inj_start", "inj_major"],
    "inj_prior": ["inj_prior_missed", "inj_major"],
    "env_lite": ["new_env"],
    "coach_qb": ["coach_change", "qb_change"],
}
OUTCOME = {"end_ir": ["outcome_end_res"]}
SELECT_SEASONS = (2022, 2023, 2024)
CHECK_SEASON = 2025


class ExtraModel(WhatIfModelV2):
    """v2 with extra columns appended after v2's seven (unconstrained; NaN routed by the trees)."""

    extra: list[str] = []

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        base = make_features_v2(df)
        if not self.extra:
            return base
        return np.column_stack([base, df[self.extra].to_numpy(float)])

    def _fit_estimator(self, df):  # type: ignore[override]
        est = HistGradientBoostingRegressor(monotonic_cst=MONOTONIC_V2 + [0] * len(self.extra), **HGB_PARAMS)
        return est.fit(self._X(df), np.log(df["end_value"] / df["start_value"]))

    def fit(self, df):
        self.estimator = self._fit_estimator(df)
        self.train_seasons = sorted(int(s) for s in df["season"].unique())
        return self

    def predict(self, df):
        log_ratio = self._monotone_log_ratio(self._X(df))
        return np.clip(df["start_value"].to_numpy(float) * np.exp(log_ratio), 0.0, self.scale_max)


def load_context(path: Path = CONTEXT_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"player_id": str}).drop(columns=["gsis_id"])


def run_folds(df: pd.DataFrame, extra: list[str], label_source: str, scale_max: float) -> pd.DataFrame:
    preds = []
    for y in season_folds(df, 1):
        train, test = df[df["season"] < y], df[df["season"] == y].copy()
        model = ExtraModel(label_source=label_source, scale_max=scale_max)
        model.extra = list(extra)
        model.fit(train)
        test["pred_value"] = model.predict(test)
        preds.append(test)
    return pd.concat(preds, ignore_index=True)


def skill(g: pd.DataFrame) -> float:
    base = _mae(g["end_value"], g["start_value"])
    return float(1 - _mae(g["end_value"], g["pred_value"]) / base) if len(g) and base else float("nan")


def subsets(out: pd.DataFrame) -> dict[str, pd.Series]:
    injured = (out["inj_start"] > 0) | (out["inj_prior_missed"] >= 4)
    moved = out["new_env"] == 1
    return {"all": pd.Series(True, index=out.index), "injured": injured, "new_env": moved}


def score(out: pd.DataFrame) -> dict:
    sel = out["season"].isin(SELECT_SEASONS)
    chk = out["season"] == CHECK_SEASON
    res = {}
    for name, mask in subsets(out).items():
        res[f"select_{name}"] = skill(out[sel & mask])
        res[f"check_{name}"] = skill(out[chk & mask])
        res[f"n_select_{name}"] = int((sel & mask).sum())
    res["by_season"] = {int(s): round(skill(g), 3) for s, g in out.groupby("season")}
    return res


def variants() -> dict[str, list[str]]:
    v = {"v2": []}
    v.update(GROUPS)
    v.update(COMPACT)
    v["inj+env"] = GROUPS["inj"] + GROUPS["env"]
    v["inj_lite+env_lite"] = COMPACT["inj_lite"] + COMPACT["env_lite"]
    v["all_four"] = sum(GROUPS.values(), [])
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="predictor_v5.context_eval")
    ap.add_argument("--labels", default="ktc")
    ap.add_argument("--min-trades", type=int, default=0)
    ap.add_argument("--min-season", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    source = get_label_source(args.labels, min_trades=args.min_trades, end_column="end_value")
    df = build_dataset_v2(source)
    if args.min_season:
        df = df[df["season"] >= args.min_season]
    df = df.merge(load_context(), on=["player_id", "season"], how="left").reset_index(drop=True)
    sub = subsets(df)
    coverage = {
        "rows": int(len(df)),
        "matched": round(float(df["inj_prior_missed"].notna().mean()), 3),
        "injured_rows": int(sub["injured"].sum()),
        "new_env_rows": int(sub["new_env"].sum()),
        "by_season_matched": {int(s): round(float(g["inj_prior_missed"].notna().mean()), 3) for s, g in df.groupby("season")},
    }
    print(json.dumps(coverage), flush=True)
    results = {}
    for name, cols in variants().items():
        results[name] = score(run_folds(df, cols, source.name, source.scale_max))
        r = results[name]
        print(
            f"{name:20s} sel all {r['select_all']:.3f} inj {r['select_injured']:.3f} env {r['select_new_env']:.3f}"
            f" | 2025 all {r['check_all']:.3f} inj {r['check_injured']:.3f} env {r['check_new_env']:.3f}",
            flush=True,
        )
    best = max(results, key=lambda k: results[k]["select_all"])  # v2 itself is a candidate
    scenario = {}
    for name, cols in OUTCOME.items():
        for base in ("v2", best):
            key = f"{base}+{name}"
            scenario[key] = score(run_folds(df, variants()[base] + cols, source.name, source.scale_max))
            r = scenario[key]
            print(f"{key:20s} sel all {r['select_all']:.3f} | 2025 all {r['check_all']:.3f}  (scenario input, not week-1)", flush=True)
    summary = {"labels": source.name, "coverage": coverage, "chosen_on_2022_24": best, "results": results, "scenario_inputs": scenario}
    print(json.dumps({"chosen": best, "chosen_result": results[best], "v2": results["v2"]}, indent=1))
    out = Path(args.out) if args.out else ARTIFACTS / f"context_eval_{'ktc' if source.name == 'ktc' else 'mfl_sf'}.json"
    out.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
