# predictor_v5: season points → end-of-season value

A what-if model. You give it a player's start-of-season dynasty SF value,
age, position and the season fantasy points you expect them to score; it
returns the predicted end-of-season value. The horizon is week 1 to the end
of the regular season: KTC start values are from early September and end
values from about the last regular-season week (Dec 30 to early Jan);
Backchannel values are at week-1 kickoff and the last regular-season Sunday. There is no points forecaster:
the points are your input.

```bash
cd backend
python -m predictor_v5 evaluate      # season folds vs "value doesn't change"
python -m predictor_v5 train         # fit on every season, writes artifacts/ktc.joblib
python -m predictor_v5 predict --position WR --age 24 --start 5200 --sweep 100,175,250,325
python -m pytest predictor_v5/tests
```

On small containers, `OMP_NUM_THREADS=1` makes training and tests much faster.

## Data

- **Stats** (position, age, season points) come from `data/training-data.zip`.
  Points are full-PPR season totals (4 pt passing TD).
- **Labels** (`start_value`, `end_value`) come from a label source. Rows where
  either value is missing or zero are dropped. KTC gives 1,727 labelled
  player-seasons for 2020–2025.
- **College seasons are dropped.** KTC values devy players, so the zip has
  0-point seasons before the draft, such as Caleb Williams 2023. In the zip a
  rookie NFL season has `years_exp` 1, so a season with `years_exp` 0 and no
  games is college (169 labelled rows). Inactive rookies and injured or
  backup seasons, such as Jordan Love 2020, stay.

## Swapping labels

`labels.py` defines the contract: one row per `(player_id, season)` with
`start_value` and `end_value`, keyed by Sleeper player id.

- `--labels ktc` (default): KTC start/end values from the training zip.
- `--labels backchannel:path.csv` (or `csv:path.csv`): any CSV with
  `player_id, season, start_value, end_value`. For Backchannel, export
  `market_history_values.value` at each season's start and end cutoffs. This
  is the stored reference-scale value; the published value is renormalized to
  that day's top asset.

Outputs are clipped to the source's scale (9,999 for KTC, 10,000 for CSV).

The label refresh is reproducible from the local thelab database without
editing any SQL. `sql/backchannel_labels.sql` takes the market model version
as a psql variable (default `baseline-hl28-v1`, the version the committed
labels and the season tool use):

```bash
# v1 (default) and v3 exports
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 \
  -f predictor_v5/sql/backchannel_labels.sql --csv -o /tmp/raw_v1.csv
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -v model_version=baseline-hl28-v3 \
  -f predictor_v5/sql/backchannel_labels.sql --csv -o /tmp/raw_v3.csv

python -m predictor_v5 build-labels --values /tmp/raw_v1.csv \
  --out predictor_v5/data/backchannel_labels_2019_2025_mfl.csv --model-version baseline-hl28-v1
python -m predictor_v5 build-labels --values /tmp/raw_v3.csv \
  --out predictor_v5/data/backchannel_labels_2019_2025_mfl_v3.csv --model-version baseline-hl28-v3

python -m predictor_v5 compare-labels   # defaults: old v1 control, MFL v1 candidate, MFL v3 for the model-version experiment
```

The SQL reads the newest revision of the chosen model's generation at each
cutoff. It stops with an error naming the season if a start or end
generation is missing, has no dynasty superflex board, or shares its newest
revision with another generation; the next-season board is optional (v3 has
none on 2026-01-04). Each row also carries the model version, generation ids
and revisions, board sizes and the export time.

`build-labels` joins the exported values to `training-data.zip`, applies the
same pre-NFL exclusion as model training, and writes the established
14-column label contract. It deliberately keeps players with thin trade
evidence; `--min-trades 5` applies the evaluation filter later. Before
joining it fails on integrity errors: duplicate player-seasons, missing or
negative required values, an expected season (default 2019–2025) with no
rows, mixed or unexpected model versions, or more than one start or end
generation in a season. An export carrying any provenance column must carry
all of them, filled in and consistent: one start, end and next generation id
and revision per season (next either set for every row of a season or for
none), positive whole board sizes that agree within a season, and a single
ISO 8601 export timestamp. Ordinary exclusions are counted, not hidden, in
`<label file>.provenance.json`: per season, the market rows, labelled rows,
pre-NFL seasons, players without QB/RB/WR/TE stats (all of 2019, which the
archive lacks), rows below 5 trades, missing next-board values and labelled
rows by position, plus warnings when a season with stats joins nothing or a
position is empty. A build where no market row joins at all (for example, ids
that don't match the archive) is an error, reported with those counts, and
nothing is written; partial coverage and the 2019 gap are fine. The same
applies when every joined row has a zero start or end value, because training
keeps only rows with both values above zero; that error gives the zero-start,
zero-end and both-zero counts. Zero-valued rows stay in the file whenever at
least one row is trainable.
The same file records the model version, generation ids
and revisions per season, export time, and SHA-256 of the raw export, label
file and training data. Both files are built and checked in a staging
directory, then moved into place together; if either move fails the previous
CSV and provenance are put back, so a failed build never leaves a mismatched
pair.

**Duplicate keys.** `compare-labels` refuses any baseline, candidate or
model-effect file with a repeated (player_id, season), before the min-trades
filter and before loading stats or fitting, naming the file, the number of
repeated keys and a sample. It checks the joined frames again, so a repeat
from the stats join is caught too. Nothing is deduplicated.

**Which model version a label file is.** `compare-labels` never takes a
version on trust. It accepts a file's version from its `.provenance.json`
when the SHA-256 recorded there matches the file and the version came from
the export's own `model_version` column, or from `data/label_manifest.json`,
which lists the committed CSVs that predate sidecars by SHA-256 (file names
are ignored; editing a file drops it from the list). Sources that disagree,
stale or incomplete sidecars, and files in neither place are unverified.
`--baseline-model-version` and friends are assertions: a mismatch with a
verified version is an error, and on an unverified file they only label an
informational comparison. An unverified or unknown version can never make a
candidate eligible for promotion. An export without the provenance columns gets
`model_version: null` in its sidecar; a `build-labels --model-version` given
for it is stored as `asserted_model_version` and never counts as verified.
The unchanged old control CSV predates those provenance columns. Refreshed
MFL CSVs carry checked-in sidecars recording their actual generation ids;
the manifest retains the historical pre-refresh hashes without relabelling them.

### How `compare-labels` chooses and judges a candidate (schema 2)

Selection and final evaluation are separate stages:

1. **Selection** uses only seasons before the test season. Each candidate
   window length (3, 4 or 5 seasons; `--train-starts` keeps its old meaning)
   is trained on the seasons before a validation season (default 2024, so
   2021–23 or 2020–23) and scored there. A length is eligible only if every
   season of its window has data, so 5 seasons (which would need 2019) is
   ruled out rather than scored on a shorter window. Highest validation
   skill wins; lengths within 1 point of it go to the shortest. Test-season
   rows are removed before this stage runs.
2. **Freeze**: label file, model version, window, `min_trades`, features,
   model parameters and evaluation targets are recorded in the report.
3. **Final evaluation**: the frozen candidate (trained through 2024) and the
   deployed control (old labels, 2022–24) are scored on 2025.

Head-to-head numbers use one target at a time: each model's predicted
relative change (prediction / its own start value) is applied to the
target label set's start value and scored against that set's end value, on
the (player, season) keys both predictors have. Both predictors then share
the same no-change MAE, so MAE and skill compare directly. The gate (+2
points overall, ≥30 rows per position, no position more than 5 points down)
must pass on the control's target *and* the candidate's. Every threshold
(the gain, the position drop, and selection's 1-point tie margin) compares
full-precision skill; the report rounds skill to 0.001 for display and keeps
`skill_exact` beside it.

The `decision` block separates what passed from what may happen:

- `gate_passed`: every guard passed on every target.
- `promotion_eligible` (and `action: update`): the gate passed on two label
  files whose shared model version is verified. This is a recommendation.
- `evidence_sufficient_for_promotion`: also needs an untouched test season.
- `promotion_authorized` is always false: the tool never deploys; promotion
  is a manual change to `season.py`.

Test-season history comes from `KNOWN_HOLDOUTS` in `compare_labels.py`
(2025: reused, because PR #3 picked a window from its scores). That
registry is the only verified source: an entry gets there through a
reviewed commit with evidence someone can check. `--holdout-status` (with
`--holdout-evidence` for `untouched`) records a declaration as
`verified: false`, so a declared untouched season never makes
`evidence_sufficient_for_promotion` true; a season on record can't be
redeclared. Any other season is `unknown`. `requires_unseen_season_confirmation`
stays true unless the season is untouched *and* verified.

If the control and candidate share no test player-seasons, the final
evaluation is marked `insufficient_overlap`, the gate is not evaluated and
the decision is `retain`; informational experiments with no overlap, or
whose optional label set lacks the test season, are marked
`insufficient_overlap` / `insufficient_data` and the rest of the report
carries on. Reports are written with `allow_nan=False`. Every training
window, control included, must have rows in each of its seasons, or the run
stops with the label file and missing seasons named; `fits` records the rows
each model trained on.

Experiment A (`label_effect`) trains both label sets on the same
(player, season) keys, those both keep after the 5-trade filter, so only
the label values differ; `training_population` gives the shared and
one-sided row counts. `label_and_population_effect` is the operational view
in which each set trains on all its rows. Neither is used for selection.

The schema-1 reports (`artifacts/backchannel_mfl_comparison.json`,
`artifacts/backchannel_mfl_v3_comparison.json`) are kept as committed for
the record; they selected the window on 2025 and compared skills measured on
different targets. Schema-2 output goes to
`artifacts/backchannel_label_experiments_v2.json`.

## Historical MFL-inclusive labels (2026-10-21, schema 1)

This section records the pre-hardening experiment, not the current refreshed
CSV contents. Its schema-1 reports remain unchanged as historical evidence.

`data/backchannel_labels_2019_2025_mfl.csv` was built as above after
thelab's market history (`baseline-hl28-v1`) was revised with MFL dynasty
trades: 2019–2021 loaded in full (two 1,500-league slices each), 2022–2025 as
120-league samples. The old CSV is unchanged and stays the control.
`artifacts/backchannel_mfl_comparison.json` is the full, deterministic report
from the schema-1 `compare-labels` (superseded; see the schema-2 section
below).

Average dynasty superflex trades per fit, latest revision, before → after MFL:

| Season | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|
| Before | 171 | 868 | 1,904 | 3,623 | 6,274 | 12,720 | 23,046 |
| After | 4,394 | 5,184 | 6,984 | 3,913 | 6,573 | 12,929 | 22,597 |

2025 went down because the local Sleeper data was re-fetched live after an
accidental truncation, and the re-fetch has fewer 2025 leagues: 44 of its
pre-MFL dates were revised, against none in 2019–2024. The before figures are
from that pre-truncation database; the 2025 figure the original plan quoted
(19,936) does not match them.

Test 2025, ≥5 trades. Skill on all rows / on the 361 players present under both
label sets:

| Labels | Train | Train rows | All rows | Matched | QB | RB | TE | WR |
|---|---|---|---|---|---|---|---|---|
| Old (control) | 2022–24 | 911 | 43.6% (361) | 43.6% | 43.6% | 39.1% | 34.8% | 49.3% |
| MFL | 2022–24 | 927 | 43.6% (363) | 43.2% | 44.4% | 35.8% | 35.3% | 49.7% |
| MFL | 2021–24 | 1,249 | 44.9% (363) | 44.5% | 47.2% | 39.9% | 33.1% | 49.2% |
| MFL | 2020–24 | 1,537 | 45.3% (363) | 44.9% | 51.0% | 40.1% | 31.5% | 47.9% |

Position columns are matched-cohort skill (QB 67, RB 101, TE 56, WR 137
rows). Rows surviving the filter per season, old / MFL: 2020 160 / 288, 2021
229 / 322, 2022 273 / 280, 2023 297 / 304, 2024 341 / 343, 2025 361 / 363.
There is no 2019 row in either training set: `training-data.zip` has no 2019
stats.

2021–24 is selected (within a point of 2020–24, and shorter). It beats the
control by 0.9 points, short of the 2-point bar; every position has ≥30 rows
and none loses more than 5 points (TE −1.7). **Decision: retain.** The season
tool still trains on `backchannel_labels_2019_2025.csv`, and
`data/start_values_2026.csv` was not re-exported. Re-running
`sql/start_values.sql` today does change it, but only because the newest
2026 generation is now `baseline-hl28-v3` (thelab's new default), not
because of MFL.

### The same refresh on `baseline-hl28-v3`

thelab's default model is now `baseline-hl28-v3`, so the refresh was repeated
on it: v3 history generated for the same 2019–2025 windows (same MFL corpus,
so the trades per fit match v1's exactly), labels exported with
`backchannel_labels.sql`'s `model_version` changed to `baseline-hl28-v3` (now
`-v model_version=baseline-hl28-v3`), into
`data/backchannel_labels_2019_2025_mfl_v3.csv`, and compared against the same
old v1 control (`artifacts/backchannel_mfl_v3_comparison.json`). v3 has no
2026 board on 2026-01-04, so its 2025 rows have no `end_value_next_board`.

| Labels | Train | All rows | Matched | QB | RB | TE | WR |
|---|---|---|---|---|---|---|---|
| Old v1 (control) | 2022–24 | 43.6% | 43.6% | 43.6% | 39.1% | 34.8% | 49.3% |
| MFL v3 | 2022–24 | 35.6% | 35.2% | 46.5% | 24.0% | 23.1% | 38.6% |
| MFL v3 | 2021–24 | 43.1% | 42.7% | 50.1% | 35.1% | 29.9% | 46.8% |
| MFL v3 | 2020–24 | 41.1% | 40.8% | 46.1% | 32.2% | 26.3% | 47.3% |

2021–24 is selected and is 0.9 points *below* the control; RB (−4.0) and TE
(−4.9) come close to the per-position limit. **Decision: retain.** v3's
values sit on a different scale, so its lower MAEs are not comparable; read
skill. This compares MFL + v3 against neither change, so it cannot separate
the two effects.

## Historical schema-2 re-evaluation (2026-10-22)

The numbers in this section describe the pre-remediation labels. The current
schema-2 report is regenerated by the hardened-corpus refresh below; the old
report remains recoverable in Git history.

`artifacts/backchannel_label_experiments_v2.json`, from `compare-labels`
with its defaults (two runs are byte-identical). Same label files as above;
nothing was re-exported.

All three label files verify through `data/label_manifest.json` (old and MFL
v1: `baseline-hl28-v1`; MFL v3: `baseline-hl28-v3`).

**Selection (2024 validation, MFL v1 labels):** 2020–23 scores 48.51%, 2021–23
46.30%; 5 seasons is ineligible (no 2019 stats). The 4-season window is
frozen, so the final candidate trains on 2021–24, the same window PR #3
picked from 2025.

**Final, 2025, 361 matched player-seasons:**

| Target | Control (old, 2022–24) | MFL v1 (2021–24) | Gain | No-change MAE |
|---|---|---|---|---|
| Old v1 labels | 43.6% (MAE 117.6) | 44.9% (MAE 114.9) | +1.26 | 208.5 |
| MFL v1 labels | 43.2% (MAE 117.7) | 44.5% (MAE 115.0) | +1.32 | 207.2 |

Gains are full precision. Short of the 2-point bar on both targets; every position has ≥30 rows and
none drops more than 5 points (TE −2.1 / −1.6). **Decision: retain**
(`gate_passed` false; 2025 is a reused holdout regardless).

**MFL label effect, same training rows** (Experiment A, same players, same
target): small and inconsistent. Old-label target skill, old vs MFL labels,
both trained on the rows both keep: 2022–24 43.6% vs 44.7%, 2021–24 45.5% vs
44.2%, 2020–24 46.6% vs 45.8% (MFL target: 43.2/44.4, 45.2/43.9, 46.3/45.3).
Old labels are a subset of the MFL rows; MFL adds 16 rows over 2022–24, 93
in 2021 and 128 in 2020. Letting each set train on all its rows
(`label_and_population_effect`) gives 43.6/43.7, 45.5/44.9, 46.6/45.3. Either
way, the gain the PR #3 report credited to MFL comes from the longer window,
and old labels gain at least as much from it. Selected on 2024, though, the
old labels would keep 3 seasons (41.6% vs 39.9% for 4), so the longer
old-label windows are not a validated choice either (Experiment B).

**v1 vs v3 (Experiment C, informational):** MFL v1 and MFL v3 trained on
2021–24 each win on their own target (v1 target: 44.9% vs 39.4%; v3 target:
43.1% vs 36.7%), so the target choice decides the result and the comparison
cannot rank the versions. v3 labels without MFL were never exported, so the
model-version effect without MFL is unresolved.

Limitations: 2025 has been looked at before (see above). Jay's local MFL rows
were loaded before backchannel-thelab #278 added its skip for leagues with
more than one copy of a player, so the MFL label files may include such
leagues; reload before any future MFL gate. 2022–2025 MFL data are
120-league samples. The thelab database is only on Jay's Mac, so the SQL was
tested against a disposable local Postgres, not re-run on real data.

## Hardened-corpus refresh (2026-10-24 EDT): numerical gate passes; no deployment

This refresh actually applied the hardened MFL semantics to local `thelab`,
then rebuilt both histories and both versioned label files. Backchannel's
durable evidence is in `mfl-remediation-2026-10-23/progress.md` on branch
`codex/mfl-hardened-remediation`; the narrow reversible quarantine tool is
commit `400f28ce132fdf429a3170b1f72a6b8a9d64bb12`.

The original 52,309 MFL trades became 47,314 stored trades after the reviewed
remediation excluded 133 league-seasons / 4,995 trades (52 multi-copy leagues
/ 2,788 trades; 81 uncertain leagues / 2,207 trades). Backups preserve the
original rows. Another 29 historical league-seasons / 968 trades were retained
through verified later-season vouches. The hardened reload populated keys and
known single-copy metadata for all remaining eligible trades.

Under the user's conservative ruling, exactly 13 still-unverified
league-seasons / 205 unkeyed trades were then **reversibly quarantined**, not
deleted: 12 unsupported future-pick classifications and one invalid-ID
fixture-like row. All 47,109 eligible MFL trades are now keyed, classifier 2,
and known single-copy; there are no source-key collisions or duplicate trade
shapes. Historical Sleeper populations are unchanged.

Source completeness is deliberately not claimed: 426 partial transaction
responses kept their stored data under the existing reconciliation guard.
Those failed outcomes remain recorded; no fabricated vouches or relaxed
empty-sided-trade parsing was used. The 2022–2025 MFL sample limitation remains.

| Season | MFL stored trades | Eligible SF leagues / trades | Latest average SF trades, v1 and v3 |
|---|---:|---:|---:|
| 2019 | 12,811 | 518 / 12,723 | 3,830.37712895 |
| 2020 | 14,176 | 702 / 14,111 | 4,729.57524272 |
| 2021 | 16,781 | 838 / 16,730 | 6,564.08515815 |
| 2022 | 1,045 | 42 / 1,045 | 3,909.94403893 |
| 2023 | 1,014 | 51 / 1,014 | 6,567.40145985 |
| 2024 | 715 | 44 / 714 | 12,923.25485437 |
| 2025 | 772 | 44 / 772 | 22,585.12895377 |

Each history has all 2,879 expected dates (411/year, 412 in 2020 and 2024).
The refresh appended 2,295 generations per version: v1 revision 3 and v3
revision 2 where inputs changed; unchanged dates keep their earlier highest
revision. All 8,166 pre-existing generation/fit/value row hashes, and all
revision-1 control dates/averages, were preserved. Both 2025 runs encountered
the generator's default heap limit after December 2; supported bounded-range
resumes completed, with that overlap unchanged and separate retained logs.
All fourteen endpoint dry-runs were unchanged afterward.

The pinned export SQL selected the highest revisions in explicit read-only
transactions. Both CSVs contain 3,560 unique player-seasons, the same
14-column schema, and 1,669 thin rows retained for later filtering. Rows by
season 2020–2025 are 457, 540, 587, 631, 634, 711; rows after the five-trade
evaluation filter are 281, 320, 280, 304, 343, 363. The 2019 market exists,
but the training archive still has no 2019 stats. Sidecars record all gaps,
generation ids/revisions, raw-export hashes and training-data identity.
Each CSV/sidecar pair and each comparison report reproduced byte-for-byte.

**v1 selection and gate:** the 2024 validation skills are 46.7279% for three
training years and 47.9621% for four. Five years is ineligible because its
validation window needs 2019 stats. The existing one-point/shortest-window
rule selects four years, freezing the final 2021–24 candidate before 2025
evaluation. All three requested final windows were also scored informationally:
candidate skills on old / refreshed common targets are 44.0431% / 43.5428%
(2022–24), 46.1142% / 45.6419% (2021–24), and 45.6223% / 45.0694% (2020–24).

| 2025 target, 361 matched rows | Old-label control, 2022–24 | Refreshed v1, 2021–24 | Gain, points |
|---|---:|---:|---:|
| Old labels | 43.605958% | 46.114244% | +2.508287 |
| Refreshed labels | 43.053240% | 45.641904% | +2.588664 |

Both +2-point guards pass at full precision. Position samples are QB 67,
RB 101, TE 56, WR 137; all exceed 30. The largest drop is TE on the old
target, −0.871829 points, within the five-point guard. The report therefore
records `gate_passed: true`, `promotion_eligible: true`, `action: update`.
**That is an experimental recommendation, not deployment authorization:**
2025 is a verified reused holdout, so `evidence_sufficient_for_promotion` and
`promotion_authorized` remain false, and unseen-season confirmation is still
required. `season.py`, model behavior, API and UI remain unchanged.

The refreshed v3 report is
`artifacts/backchannel_label_experiments_mfl_v3_v2.json`. It selects three
years under the tie rule (2024 validation 45.4536% vs 45.8491%) and scores
35.4784% on its own 363-row 2025 target. Its four-/five-year informational
skills are 41.7388% / 40.5919%. Comparison against the old v1 control is
cross-version, so the deployment gate is **not evaluated**, not a valid
same-target win or loss. Historical schema-1 reports remain unchanged.

SHA-256 identities:

- Old control CSV, unchanged: `eb8eab7365746b408d188a1fa2a78a20c6085a7650782a83abf512b7160491f5`.
- Refreshed v1 CSV: `3e57be0b6e6ccb8f626a8b4ee1e726eaad75f635174d147514c3aa8ccf3c8e89`.
- Refreshed v3 CSV: `0e2de95e23b0abd3a57ee9fbc0cd7035d10172a0dce41f496eef6cb5d1a39155`.
- v1 schema-2 report: `ee78f8decbfff7edfd6e9007d4f7794f1d5b7cfd0fc869874c59f1c093940f43`.
- v3 schema-2 report: `5bc7d7b9158e6486dc7be1dcefd8f7f56e20dc91912f162354ce44350b97d366`.

Canonical `sql/start_values.sql` has no semantic change from base commit
`d91bad38c01bc74612a7aae571e9d9d54ceb4cba`. Live player-name/team/membership
drift is not grounds for a rewrite, so `start_values_2026.csv` remains
`6366b85300c4f9532f0866c602c6d262baaccf6c3a84b9252a6d2e8d46c541bb`.
Verification: all 131 predictor tests passed, including marked scratch-DB
SQL tests; Ruff passed. The optional-PyArrow warning remains non-fatal.

## 2019 stats experiment (2026-10-27): 2019 lowers skill; nothing changed

KTC labels start in 2020, so 2019 is the one season the MFL labels could add.
`training-data.zip` had no 2019 stats, which is why 2019 never became a row.
`scripts/add_2019_stats.py` writes `data/training-data-2019.zip`, a copy with a
2019 season for the zip's own players from Sleeper's weekly `pts_ppr`. The
sealed protocols hash the original zip, so it is untouched. The docstring
says how each field matches the zip's own definitions.

Built from the frozen refreshed v1 raw export, the labels gain 374 2019 rows
(246 with 5+ trades), and 2020–2025 are byte-identical to
`backchannel_labels_2019_2025_mfl.csv`. With 2019 present, the 5-season window
becomes eligible in `compare-labels`, and it scores 44.4% on 2024 against the
4-season window's 48.0%. Selection still picks 2021–24, so the gate result is
the same as on 2026-10-24
(`artifacts/backchannel_label_experiments_mfl_with2019.json`).

A sweep over every test season, with skill on the MFL labels at 5+ trades,
shows that adding 2019 lowers skill everywhere except 2021, where the window
was only one season:

| Test | 2019 added to the best window | Without 2019 | With 2019 |
| --- | --- | --- | --- |
| 2021 | 2020 | 25.2% | 26.1% |
| 2022 | 2020–21 | 44.8% | 41.1% |
| 2023 | 2020–22 | 52.2% | 46.3% |
| 2024 | 2020–23 | 48.0% | 44.4% |
| 2025 | 2021–24 / 2020–24 | 46.1% / 45.5% | 44.0% |

The 2019 rows are not used anywhere, and no promotion follows from this.

A follow-up on 2026-10-28 tested whether a shifting value scale explains
this. Each season's values were re-scaled three ways: by the mean of its top
30 start values, by the top 10 within each position, and as within-season
percentiles. The sweep was then rerun. The scale does vary (top-30 means run
3,271–4,822, with no steady trend), but re-scaling is not the fix:

| Test | Best window, unscaled | Best window, re-scaled (best of three) | All seasons, unscaled | All seasons, re-scaled (best of three) |
| --- | --- | --- | --- | --- |
| 2022 | 44.8% | 42.6% | 41.1% | 37.1% |
| 2023 | 52.2% | 50.4% | 46.3% | 46.7% |
| 2024 | 48.0% | 51.2% | 44.4% | 46.4% |
| 2025 | 46.1% | 44.5% | 44.0% | 44.5% |

Re-scaling helps 2024 and hurts the other three seasons. Training on every
season, 2019 included, never wins any season.

## Informational MFL-versus-KTC head-to-head (2026-10-28)

This ran on matched players with 5+ MFL trades and KTC values between 0 and
9,999. Both sources were trained on the same window from the original zip
(2020–2025) and scored on their own targets, as protocol #7 scores them. 2025
is reused, so this is informational only.

| Test | Window | n | MFL skill | KTC skill | MFL, drift-adjusted |
| --- | --- | --- | --- | --- | --- |
| 2023 | 2020–22 | 235 | 51.7% | 27.9% | 41.8% |
| 2024 | 2020–23 | 305 | 47.7% | 33.6% | 34.7% |
| 2025 | 2021–24 | 352 | 45.6% | 36.7% | 34.7% |

MFL values drift down by a median of about 10% a season, against 1–4% for KTC
on the same players. The no-change baseline misses that drift, and the model
learns it. Measured against start × the training median change, MFL's lead
is +13.9 points in 2023, +1.1 in 2024 and −2.0 in 2025. KTC's figures barely
move, since its drift is near zero. Player moves correlate at 0.69–0.74
between the sources. A model trained on MFL predicts KTC's moves poorly
(−2% to 21% skill), so the two do not agree on which players rose.

Protocol #7 gates on own-target skill against no change, so MFL's drift
favours it there. A pass there should be read with this in mind.

## How much of each source's movement points explain (2026-10-28)

The goal is to predict the movement in value from fantasy points, with either
source as the measuring stick. This run used the same matched players as the
section above. The target is each player's log change minus that season's
median change, so league-wide drift is removed. The same model was fitted
with and without the `points` feature. The test-season median comes from the
outcome itself, so these scores measure relative movement only.

| Test | n | MFL log-MAE, points / no points / no change | KTC log-MAE, points / no points / no change | Error cut by points, MFL / KTC |
| --- | --- | --- | --- | --- |
| 2023 | 235 | 0.253 / 0.345 / 0.383 | 0.218 / 0.323 / 0.305 | 26.6% / 32.7% |
| 2024 | 305 | 0.236 / 0.352 / 0.355 | 0.181 / 0.257 / 0.254 | 32.9% / 29.5% |
| 2025 | 352 | 0.229 / 0.350 / 0.351 | 0.174 / 0.244 / 0.233 | 34.6% / 28.9% |

Prediction-to-outcome correlation with points runs 0.76–0.81 for MFL and
0.71–0.78 for KTC. Without points it is 0.30–0.46 and 0.06–0.24. Both sources
carry a similar points signal. MFL's is slightly stronger in 2024–2025, and
its moves are larger (no-change error 0.35 against 0.24).

## Pooled MFL + KTC training (2026-10-28)

This uses the same drift-removed target as the section above. The start value
is the player's within-season percentile, so both sources share one scale.
Four models were trained on the same window: MFL only, KTC only, both pooled,
and both pooled with a source flag. Each was scored as log-MAE on the matched
players' own moves in each source.

| Scored on | MFL only | KTC only | Pooled | Pooled + flag | No change |
| --- | --- | --- | --- | --- | --- |
| MFL moves, 2023–25 average | 0.238 | 0.277 | 0.245 | 0.238 | 0.363 |
| KTC moves, 2023–25 average | 0.204 | 0.201 | 0.194 | 0.196 | 0.265 |

Pooling with the flag matches MFL-only on MFL moves and beats KTC-only on KTC
moves by about 2.5% (2.9% without the flag). The MFL-only model predicts KTC
moves almost as well as KTC's own model, and better in 2023 and 2024. The KTC
model does not transfer to MFL. With the drift and the scale removed, the
two sources largely agree. The poor transfer in the head-to-head section came
from MFL's drift, not from disagreement about players.

## Wider MFL load (2026-11-03 to 11-13): older seasons stop hurting

The first MFL loads read only two 1,500-league slices of each season's search
hits. Loading the rest for 2019–2021, plus 2018 from nothing, took the MFL
corpus in local thelab to 744 / 1,093 / 1,693 / 2,101 league-seasons for
2018–2021 (15.8k / 25.3k / 30.9k / 39.6k trades). v1 history was revised to
revision 4 for 2019–2021 and created for 2018 (2017-12-01 to 2019-01-15).

`data/backchannel_labels_2019_2025_mfl_wide.csv` is the v1 export of that
corpus (raw SHA-256
`9a61216f3f8d227e8fe506a647e53ff850d02400c6b797122a1d918b825291b8`), built
against `training-data-2019.zip`. 2022–2025 rows are unchanged. Trades behind
a 2019–2021 start value roughly doubled (medians 34/46/65 → 63/82/103), and the
rows with 5+ trades went 246/281/320 → 267/320/349.

Leave-one-season-out skill with drift removed, old labels → wide labels:
2019 −2.2% → 10.0%, 2020 30.2% → 33.4%, 2021 20.3% → 20.2%, 2024 31.1% →
34.7%, 2025 33.8% → 36.0%. In the window sweep a 2020-start window is now
the best for both 2024 (49.7% vs 48.0% old) and 2025 (47.5% vs 46.1%), and
adding 2019 costs 2–4 points instead of 4–6. 2018 has no stats row and no
label export yet.

`compare-labels` on the wide labels
(`artifacts/backchannel_label_experiments_mfl_wide.json`) selects 2021–24 on
2024 validation (49.75% vs 47.84% for 3 seasons and 45.39% for 5) and gains
2.86 / 3.06 points over the control on the two targets, against +2.51 / +2.59
on 2026-10-24. Final own-target skill 46.39% vs 43.61%. `promotion_authorized`
stays false: 2025 is reused.

## Standard-board (1QB) MFL load (2026-11-13 to 11-15)

The first MFL loads were superflex only (`mfl:load` defaults to
`--lineups=superflex`). Loading the standard-board dynasty leagues for
2019–2021 took the corpus to 4,192 / 4,767 / 5,118 league-seasons (84k / 88k /
89k trades) and v1 history to revision 5. The standard board, which had six
evidenced players on 2019-09-09 before, now has about 750 a season.

`sql/backchannel_labels_standard.sql` is the label export with
`board = 'standard'`; `data/backchannel_labels_2019_2025_mfl_standard.csv`
is its v1 build (raw SHA-256
`d04cf21b3376da8ee66afc49e8c2db9f8ec7259a2f0b649792e6239fd9756230`).
`data/backchannel_labels_2019_2025_mfl_full.csv` is the superflex export
from the same revision (raw
`8fc3d0554d285ad3f4541697709bc16193510548543924ed7d4458cbe7fce783`); it is
row-for-row identical to the 11-13 `_wide` file, so the boards are fitted
apart and the superflex results above stand.

| Standard board | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rows with 5+ trades | 291 | 316 | 341 | 43 | 94 | 174 | 193 |
| Median trades behind a start | 157 | 132 | 110 | 6 | 7 | 9 | 9 |
| LOSO skill, drift removed | 17% | 17% | 11% | −16% | 14% | 3% | 13% |
| Superflex LOSO skill | 10% | 33% | 20% | 23% | 43% | 35% | 36% |

The standard board is thin after 2021 (MFL's 120-league samples, few Sleeper
1QB dynasty trades), and its moves are harder to predict from points
everywhere. On matched players the boards agree on where a player starts
(percentile correlation 0.81–0.95) but only loosely on how they move (0.27–
0.69); QBs are 5–24% of the standard top 50 against 5–36% superflex.

Pooled training (percentile start, source flag, 4-season window, matched
players with 5+ trades on both boards and a KTC value; log-MAE, 2023–25
average): on superflex moves sf-only 0.176, sf+std 0.173, sf+std+ktc 0.176;
on KTC moves ktc-only 0.166, sf+std 0.162, sf+std+ktc 0.158; on standard
moves std-only 0.270, sf+std 0.288, no change 0.281. Adding the standard
board gains a point or two on the superflex and KTC tasks and nothing on its
own; the standard market is a separate, noisier target.

## Drift-split model (2026-11-20): the split is clean, the drift forecast is the hard part

`drift_model.py` fits v2's relative model on `log(end / start) - season
median` and adds one drift per fitted model (the mean of the training
seasons' medians, or the last season's), so `end = start * exp(drift +
relative)`. `evaluate` runs v2's folds for both and an oracle that swaps the
estimated drift for the season's best single shift. Skill against no change:

| Source, folds | v2 | split, mean drift | split, last drift | oracle shift |
| --- | --- | --- | --- | --- |
| MFL superflex, 2020–25 | 0.393 | 0.389 | 0.400 | 0.474 |
| KTC, 2021–25 | 0.337 | 0.335 | 0.337 | 0.346 |

On MFL the median log change by season was +0.08 (2019), −0.12, −0.08,
−0.12, −0.14, −0.15, −0.11 (2020–25); the best shift once the relative part
is in runs −0.04 to −0.13 and does not track the previous season. v2's trees
already absorb an average drift through the start-value intercept, so
splitting it out changes little on its own; the oracle says a drift forecast
that was right would be worth about 8 points on MFL and 1 on KTC. The split
is kept for what it makes explicit (the per-source slide, the portable
relative part) and for cross-source comparison, not for accuracy. The
season tool stays on v2. Artifacts:
`artifacts/{mfl_sf,ktc}_drift_split_{mean,last}_eval.json`.

## Features and tuning (2026-11-21): a point or two each, not the lever

Added one at a time to v2's feature set on the 2022–25 folds. Trade values
(superflex): `last_4_vs_season` +1.3 points of skill, a 90-day market
momentum feature (`log(start / value 90 days earlier)` from the local history)
+0.9, `boom_rate` +0.4, together +0.9; snap share, targets, draft slot,
experience, weekly consistency and the KTC trend fields are zero or negative.
KTC: `positional_competition` +1.1, `years_exp` +0.6, `receptions` +0.5, the
best four together +0.5. A 162-setting grid over learning rate, leaves,
rounds, leaf size and loss finds +1.6 on each source as the best of 162 on
the test years, with opposite directions (trade values: 31 leaves, squared
error; KTC: 7 leaves, 600 rounds), so the honest gain is under a point. The
window test on the same folds gives 2–4 points per clean season from 2020
on, and −1 to −2 for 2019. Per-season data depth and a weekly-sequence
model are the remaining levers; the feature and tuning scripts are not kept.

## Weekly-sequence model (2026-11-23): quarter sums beat the season total

`weekly_model.py` gives v2's learner the shape of the season on top of v2's
features. Four encodings were tried on v2's folds (`--sequence`): the raw 18
weekly totals, three shape summaries (`late_form`, `trend`, `boom_weeks`),
four quarter sums (weeks 1-4, 5-8, 9-13, 14-18), and quarters plus shape.
Every weekly or quarter total is monotone increasing, so more points in any
stretch never lowers the prediction (to within the ~0.05% that
`absolute_error`'s leaf refit allows).

| Source, folds | v2 | quarters | raw 18 weeks |
| --- | --- | --- | --- |
| Trade values, superflex, 2020–25 | 0.393 | **0.410** | 0.387 |
| Trade values, 2023 / 2024 / 2025 | 0.531 / 0.506 / 0.493 | 0.536 / 0.556 / 0.530 | 0.515 / 0.534 / 0.517 |
| KTC, 2021–25 | 0.337 | **0.349** | 0.319 |
| KTC, 2023 / 2024 / 2025 | 0.394 / 0.381 / 0.389 | 0.398 / 0.371 / 0.419 | 0.355 / 0.338 / 0.381 |

On the 2022–25 folds alone (the same cut as the feature ablation) quarters
add 2.6 points on the trade values (0.498 → 0.524), shape summaries 2.5, and
the two together 2.2; on KTC none of them help (0.365 → 0.363 quarters) and
the raw weeks cost 3 points on both. Stronger regularisation did not rescue
the raw sequence. So the market reads when the points came, at a coarse
grain, and roughly 1,000 training rows cannot support finer.

Quarters are the default. The season tool is unchanged: its user gives one
projected total, so a weekly profile sampled from the total (or quarters
entered directly) would have to come first. `--value-weeks k --value-path
<csv>` adds the player's own value path through week k for a mid-season
update, a different task not yet evaluated. Artifacts:
`artifacts/{mfl_sf,ktc}_weekly_{quarters,weeks}_eval.json`.

### Quarters from a total alone (2026-11-23): the gain needs the real line

Before wiring quarters into the season tool, the folds were rerun with the
test rows' quarters replaced by quarters derived from the total only, the
way the tool would have to: the position's mean quarter shares, shares by
position and games bucket, and an average over the 25 nearest training
players' actual shares (by position, points and games) applied to this total.

| 2022–25 folds | v2 | actual quarters | pos shares | pos × games shares | 25-nearest profiles |
| --- | --- | --- | --- | --- | --- |
| Trade values | 0.498 | 0.524 | 0.486 | 0.494 | 0.501 |
| KTC | 0.366 | 0.370 | 0.362 | 0.365 | 0.374 |

The gain is the timing itself; a profile guessed from the total gives it
back (+0.2 and +0.8 for the nearest-profile ensemble, inside the noise). So
the quarters model is not promoted behind the one-number interface. Where it
earns its place is a tool that asks when the points come (quarters, or a
shape preset such as fast start, late surge, even, or a missed stretch) and
shows how the timing moves the value; the season tool stays on v2.

### Season timing as a user input (2026-12-18): not for the pre-season tool

`timing_eval.py` redoes the timing choice under the selection protocol
(encoding chosen on the pooled 2022–24 folds with actual timing, frozen,
checked on 2025) and then feeds the test rows timing a season-tool user
could give instead of the real weekly line: a "weeks 10–18 share" slider
(nearest 10%), three presets (fast start / even / late surge, cut at 45% and
55% of points in weeks 10–18), or nothing (the position's average shape).
Models train on actual timing; v2's learner and parameters throughout.
Backchannel is the MFL superflex labels (`_mfl_full`, 5+ trades, 2020 on).

| Skill (select 2022–24 / check 2025) | Backchannel | KTC |
| --- | --- | --- |
| v2 | 0.498 / 0.510 | **0.370** / 0.389 |
| quarters, actual timing | **0.514** / 0.540 | 0.366 / 0.407 |
| halves, actual timing | 0.508 / 0.552 | 0.353 / 0.420 |
| halves, slider | 0.505 / 0.545 | 0.348 / 0.423 |
| halves, presets | 0.497 / 0.535 | 0.331 / 0.417 |
| quarters, presets | 0.502 / 0.503 | 0.354 / 0.397 |
| quarters, no answer | 0.491 / 0.480 | 0.362 / 0.377 |

Chosen on 2022–24: quarters on Backchannel (+1.6 there, +3.0 on 2025) and
plain v2 on KTC, where no timing encoding beats v2 on 2022–24 even though all
of them beat it on 2025 alone. The answer a user could give keeps a little on
Backchannel (slider +0.7 on 2022–24, presets about 0) and nothing on KTC,
and a timing model whose user skips the question is worse than v2 (−0.7 /
−3.0 on Backchannel). Before a season nobody knows when the points will come,
so the slider would be a guess layered on the points guess. The season tool
stays on v2. Timing earns its keep once it is observed: the short-window
tool's recent-form inputs already use it in-season. Artifact:
`artifacts/timing_eval.json`.

## Short windows: 3 and 6 games (2026-11-25)

`short_window.py` asks the season tool's question over the next 3 or 6
games: value on the Tuesday before week `w`, age, position, recent form
(season-to-date and last-3-week points per game, prior-season points, the
value's 3-week momentum) and the points scored in weeks `w .. w+k-1` (the
what-if), predicting the value on the Tuesday after the window. Same learner
as v2, monotone in window points and points per game. Every start week is
a row, so windows overlap. Folds train on seasons before the test season
(Backchannel from 2020, KTC from 2021); 2022-24 is selection, 2025 the
check. Nothing was tuned on 2025.

Labels: Backchannel from `sql/weekly_values.sql` (`baseline-hl28-v1`
superflex, reference value, newest revision: 5 for 2019-21, 3 for 2022-25;
`data/weekly_values_v1_sf.csv.gz`), windows with 5+ trades at both ends;
KTC from the zip's `weekly_ktc` (Tuesdays, weeks 1-18, so KTC windows end
before week 18).

Skill against no change, selection folds / 2025:

| | Backchannel 3 games | Backchannel 6 | KTC 3 games | KTC 6 |
| --- | --- | --- | --- | --- |
| Windows (selection) | 16,297 | 13,007 | 13,227 | 10,557 |
| Median move | 8.8% | 15.1% | 6.8% | 10.8% |
| Short model | 0.317 / 0.420 | 0.391 / 0.467 | 0.227 / 0.201 | 0.281 / 0.314 |
| Same, no window points | 0.273 / 0.353 | 0.279 / 0.335 | -0.003 / 0.045 | -0.041 / 0.014 |
| Season model scaled to the window | 0.083 / 0.074 | 0.170 / 0.159 | 0.145 / 0.147 | 0.199 / 0.248 |
| One league-wide drift | 0.024 / 0.015 | 0.053 / 0.036 | 0.006 / 0.010 | 0.005 / 0.011 |
| Value swing, 25th to 75th pct window ppg | 5% | 16% | 16% | 29% |

The season model on its own task, same folds and weekly labels: 0.507 /
0.496 Backchannel, 0.342 / 0.406 KTC. Relative MAE, short model vs no
change: Backchannel 12.3% vs 15.2% (3 games), 17.8% vs 23.9% (6); KTC 12.0%
vs 14.2%, 18.0% vs 22.0%. The season tool asked about a window (its pace
over a full season, the log change scaled to the window's share) gets less
than half the dedicated model's skill, so a short tool needs its own model.

The two sources fail differently:

- **KTC** prices news at once. Without the window's points the model has no
  skill at all; with them it cuts error by a fifth (3 games) to under a
  third (6), and the points move the answer a lot (16% / 29% between a weak
  and a strong window). Consecutive windows show no reversal (correlation
  0.05 / -0.02), so there is no sign of label noise.
- **Backchannel** lags. A 28-day half-life on trades means the value is
  still catching up on earlier weeks, and that catch-up is most of the
  skill: 0.27-0.35 without the window's points. The window's points add 4-7
  skill points over 3 games and 11-13 over 6; over 3 games the what-if
  barely moves the answer (5%).

Backchannel noise. The median window starts on 79 trades in the 150-day
window but ends on 6 trades in the last 14 days; 45% of 3-game labels end
on fewer than 5. Skill rises steeply with liquidity (3 games: 0.17 at 5-19
trades at the start, 0.21 at 20-49, 0.31 at 50-149, 0.45 at 150+; 6 games:
0.23 / 0.29 / 0.41 / 0.49). Consecutive 6-game moves reverse for thin
players (correlation -0.08 at 5-19 trades, -0.17 at 20-49, and -0.12 for
windows ending on 0-4 recent trades), which puts at least 15-33% of their
move variance down to noise; for 50+ trades they persist (+0.09 / +0.17), the
smoother's lag. Liquid players' short moves are real; thin players' are
partly noise and should be shown with a wide band or not at all.

**Verdict.** A 6-game tool is worth building: on KTC it reaches 0.28-0.31
skill (the season model is 0.34-0.41) with a large, monotone response to the
points entered, and on Backchannel it works for players with 50+ trades. A
3-game tool is weaker: KTC's moves are small (median 7%) and the model's
gain is 0.20-0.23; Backchannel's 3-game value barely reacts to the points.
3 games is fine as a preset of the 6-game tool's model family on KTC, not as
a Backchannel feature. Nothing was promoted; the sealed checks are untouched.

```bash
python -m predictor_v5.short_window evaluate --source bc    # artifacts/short_window_bc_eval.json
python -m predictor_v5.short_window evaluate --source ktc   # artifacts/short_window_ktc_eval.json
```

### Late season on its own (2026-11-25)

Skill against no change on every fold (2022-25), by the week of the window's
last game (`by_last_game_week_all_folds` in the reports):

| Last game in week | 8 | 10 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KTC, 3 games | 0.20 | 0.25 | 0.25 | 0.23 | 0.19 | 0.14 | 0.12 | 0.04 |
| KTC, 6 games | 0.30 | 0.29 | 0.30 | 0.30 | 0.29 | 0.26 | 0.24 | 0.19 |
| Backchannel, 3 games (no points) | 0.26 (0.21) | 0.13 (0.06) | 0.17 (0.12) | 0.14 (0.09) | 0.12 (0.06) | 0.22 (0.18) | 0.36 (0.36) | 0.46 (0.46) |
| Backchannel trades in the last 14 days, median | 11 | 11 | 10 | 7 | 5 | 3 | 2 | 1 |

Windows played entirely in weeks 14+ do behave differently. On KTC, 3-game
skill is 0.08 there against 0.23 for the rest of the season, with moves of
4% instead of 7%: once fantasy playoffs start, the market barely reprices on
points. On Backchannel, trades dry up after fantasy trade deadlines (1-5 in
the last 14 days), and the late "skill" (0.44) is the smoother settling,
with the window's points adding nothing (0.45 without them). Looking back
from week 14 at weeks 11-13 is a normal window: 0.23 on KTC for 3 games,
0.30 for 6.

### The 2026 slide and the shrinking scale (2026-11-30)

`slide.py` tried two ways to give the window models the season's own board
slide, both known at the window's start: the board's median weekly log
change over the last 3 weeks as an input (`slide_input`), and adding the
median miss of this season's windows that finished in the last 4 weeks
(`recent_miss`). Neither helps on the 2022-25 folds (Backchannel 3 games
0.317 base, 0.314 and 0.300; 6 games 0.391, 0.390, 0.358), and on 2026 they
help only a little (3 games 0.106 to 0.141 / 0.197, both 0.232; 6 games
0.089 to 0.110). The slide itself is not unusual: 2026 runs -1.6 to -2.5%
a week, about as in 2020 and 2022.

The cause was the scale. Backchannel's values shrink every season (stars
near 5,000 in 2025, 2,300 in 2026), and `log_start` puts 2026 players where
mid-tier players sat in training. Replacing it with the start value over
the median of that week's top-24 board values (`relative_start`) fixes it:

| Backchannel skill | 3 games: 2022-24 / 2025 / 2026 | 6 games: 2022-24 / 2025 / 2026 |
| --- | --- | --- |
| Base | 0.317 / 0.420 / 0.106 | 0.391 / 0.467 / 0.089 |
| Relative start | 0.324 / 0.422 / 0.513 | 0.401 / 0.469 / 0.608 |
| Oracle slide (true median shift) | 0.356 / 0.432 / 0.333 | 0.420 / 0.464 / 0.413 |

It is as good or better on every fold and every 2026 start week (3 games:
0.10 to 0.62 by week, against -0.01 to 0.26). KTC's scale is fixed, and
there neither change helps (3 games 2026: 0.278 base, 0.277 relative), so
KTC keeps the base model. The tool's Backchannel models now use the
relative start: on 2026 through the tool, 0.514 (3 games) and 0.607 (6),
with the 80% band holding 89-90%. Report: `artifacts/short_window_slide_eval.json`.

## Short-window tool (2026)

`window_tool.py`: pick a player, 1 to 17 games (3 and 6 are presets) and the week the window
starts. A finished window defaults to what the player scored and shows the
predicted value, the value at their own pace (points per game so far, shrunk
toward last season's with 3 games' weight) and the actual value after the
window, so the gap from pace is what those games did. A window still to come
takes the points as a what-if. Models are the study's full feature set per
source and length, trained on every season (KTC 2021-25, Backchannel
2020-25), with an 80% band from the last season's held-out residuals and the
same monotone grid as v2; Backchannel's models take the start value
relative to the week's top-24 board (above). KTC is the main source; Backchannel shows only for
players with 50+ trades in the 150-day window. Windows starting week 14 or
later carry a note that points move value much less then.

Inputs are exported from the thelab database with `sql/window_inputs.sql`
into `data/window_inputs_2026.csv` (KTC: the latest value within 7 days on
or before each Tuesday; Backchannel `baseline-hl28-v1`; Sleeper full-PPR
points). The local database no longer holds the trade corpus (2026-11-25:
461 trades against 397k behind the 10-09 fit), so 2026 Backchannel values
come from thelab-development instead: v1 was generated there for the
Tuesdays 2026-09-08 to 11-24 (708k trades on 10-13; one Basic one-off each,
about 1m40s) and exported read-only with `sql/bc_weekly.sql` into
`data/bc_weekly_2026.csv`, which replaces the local Backchannel columns
outright so every week comes from one corpus.

**Since 2026-12-30 the tool is on `baseline-hl28-v10`**, the model thelab
serves: models train on `data/weekly_values_v10_sf.csv.gz` (cached as
`artifacts/window_backchannel_v10_<games>.joblib`), and
`data/bc_weekly_2026.csv` is the v10 export (weeks 1-17; the v1 one, weeks
1-12, is kept as `bc_weekly_2026_v1.csv`). `sql/bc_weekly.sql` and
`sql/window_inputs.sql` default to v10. See "Labels on the served market
model" for what it costs in skill.

2026 so far (models never saw it; weeks 1-11):

| | windows | skill | with the true league drift | drift alone | 80% band holds |
| --- | --- | --- | --- | --- | --- |
| KTC, 3 games | 4,339 | 0.276 | 0.279 | 0.017 | 78% |
| KTC, 6 games | 2,827 | 0.348 | 0.352 | 0.024 | 78% |
| Backchannel, 3 games | 3,652 | 0.124 | 0.342 | 0.287 | 74% |
| Backchannel, 6 games | 2,421 | 0.103 | 0.418 | 0.323 | 65% |

Backchannel's whole board slid about 1.5-2% a week all season (median
-5.5% over 3 games, -10% over 6) and the model expected about 60% of that,
so it beats no change by only 10-12 points, falling from 0.28 for windows
starting in week 1 to about 0.05 by week 9, and its band is too narrow
(65-74% inside). Given the slide, the player signal is real: +5.5 points
over drift alone for 3 games, +9.5 for 6. A drift estimate from the
season's own recent weeks is the obvious fix and has not been tried.

```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -v season=2026 -v week1=2026-09-08 \
  -f predictor_v5/sql/window_inputs.sql --csv -o predictor_v5/data/window_inputs_2026.csv
python -m predictor_v5.window_tool --player "Ja'Marr Chase" --games 3                 # latest finished 3 games
python -m predictor_v5.window_tool --player "Ja'Marr Chase" --games 6 --start-week 12 --sweep 60,90,120
```

It is also on the app's **Next Games** page (`/window`, API under
`/api/v5/window`). Cached models are `artifacts/window_<source>_<games>.joblib`.

### Any window length (2026-12-19): one model per length, 1 to 17 games

The tool now takes any window from 1 to 17 games (3 and 6 stay as presets).
`any_window.py` tested whether one model per source, trained on every window
length with the length `k` as an input, could replace per-length models.
Skill vs no change, per-length / single model (Backchannel relative start,
5+ trades; 2026 windows need 50+ trades at the start, as in the tool):

| Games | KTC 2022–24 | KTC 2025 | KTC 2026 | BC 2022–24 | BC 2025 | BC 2026 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **0.097** / −0.061 | **0.104** / −0.106 | **0.153** / 0.045 | **0.216** / 0.144 | **0.286** / 0.150 | **0.380** / 0.177 |
| 3 | **0.227** / 0.202 | **0.201** / 0.167 | **0.278** / 0.261 | **0.324** / 0.310 | **0.422** / 0.404 | **0.512** / 0.487 |
| 6 | 0.281 / 0.277 | 0.314 / 0.307 | 0.351 / 0.348 | 0.401 / 0.397 | 0.469 / 0.473 | 0.608 / 0.603 |
| 9 | 0.302 / 0.316 | 0.368 / 0.362 | 0.384 / 0.389 | 0.450 / 0.451 | 0.477 / 0.492 | 0.645 / 0.645 |
| 12 | 0.326 / 0.352 | 0.378 / 0.383 | — | 0.469 / 0.463 | 0.467 / 0.484 | — |
| 17 | 0.406 / 0.374 | 0.407 / 0.436 | — | 0.484 / 0.502 | 0.507 / 0.506 | — |

The single model loses badly at 1–3 games (its trees are dominated by the
longer windows' larger moves) and wins only 1–3 points at 9+ games, not
consistently. So the tool trains one model per length on first use (about
10–15 seconds per source; cached as `artifacts/window_<source>_<games>.joblib`),
which keeps the 3- and 6-game models exactly as before. Skill rises with
the window length: longer windows give the points more time to move value.
2026 has windows only up to 11 games so far. The pooled model's per-length
80% band holds 80–85% on past seasons and 78% (KTC) / 89% (Backchannel) on
2026. Artifact: `artifacts/any_window_eval.json`.

## Independent 2026 MFL-versus-KTC replacement protocol

`predictor_v5.ktc_replacement_2026` is a separate, pre-outcome protocol.
KTC is the incumbent; verified `baseline-hl28-v1` MFL labels are the candidate.
Both models train on exactly 2021–2025 and score the same liquid matched
2026 player cohort, each against its own market outcomes and no-change
baseline. Start is 2026-09-09 and end is 2027-01-10, America/New_York;
KTC end observations must lie in the inclusive 2026-12-28–2027-01-10 window.
The raw KTC export preserves `9999` sentinel observations as provenance, but
the selected latest sentinel makes that player ineligible for the normalized
target; it never falls back to an older value. Scored KTC values must be
positive and below 9999. Positive MFL values require at least five trades at
both endpoints. There is no imputation or source substitution.

The gate uses full-precision MFL-minus-KTC normalized skill: at least -0.01
overall, at least -0.05 in each position, and at least 30 matched players in
each of QB/RB/TE/WR. Equality passes. Missing/invalid scoring evidence retains
KTC. A pass recommends MFL primary only for eligible players, with KTC fallback
when MFL evidence is missing or insufficient. Every result has
`promotion_authorized: false`. Any promotion requires a later, separately
reviewed manual runtime change; removing KTC fallback requires separate
coverage evidence. Results do not establish performance for excluded players.

Bootstrap output is the **paired raw MFL-minus-KTC MAE difference**, with
10,000 resamples, seed 20261024 and percentile interval [2.5, 97.5]. It mixes
the sources' distinct raw scales and is a diagnostic, not normalized skill
or a promotion gate. Rank diagnostics use independent descending average
ranks, Spearman correlation and raw mean absolute rank error. Bootstrap,
rank, residual, and coverage diagnostics are non-gating and must not choose
configuration or promotion.

### Source review and pre-outcome sealing

The final sealed replacement manifest and registry are present and verified,
alongside the existing sealed confirmation manifest and registry. Both
protocols are sealed, but neither has a real 2026 input registration,
season-end outcome bundle, claim, report, promotion, registry transition, or
result.
This documentation update does not register inputs, inspect outcomes, run
either protocol, or authorize execution, deployment, or promotion. The
existing confirmation's eight bound sources, manifest and registry remain
protected by PR #6 baseline
`1157678526d3408850780c7ec7808a730d8c2dbc`; its manifest SHA-256 is
`c376651de489d0ae5c6478c001d565bb635d6968b46df4a16e99875d9da7430e`.

The replacement seal is the final reviewed seal for the current source. Do
not regenerate or replace it, restore superseded seal files, or change any
sealed hash. A later registration and evaluation must use these existing
sealed artifacts.

The sealed files are:

- `data/ktc_replacement_2026_manifest.json`
- `data/ktc_replacement_2026_holdout_registry.json`

Use the historical-seal verification for this merged or later checkout:
`assert_historical_seal`, not the dedicated artifact-child handoff check
`assert_seal_handoff`. Do not regenerate a seal, alter either file, or create
a replacement pair after outcomes are available.

Do not rerun the seal generator or the artifact-child handoff as part of a
later operator run. Preserve any process or filesystem failure during an
evaluation for independent review; do not overwrite evidence or silently
resume or retry an evaluation. Follow the one-shot claim and confirmation
no-claim rules, and use a separately reviewed new protocol if recovery is
needed.

The frozen start CSV has SHA-256
`6366b85300c4f9532f0866c602c6d262baaccf6c3a84b9252a6d2e8d46c541bb`,
Git blob `ead24b508102ca2a1071d07f3f665e9ea920aa96`, introduced at `c415177`.
These identities freeze the existing bytes. **Raw start provenance is not
independently verified**: they do not prove its historical export or mapping.
This exception never extends to future KTC end observations.
Reports include `actual_dates.frozen_starts`: all frozen player keys sorted
by `(season, player_id)`, with actual `bc_date` and `ktc_date` (null where the
frozen source observation is absent), alongside the end observations/cutoffs.
Reporting these dates does not upgrade the raw-start provenance limitation.

The separate `data/ktc_replacement_mapping_snapshot.csv` freezes 532 dynasty
`(format, ktc_id, sleeper_id)` rows read from the local database
`postgres://localhost:5432/thelab` on 2026-10-25, after schema inspection.
Its SHA-256 is
`e4f4434801fcfab7ffa7c1d0d0ab8e74486329c39f0d44a649cb4757c1edc742`.
Only the mapping population was read, with this SELECT:

```sql
SELECT format, ktc_id, sleeper_id
FROM public.ktc_values
WHERE format = 'dynasty' AND sleeper_id IS NOT NULL
ORDER BY format COLLATE "C", ktc_id, sleeper_id COLLATE "C";
```

The canonical file has exactly those three columns, UTF-8 with LF records,
minimal CSV quoting, numeric KTC-ID ordering, and one-to-one nonempty keys.
No history dates or market values were queried to create it. The manifest's
`recipes.ktc.mapping_data` binds these bytes; SQL and mapping code have separate
identities. Registration and the KTC sidecar must bind the same snapshot.
Every future raw row, including rows excluded from scoring, must have an
identical frozen source-to-Sleeper mapping. New, missing, or changed mappings
refuse; do not refresh this snapshot after reviewing outcomes to make a run
pass. The future raw export must still contain every candidate in the fixed
window, and independent review must check completeness.

### Later independent review, registration and one-shot execution

Only after the complete 2026 season-end input bundles exist and have been
independently reviewed—and before creating registrations, transitioning either
registry, or opening any outcome—create the authoritative joint attestation.
It must name both already sealed manifest hashes, their fixed recipes, reviewer,
evidence commit/reference and review timestamp, and attest that the recipes were
committed before outcomes influenced either protocol and the evidence remains
untouched. That is review/Git evidence, not proof of non-observation. If either
protocol exposed outcomes without this review, do not claim an untouched
comparison. The replacement registry's reviewed paths are `sealed -> untouched
-> used` or `sealed -> reused`; `sealed`, `reused`, and `used` cannot evaluate.

Later, independently register the KTC raw end export, normalized target CSV,
2026-only stats ZIP and canonical provenance sidecar, and the MFL target CSV,
stats and registered sidecar in `data/ktc_replacement_2026_inputs.json`.
Bind their byte hashes and sealed SQL/extractor/mapping/build identities.
The replacement registry and registration hash the immutable joint-review
artifact; confirmation's later review/registration use its existing
`evidence_reference` fields to identify the same artifact. Preserve the
sealed confirmation schemas and recipe. Sharing MFL bytes does not waive
independent registration and validation. The two registrations must use
distinct physical regular outcome files for every outcome slot across both
protocols: do not use aliases, symlinks, or hard links, even when the evidence
bytes are identical. None of these real registration or outcome steps is
authorized by this documentation update; they require the independent review
and separate authorization described above.

Only after that later review and registration, run the protocols serially in
this exact order from `backend`:

```bash
python -m predictor_v5.ktc_replacement_2026
python -m predictor_v5 confirm-2026
```

Run replacement first: its preflight refuses to proceed when a confirmation
report already exists. Never run the commands concurrently. The replacement
command accepts no overrides. Metadata,
code/training identity, training coverage, joint review and both protocol
registrations are checked before any outcome read. Successful preflight
durably creates the manifest-keyed `.claim.json` under
`artifacts/replacements/` before hashing or opening outcomes; all inputs are
then validated before fitting. A canonical, no-replace report is written
under `artifacts/replacements/2026-<manifest-sha256>.json`.

Both `artifacts/replacements/` and `artifacts/confirmations/` must already
exist as regular directories. Tracked `.gitkeep` files provide them in a
fresh checkout; retain them when packaging the repository. Provision and
durably sync any manually restored directories before preflight. The runner
does not create missing parents during a one-shot attempt; a missing required
path or metadata file refuses with exit 2. General I/O and publication/fsync
failures exit 1; they must not be treated as input corrections.

A preclaim refusal (exit 2) reads no outcomes and permits correction and
review before retry. **Once a claim exists, never delete the claim or retry**,
including after a crash, exit 1/2, input-integrity error, or missing report.
The claim consumes the holdout even while the later manual registry update
is pending. Preserve claim, report (if present) and evidence; independently
review the failure and transition the registry to `used` with their identities.
Recovery requires a separately approved future holdout and new protocol for
a decision, not regenerating this result. Postclaim integrity refusals exit 2;
unexpected fit/I/O failures exit 1. Valid but insufficient cohorts produce a
retain-KTC report and exit 0. No result changes `season.py`, API, frontend,
deployment, or the confirmation registry automatically.

Confirmation has no durable claim file. Its registry does not record a
`used` claim, and a failure after fitting or outcome consumption may leave no
confirmation report. After any failure where outcome reading or fitting may
have begun, this protocol and holdout MUST NOT be retried. Preserve all files
and logs and escalate for independent review. Recovery requires a separately
approved future holdout and new protocol, or another independently authorized
path that does not rehabilitate or reuse this consumed holdout. A retry is
allowed only for an independently proven pre-outcome, pre-fit failure; an exit
2 from confirmation alone does not prove that no outcomes were opened. Keep an
external durable execution/exposure log for the confirmation command.

## v2 what-if model: games played and prior-year points (2026-10-28)

`whatif_v2.py` keeps v1's target, loss and parameters and adds three inputs
known at season start or part of the what-if: games played, points per game
and the player's points in the prior season. Position, age and start value
are unchanged. The market prices per-game production, so a 200-point season
in 12 games moves value more than 200 in 17; v1 could not tell them apart.

Season folds (train on seasons < Y, test on Y), skill versus no-change:

| Labels | Rows | v1 skill | v2 skill | v1 MAE | v2 MAE |
| --- | --- | --- | --- | --- | --- |
| KTC 2021–25 | 1,582 | 0.275 | 0.337 | 453 | 414 |
| Backchannel ≥5 trades, 2022–25 | 1,272 | 0.437 | 0.460 | 170 | 163 |

KTC by season (v1 → v2): 2021 0.10 → 0.10, 2022 0.24 → 0.32, 2023 0.26 →
0.39, 2024 0.31 → 0.38, 2025 0.37 → 0.39. Every position improves. Points
per game is most of the gain on its own (0.326); start-value percentile,
draft pick and years of experience were also tried and do not help.
Reports: `artifacts/ktc_v2_eval.json`, `artifacts/backchannel_v2_eval.json`.

```bash
python -m predictor_v5.whatif_v2 evaluate
python -m predictor_v5.whatif_v2 --labels backchannel:predictor_v5/data/backchannel_labels_2019_2025.csv \
    --min-trades 5 evaluate --min-season 2021
python -m predictor_v5.whatif_v2 season --player "Bijan Robinson" --points 300 --games 12
```

Prior-year points come from the stats archive's own previous-season row
(the same points definition as the season being predicted, and what the
season tool uses for 2026), falling back to the archive's `prior_year_fp`
field for 2020, whose previous season is not in the archive. Rookies get 0.

The monotone sweep moves points and points per game together at the row's
games, so a what-if curve never falls as points rise at a fixed games count.

**Why a new module.** The sealed 2026 confirmation and replacement protocols
bind the SHA-256 of `model.py`, `data.py`, `evaluate.py`, `labels.py` and
`__main__.py`. Changing them would make those protocols refuse to run after
the season. v2 imports from them and changes nothing in them, so the sealed
checks still score v1, and `python -m predictor_v5 evaluate` is unchanged.

## Pooled MFL + KTC relative-movement model does not beat v2 (2026-10-28)

`scripts/pooled_relative_movement_eval.py` trains one model on both markets
(KTC and the MFL-inclusive Backchannel labels with ≥5 trades) with the target
measured relative to each market's season median change and a per-source
drift estimate added back, and scores it on each source's own rows in value
MAE on the 2022–25 folds. Variants: raw log start value, within-season
percentile, or start relative to the season's 90th percentile; with and
without a source flag; drift from the training seasons' mean, last three,
last one, or the oracle.

| Model | Backchannel MAE (n 1,290) | KTC MAE (n 1,401) |
| --- | --- | --- |
| No change | 295.1 | 606.2 |
| **v2 per source** | **147.7** | **378.5** |
| Single source, drift split out, log start | 147.3 | 379.2 |
| Pooled + flag, log start | 149.9 | 391.1 |
| Pooled + flag, start percentile | 152.0 | 425.5 |
| Pooled + flag, start vs 90th percentile | 147.4 | 412.8 |

Pooling never beats v2 on KTC and at best ties on Backchannel; the drift
estimate choice moves results under 1%, and splitting drift out ties v2,
which already learns each source's near-constant drift. A shared start
scale costs KTC 9–12%: its absolute value level carries information. The
season tool keeps v2 per source.

## Tuning v2 does not move it (2026-10-29)

`scripts/tune_whatif_v2.py` swept the v2 model's parameters, selecting on
the 2022–24 folds of both sources (mean of the two skills) and reporting
2025 separately. Stage 1: learning rate {0.03, 0.05, 0.1} × iterations
{150, 300, 600} × leaves {7, 15, 31} × min samples per leaf {10, 20, 40}.
Stage 2: L2 {0, 1, 5, 20} × loss {absolute, squared} × training window
{all, last 3, last 4 seasons} × one model or one per position, plus max
depth {3, 4, 6}.

| Variant | Selection skill (2022–24, KTC / Backchannel) | 2025 skill (KTC / Backchannel) |
| --- | --- | --- |
| **current** (lr 0.05, 300 iters, 15 leaves, 20/leaf, L2 1, absolute) | 0.370 / 0.501 | 0.389 / 0.493 |
| best of stage 1 (600 iters) | 0.376 / 0.500 | 0.389 / 0.491 |
| squared-error loss | 0.26–0.28 / 0.50 | 0.35 / 0.48 |
| one model per position | 0.269 / 0.435 | 0.352 / 0.469 |
| last-3-season window | 0.363 / 0.491 | 0.422 / 0.458 |
| max depth 3 | 0.338 / 0.490 | 0.394 / 0.492 |

Nothing beats the current parameters by more than 0.3 skill points on the
selection folds, and that gain does not show on 2025. Squared error and
per-position models are clearly worse; a shorter window trades Backchannel
for KTC. The parameters stay as they are; with these seven inputs the model
is at its ceiling, and further gains need new information, not tuning.

## 80% bands around v2 (2026-10-29)

Every v2 prediction now carries a low and high value: the 10th and 90th
percentiles of the outcome, an 80% band. The band is a fixed log offset per
quantile around the median curve, so it is monotone in points and ordered.
The offsets are the residual quantiles of a model trained on all but the
last training season and scored on that season (held-out residuals; the
same model's in-sample residuals give a band that holds only 60-75%).

Fold check (train < Y, test Y), share of outcomes inside the band and the
band's median width as a share of start value:

| Labels | Inside | Below / above | Median width | By season (inside) |
| --- | --- | --- | --- | --- |
| KTC 2021-25 | 81.5% | 8.8% / 9.7% | 62% of start | 2021 74%, 2022 82%, 2023 82%, 2024 82%, 2025 84% |
| Backchannel >=5 trades, 2022-25 | 77.9% | 11.7% / 10.4% | 69% of start | 2022 67%, 2023 80%, 2024 82%, 2025 81% |

QBs are the least covered (74% KTC, 71% Backchannel) and TEs/WRs the most
(85-86% KTC); the band is one offset for all positions. Quantile-loss trees
(``loss="quantile"``) were tried first and under-cover badly (64-67% inside
for the same nominal 80%), because they overfit the small training set.
Reports: the ``band`` block of ``artifacts/ktc_v2_eval.json`` and
``artifacts/backchannel_v2_eval.json``. The season tool, its API
(``low``/``high`` on each prediction, a ``band`` block per source) and the
2026 Season page show the band.

## Season tool (2026)

Type a player's projected season points and games played and get their
predicted end-of-season value, starting from their value on 2026-09-09 (the
day before kickoff). It's on the app's **2026 Season** page (`/season`, API
under `/api/v5/season`, `games` query parameter) and on the command line:

```bash
python -m predictor_v5.whatif_v2 season --player "Ja'Marr Chase" --sweep 150,250,350 --games 16
python -m predictor_v5 season --player "Ja'Marr Chase" --sweep 150,250,350   # full 17-game season
```

The tool uses the v2 model with its 80% band (sections above). Games
default to 17 and the player's 2025 points come from the stats archive. Cached models are
`artifacts/season_ktc_v2.joblib` and
`artifacts/season_backchannel_v10_v2.joblib` (since 2026-12-30: v10 labels,
plain v2, start values `data/start_values_2026_v10.csv`; see "Labels on the
served market model"; the text below is the v1 history).

Each player gets two predictions, each from its own source's start value:

- **Backchannel** (primary): trained on 2022–2025 Backchannel labels with
  ≥5 trades. Players with fewer than 5 trades before the cutoff get no
  Backchannel prediction, because their value is Backchannel's ADP prior.
- **KTC**: trained on 2020–2025 KTC labels.

Start values are in `data/start_values_2026.csv`, exported from the thelab
database with `sql/start_values.sql` (Backchannel model `baseline-hl28-v1`;
522 players with a KTC value plus 6 rostered players with ≥20 trades).

Backchannel's value scale shrinks every season: well-traded stars started
near 8,000 in 2022, 5,000 in 2025 and 2,900 in 2026. Read its predictions as
a change from the player's own start value. Since 2026-12-01 the Backchannel
model reads the start value relative to its season's board (next section).

### Backchannel start relative to the board (2026-12-01)

The short-window models got most of their 2026 Backchannel skill back by
reading the start value relative to the board (`slide.py`), so the season
model now does the same: each season's start and end values are multiplied
by 10,000 over its board top (the median start value of its top 24 players
with 5+ trades), the model trains on that, and predictions are divided back.
The target, the log change, doesn't move under a common rescale; only the
start-value input becomes relative. `season_relative.py` scores it against
plain v2 on v2's folds (train on every earlier season):

```bash
python -m predictor_v5.season_relative evaluate   # artifacts/season_relative_eval.json
```

| Skill vs no change | v2 | relative |
|---|---|---|
| 2022 | 0.425 | 0.449 |
| 2023 | 0.511 | 0.514 |
| 2024 | 0.440 | 0.516 |
| 2025 | **0.498** | 0.477 |
| Selection 2022–24 | 0.460 | **0.493** |
| All four folds (n 1,272) | 0.468 | **0.490** |

Bands cover 80–83% for both. Relative wins the selection years by 3 points
and loses the 2025 check by 2, which matches the earlier re-levelling try
(43% vs 45% on 2025). What decided it is 2026: the board top is 1,922
against 3,275 in 2025 and 4,000–4,600 in 2022–24, so plain v2 reads 2026's stars as
mid-tier players and predicts a median **+2.7%** change for the 346 traded
players at a full 17 games and their 2025 points. The relative model
predicts **−21%**. Backchannel's own 2026 values have already fallen a
median 10.6% from week 1 to week 12 for players with 5+ trades (902
players, `data/bc_weekly_2026.csv`), so v2's direction is wrong and the
relative model's is right.


## Labels on the served market model, baseline-hl28-v10 (2026-12-30)

thelab-development serves `baseline-hl28-v10` (the code default); the
labels above are `baseline-hl28-v1`. The shared database now keeps only v10,
2026 season, so the 2019-2025 v10 history was generated in the local `thelab`
database (which holds the 2018-2025 Sleeper + MFL corpus) for the 151 dates
the labels and weekly values read: each season's start and end cutoffs, the
next season's board on each end date, and every Tuesday. One date takes about
3 s. The 2026 Tuesdays come from the shared database (read-only).

Files: `data/backchannel_labels_2019_2025_v10.csv` (built with
`--training-data data/training-data-2019.zip`), `data/weekly_values_v10_sf.csv.gz`,
`data/bc_weekly_2026.csv` (weeks 1-17; v1 stopped at week 12 and is kept as
`bc_weekly_2026_v1.csv`), `sql/bc_weekly.sql` (`-v model_version`).
Scripts and results: `scripts/v10_labels/` (`season_eval.py`, `window_eval.py`,
`matched.py`). Three label sets: the shipped v1 labels (older corpus), v1 on
today's corpus (newest revision), and v10 on today's corpus.

Season tool folds (train on earlier seasons; skill vs no change, 5+ trades):

| | shipped v1 | v1 today | v10 today |
|---|---|---|---|
| v2, selection 2022-24 | 0.460 | 0.394 | **0.477** |
| v2, 2025 check | **0.498** | 0.474 | 0.488 |
| relative (the tool), selection | **0.493** | 0.377 | 0.457 |
| relative, 2025 | 0.477 | 0.469 | **0.496** |
| v2 on the 1,269 player-seasons all three share, all folds | 0.468 | 0.420 | **0.494** |
| Season moves vs KTC's, correlation after drift, matched | **0.721** | 0.711 | 0.682 |

v10's board top barely moves (2,272-2,745 for 2022-25, against 4,572 to
3,275 under shipped v1), so the relative start no longer helps there. v10's
season moves are easier to predict but track KTC a little less (2024 0.66,
2025 0.63 against 0.73 / 0.70).

Short-window tool (`any_window` folds, dedicated model per length, relative
start; 2026 is windows starting weeks 1-11 with 50+ trades, matched):

| | shipped v1 | v1 today | v10 today |
|---|---|---|---|
| 3 games, selection / 2025 | **0.324** / **0.422** | 0.316 / 0.389 | 0.285 / 0.343 |
| 6 games, selection / 2025 | **0.401** / **0.469** | 0.367 / 0.448 | 0.351 / 0.412 |
| 3 / 6 games, 2026 | **0.513** / **0.608** | 0.506 / 0.590 | 0.431 / 0.444 |

v10's weekly moves are smaller (3-game median 6.6% vs 7.8%; late season
4.3% vs 6.4%), and windows ending on 0-4 recent trades lose most of their
skill (0.11 vs 0.31), so the short tool scores lower on v10 everywhere.

**Switched (2026-12-30, Jay's call): both tools now read v10.** Season tool:
`season.BACKCHANNEL_LABELS` is the v10 file, the Backchannel model reads the
plain start value (`relative: False`), and start values come from
`data/start_values_2026_v10.csv` (`sql/start_values.sql`, now v10 by
default). `data/start_values_2026.csv` stays the v1 export because the sealed
2026 replacement protocol pins its hash. Short-window tool: v10 history and
2026 Tuesdays (above), and `window_inputs_2026.csv` re-exported (points
through week 16; KTC now as stored in the shared database: median 0.4% off
the old export, 90th percentile 2.8%). Cache names carry `v10`, so v1-era
caches on disk are not reused.
