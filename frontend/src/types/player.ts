export interface WeeklyStat {
  week: number;
  fantasy_points: number;
  games_played: number;
  snap_pct: number;
}

export interface WeeklyKTC {
  week: number;
  ktc: number;
  date: string;
}

export interface PlayerSeason {
  year: number;
  age: number;
  years_exp: number;
  start_ktc: number;
  end_ktc: number;
  fantasy_points: number;
  games_played: number;
  ppg?: number;
  ktc_30d_trend: number | null;
  ktc_90d_trend: number | null;
  ktc_volatility: number;
  prior_year_fp: number;
  prior_year_games: number;
  fp_change_yoy: number;
  start_position_rank: number;
  weekly_stats: WeeklyStat[];
  weekly_ktc: WeeklyKTC[];
}

export interface Player {
  player_id: string;
  name: string;
  position: string;
  seasons: PlayerSeason[];
  live_ktc?: number;
}

export interface PredictionMeta {
  model_id?: string | null;
  start_ktc_used?: number | null;
  ppg_used?: number | null;
  ppg_source?: string | null;
  ktc_source?: string | null;
}

export interface PlayerSummary {
  player_id: string;
  name: string;
  position: string;
  latest_ktc: number | null;
  ppg?: number | null;
  predicted_end_ktc?: number | null;
  predicted_delta_ktc?: number | null;
  predicted_pct_change?: number | null;
  prediction_meta?: PredictionMeta | null;
}

export interface PlayerList {
  players: PlayerSummary[];
  total: number;
}

export interface EOSPrediction {
  player_id?: string;
  name?: string;
  position: string;
  start_ktc: number;
  predicted_end_ktc: number;
  predicted_delta_ktc: number;
  predicted_pct_change: number;
  low_end_ktc?: number;
  high_end_ktc?: number;
  model_version: string;
  anchor_year?: number;
  anchor_source?: string;
  baseline_year?: number;
  prediction_meta?: PredictionMeta | null;
}

export interface EOSPredictRequest {
  position: string;
  start_ktc: number;
  games_played: number;
  ppg: number;
  age?: number;
  weeks_missed?: number;
  draft_pick?: number;
  years_remaining?: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  description: string;
  created: string;
  features_count?: number | Record<string, number>;
  positions: string[];
  is_default: boolean;
  metrics: Record<string, unknown>;
}

export interface ModelsListResponse {
  models: ModelInfo[];
  default_model: string;
}

export interface EOSBatchRequest {
  position: string;
  start_ktc: number;
  games_played: number;
  ppg_values: number[];
  age?: number;
  weeks_missed?: number;
  draft_pick?: number;
  years_remaining?: number;
}

export interface EOSBatchResponse {
  predictions: EOSPrediction[];
  model_version: string;
}

export interface HistoricalPrediction {
  year: number;
  model_version: string;
  start_ktc: number;
  actual_end_ktc: number | null;
  predicted_end_ktc: number;
  predicted_delta_ktc: number;
  predicted_pct_change: number;
  low_end_ktc: number | null;
  high_end_ktc: number | null;
  error: number | null;
  games_played: number;
  ppg: number;
}

export interface HistoricalResponse {
  player_id: string;
  name: string;
  position: string;
  predictions: HistoricalPrediction[];
}

// ── v5 season tool ───────────────────────────────────────────────────────

export interface SeasonSourceValue {
  start_value: number | null;
  start_date: string | null;
  trades?: number | null;
  predictions?: { points: number; value: number; change: number; low: number; high: number }[] | null;
  train_seasons?: number[];
  band?: { low_quantile: number; high_quantile: number; coverage: string; calibration_season: number | null };
  note?: string | null;
}

export interface SeasonPlayer {
  player_id: string;
  name: string;
  position: string;
  team: string | null;
  age: number | null;
  backchannel: SeasonSourceValue;
  ktc: SeasonSourceValue;
}

export interface SeasonPrediction extends SeasonPlayer {
  season: number;
  cutoff: string;
  games: number;
  prior_points: number;
}

export interface SeasonInfo {
  season: number;
  cutoff: string;
  players: number;
  sources: Record<string, string>;
}

// ── v5 short-window tool ─────────────────────────────────────────────────

export interface WindowSourceValue {
  label: string;
  start_value: number | null;
  start_date: string | null;
  actual_value: number | null;
  actual_change: number | null;
  trades?: number | null;
  predictions: { points: number; value: number; change: number; low: number; high: number }[] | null;
  pace?: { ppg: number; points: number; value: number };
  train_seasons?: number[];
  note: string | null;
}

export interface WindowPlayer {
  player_id: string;
  name: string;
  position: string;
  team: string | null;
  ktc_value: number | null;
}

export interface WindowPrediction {
  player_id: string;
  name: string;
  position: string;
  team: string | null;
  season: number;
  games: number;
  start_week: number;
  last_game_week: number;
  finished: boolean;
  window_games: number;
  actual_points: number | null;
  late_season: boolean;
  note: string | null;
  ktc: WindowSourceValue;
  backchannel: WindowSourceValue;
}

export interface WindowInfo {
  season: number;
  games: number[];
  preset_games?: number[];
  last_played_week: number;
  sources: Record<string, string>;
  backchannel_min_trades: number;
}
