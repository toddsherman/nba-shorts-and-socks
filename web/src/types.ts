export type StudyMode = 'shorts' | 'socks' | 'both'

export interface OverlayGeometry {
  crop_box_1000: [number, number, number, number]
  shorts_box_1000: [number, number, number, number]
  shorts_polygon_1000: [number, number][]
  waist_y_1000: number
  hem_y_1000: number
  head_top_y_1000: number
  foot_bottom_y_1000: number
  knee_y_1000: number | null
  joints_1000: Record<string, [number, number]>
  axis: [number, number]
}

export interface SockOverlayGeometry {
  sock_polygons_1000: [number, number][][]
  cuff_pts_1000: [number, number][]
  ankle_pts_1000: [number, number][]
  knee_pts_1000: [number, number][]
}

export interface SockObservation {
  sock_height_in: number
  sock_height_cm: number
  sock_2d_raw_in: number
  sock_tibia_ratio_in?: number
  sock_direct_3d_in?: number
  pose_correction_in: number
  pct_shin: number
  pct_height: number
  above_shoe_in: number | null
  tibia_pitch_deg: number | null
  has_3d_pose: boolean
  legs_used: string
  sock_score: number
  is_no_show: boolean
  confidence: 'high' | 'medium' | 'low'
  vlm_style: string
  wearing_tights: boolean
  has_stripes: boolean
  overlay?: SockOverlayGeometry | null
}

export type BodyPoseType =
  | 'standing_upright'
  | 'walking_jogging'
  | 'dribbling_crouching'
  | 'jumping_shooting'

export type PositionCode = 'PG' | 'SG' | 'SF' | 'PF' | 'C'

export interface PlayerObservation {
  id: string
  bref_id?: string
  season: string
  start_year: number
  end_year: number
  player_name: string
  team: string
  pos?: string
  games?: number
  mp?: number
  honors: string[]
  height_in: number
  height_cm: number
  height_display: string
  photo_licensed: boolean
  image_url: string | null
  thumb_url: string | null
  source_url: string | null
  file_title: string | null
  img_width: number | null
  img_height: number | null
  artist: string | null
  license: string | null
  date_confidence: string | null
  date_source: string | null
  outseam_in: number
  outseam_cm: number
  outseam_2d_raw_in: number
  pose_correction_in: number
  pct_height: number
  hem_to_knee_in: number | null
  scale_method: string
  confidence: 'high' | 'medium' | 'low'
  pose: string
  body_visibility: string
  hem_vs_knee_vlm: string | null
  has_3d_pose: boolean
  thigh_pitch_deg: number | null
  torso_pitch_deg: number | null
  knee_angle_deg: number | null
  crouch_ratio_3d: number | null
  eff_cos_3d: number | null
  sam_shorts_score: number
  vision_joints: number
  overlay: OverlayGeometry | null
  sock?: SockObservation | null
}

export interface PreviewPlayer {
  id: string
  player_name: string
  height_display: string
  outseam_in: number
  outseam_cm: number
  sock_height_in?: number | null
  sock_height_cm?: number | null
  photo_licensed: boolean
  image_url: string
  thumb_url: string
  source_url: string | null
  license: string | null
  artist?: string | null
}

// Compact tuple for 60 FPS HiDPI <canvas> scatter:
// Shorts: [outseam_in, pct_height, hem_to_knee_in, pose_code (0..3), pos_code (0..4 or -1), height_in, player_name]
// Socks:  [sock_height_in, pct_shin, above_shoe_in, pose_code (0..3), pos_code (0..4 or -1), height_in, player_name]
export type ScatterDotTuple = [number, number, number | null, number, number, number, string]

export interface SeasonSockStats {
  n_obs: number
  n_unique_players: number
  n_licensed_photos?: number
  coverage_pct: number
  mean_in: number
  median_in: number
  q25_in: number
  q75_in: number
  ci95_low_in: number
  ci95_high_in: number
  std_in: number
  trend_in: number
  mean_2d_raw_in: number
  trend_2d_raw_in: number
  mean_cm: number
  trend_cm: number
  mean_pct_shin: number
  trend_pct_shin: number
  mean_above_shoe_in: number | null
  trend_above_shoe_in: number | null
  stripes_pct: number
  tights_pct: number
}

export interface SeasonSummary {
  season: string
  start_year: number
  end_year: number
  in_progress: boolean
  era_id: string
  sock_era_id?: string
  roster_total_players?: number
  n_players: number
  n_unique_players: number
  n_licensed_photos?: number
  coverage_pct?: number
  mean_in: number
  median_in: number
  q10_in?: number
  q25_in: number
  q75_in: number
  q90_in?: number
  ci95_low_in: number
  ci95_high_in: number
  min_in: number
  max_in: number
  std_in: number
  trend_in: number
  mean_2d_raw_in: number
  trend_2d_raw_in: number
  mean_cm: number
  trend_cm: number
  mean_pct_height: number
  trend_pct_height: number
  mean_hem_to_knee_in: number | null
  trend_hem_to_knee_in: number | null
  sock?: SeasonSockStats
  preview_players?: PreviewPlayer[]
  dots?: ScatterDotTuple[]
  sock_dots?: ScatterDotTuple[]
  players?: PlayerObservation[]
}

export interface SeasonDetailPayload {
  season: string
  players: PlayerObservation[]
}

export interface LedgerRow {
  id: string
  season: string
  start_year: number
  player_name: string
  team: string
  pos?: string
  mp?: number
  height_in: number
  height_display: string
  photo_licensed: boolean
  image_url: string | null
  thumb_url: string | null
  source_url: string | null
  file_title: string | null
  license: string | null
  artist: string | null
  outseam_in: number
  outseam_cm: number
  outseam_2d_raw_in: number
  pose_correction_in: number
  pct_height: number
  hem_to_knee_in: number | null
  sock_height_in?: number | null
  sock_height_cm?: number | null
  sock_pct_shin?: number | null
  sock_above_shoe_in?: number | null
  sock_tibia_pitch_deg?: number | null
  sock_pose_correction_in?: number | null
  wearing_tights?: boolean | null
  has_stripes?: boolean | null
  pose: string
  has_3d_pose: boolean
  thigh_pitch_deg: number | null
  crouch_ratio_3d: number | null
  confidence: 'high' | 'medium' | 'low'
  scale_method: string
}

export interface HistoricalEra {
  id: string
  name: string
  short_name: string
  start_year: number
  end_year: number
  color: string
  summary: string
}

export interface Milestone {
  year: number
  season: string
  label: string
  detail: string
}

export interface PoseBucketStat {
  pose: string
  label: string
  count: number
  pct_total: number
  avg_thigh_pitch_deg?: number
  avg_tibia_pitch_deg?: number
  avg_torso_pitch_deg?: number
  avg_knee_angle_deg?: number
  avg_crouch_ratio?: number
  raw_2d_bias_in: number
  corrected_3d_bias_in: number
  avg_correction_in: number
}

export interface MultiPoseExample {
  season: string
  player_name: string
  height_display: string
  spread_2d_in: number
  spread_3d_in: number
  samples: {
    id: string
    photo_licensed: boolean
    image_url: string
    thumb_url: string
    source_url: string | null
    license: string | null
    pose: string
    outseam_2d_raw_in: number
    outseam_in: number
    thigh_pitch_deg: number | null
    knee_angle_deg: number | null
    crouch_ratio_3d: number | null
  }[]
}

export interface PoseAnalysisSummary {
  pct_with_3d_pose: number
  across_pose_spread_2d_in: number
  across_pose_spread_3d_in: number
  buckets: PoseBucketStat[]
  multi_sample_groups: number
  multi_sample_observations: number
  intra_player_mean_std_2d_in: number
  intra_player_mean_std_3d_in: number
  examples: MultiPoseExample[]
}

export interface PositionTrendSeries {
  pos: PositionCode
  count: number
  avg_height_in: number
  avg_outseam_in: number
  avg_pct_height: number
  era_adjusted_diff_in: number
  trend_in: number[]
}

export interface PositionAnalysisSummary {
  years: number[]
  positions: PositionTrendSeries[]
}

export interface HeightBracketStat {
  id: string
  label: string
  count: number
  avg_height_in: number
  avg_outseam_in: number
  avg_pct_height: number
  era_adjusted_diff_in: number
}

export interface SockDatasetSummary {
  total_seasons: number
  total_observations: number
  total_licensed_photos?: number
  unique_player_seasons: number
  unique_players: number
  avg_per_season: number
  min_per_season: number
  max_per_season: number
  lowest_season: { season: string; mean_in: number; trend_in: number }
  peak_season: { season: string; mean_in: number; trend_in: number }
  latest_season: { season: string; mean_in: number; trend_in: number }
  peak_drop_in: number
  modern_rebound_in: number
  shorts_socks_r_all: number
  shorts_socks_r_since_1965: number
  shorts_socks_trend_r_since_1965: number
  stripes_pct_1970s: number
  tights_pct_2020s: number
  high_med_confidence_pct: number
}

export interface DatasetPayload {
  schema_version?: number
  generated_at: string
  summary: {
    total_seasons: number
    total_observations: number
    total_licensed_photos?: number
    seasons_with_licensed_photos?: number
    unique_player_seasons?: number
    total_census_player_seasons?: number
    league_coverage_pct?: number
    avg_per_season: number
    min_per_season: number
    max_per_season?: number
    unique_players: number
    total_census_unique_players?: number
    shortest_season: { season: string; mean_in: number; trend_in: number }
    longest_season: { season: string; mean_in: number; trend_in: number }
    latest_season: { season: string; mean_in: number; trend_in: number }
    peak_gain_in: number
    modern_pullback_in: number
    high_med_confidence_pct: number
  }
  sock_summary?: SockDatasetSummary
  pose_analysis: PoseAnalysisSummary
  sock_pose_analysis?: PoseAnalysisSummary
  position_analysis?: PositionAnalysisSummary
  sock_position_analysis?: PositionAnalysisSummary
  height_analysis?: HeightBracketStat[]
  sock_height_analysis?: HeightBracketStat[]
  eras: HistoricalEra[]
  sock_eras?: HistoricalEra[]
  milestones: Milestone[]
  sock_milestones?: Milestone[]
  seasons: SeasonSummary[]
}
