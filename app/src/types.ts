export interface PlanInfo {
  fmt: string;
  mm: number;
  height_mm: number;
  aspect: number;
  film_w: number;
  film_h: number;
  pad: number;
  ym: number;
  nx: number;
  ny: number;
  step_x: number;
  step_y: number;
  travel_x: number;
  travel_y: number;
  points: [number, number][];
}

export interface CameraField {
  value: string;
  choices: string[];
  readonly: boolean;
  label: string;
}

export interface CameraMeta {
  model?: string;
  certified?: boolean;
  sensor_width_mm?: number;
  fields?: Record<string, CameraField>;
  writable?: string[];
  unavailable?: string[];
  libgphoto2?: string;
  python_gphoto2?: string;
}

export interface MatchInfo {
  shift: [number, number];
  rot: number;
  scale: number;
  count: number;
  err: number;
}

export interface PerfsInfo {
  centers: [number, number][];
  px_pitch: number;
  tilt: number;
  width_mm: number;
  mag: number;
  preview?: string;
  src?: string;
}

export interface RawChannelStat {
  near_pct: number;
  clip_pct: number;
  p50?: number;
  p92?: number;
  p99?: number;
  p999: number;
  black: number;
  white: number;
}

export interface BracketRolePreview {
  ev: number;
  shutter: string;
  role: string;
}

export interface ExposureRecommendation {
  status: "ok" | "overexposed" | "bright" | "underexposed";
  mode?: "single" | "hdr";
  worst_channel: string;
  measured_shutter?: string;
  exif_shutter?: string | null;
  exif_exposure_sec?: number | null;
  exif_iso?: number | null;
  current_shutter: string;
  single_safe_shutter?: string | null;
  recommended_shutter: string;
  delta_ev: number;
  hdr_boost_ev?: number;
  brackets_preview?: BracketRolePreview[];
  message: string;
}

export interface LiveExposureInfo {
  bins: number;
  hist: { R: number[]; G: number[]; B: number[] };
  clip_pct: { R: number; G: number; B: number };
  p99: { R: number; G: number; B: number };
  p50: { R: number; G: number; B: number };
  max_clip_pct: number;
  level: "clip" | "bright" | "ok" | "dark";
  ev_hint: number;
  bracket_count?: number;
  bracket_step_ev?: number;
  advice: string;
}

export interface RawStats {
  width?: number;
  height?: number;
  measured_shutter?: string;
  channels?: Record<string, RawChannelStat>;
  near_threshold?: number;
  exposure_advice?: string;
  recommendation?: ExposureRecommendation;
  perfs?: PerfsInfo | null;
}

export interface JpegQA {
  file?: string;
  error?: string;
  size?: [number, number];
  focus?: number[];
  perfs?: PerfsInfo | null;
  match?: MatchInfo | null;
  view_delta_mm?: [number, number] | null;
  preview_difference_mm?: number;
}

export interface GapInfo {
  x: number;
  y: number;
  w: number;
  h: number;
  cx: number;
  cy: number;
  aim: [number, number];
  area_mm2: number;
  region: string;
}

export interface CoverageInfo {
  target_w: number;
  target_h: number;
  film_x: number;
  film_y: number;
  film_w: number;
  film_h: number;
  fov_w: number;
  fov_h: number;
  coverage_pct: number;
  complete: boolean;
  gaps: GapInfo[];
  next_aim: [number, number] | null;
  next_region: string | null;
}

export interface BracketRecord {
  target_ev: number;
  actual_ev: number;
  shutter: string;
  seconds: number;
  suffix: string;
  file: string;
  jpeg?: string | null;
}

export interface ShotRecord {
  file: string;
  pos: [number, number];
  target: [number, number] | null;
  method: string;
  after: string;
  rotation: number;
  scale: number;
  jpeg?: JpegQA | null;
  thumb?: string;
  brackets?: BracketRecord[];
}

export interface GradeAdjustments {
  exposure_ev: number;
  warmth: number;
  tint: number;
}

export interface LivePreview extends GradeAdjustments {
  preview_path: string;
  auto_crop: boolean;
}

export interface EnginePacket {
  mode: "idle" | "demo" | "usb";
  scan_mode?: "free" | "grid";
  state: string;
  plan: PlanInfo;
  coverage?: CoverageInfo | null;
  pitch: number;
  hold: number;
  index: number;
  history: ShotRecord[];
  auto: boolean;
  blind: boolean;
  note: string;
  last: string;
  session_id: string | null;
  session_name: string;
  where: string;
  workspace: string;
  fps: number;
  model: CameraMeta;
  cal: PerfsInfo | null;
  stats: RawStats;
  jpeg: JpegQA | null;
  joining: boolean;
  stitch_progress: string;
  bracket_count?: number;
  bracket_step_ev?: number;
  last_mosaic?: string;
  last_hdr_mosaic?: string;
  active_mosaic?: string;
  last_xdr_png?: string;
  last_xdr_avif?: string;
  last_preview?: string;
  preview_stale?: boolean;
  last_graded?: string;
  last_dmin_rgb?: number[] | null;
  darktable_preset?: string;
  scanner_profile?: string;
  flip_horizontal?: boolean;
  flat_field_active?: boolean;
  flat_field_path?: string;
  exposure_ev?: number;
  warmth?: number;
  tint?: number;
  auto_crop?: boolean;
  locked_dmin_rgb?: number[] | null;
  locked_dmin_source?: string;
  locked_dmin_capture_meta?: {
    shutter?: string;
    iso?: string;
    aperture?: string;
    captured_at?: string;
    flat_field_active?: boolean;
    flat_field_sha256?: string;
    master_path?: string;
  } | null;
  roll_lock_mode?: "off" | "dmin" | "full";
  locked_roll_recipe?: Record<string, unknown> | null;
  roll_lock_exposure?: {
    shutter?: string;
    iso?: string;
    aperture?: string;
    flat_field_active?: boolean;
    flat_field_sha256?: string;
    master_path?: string;
  } | null;
  roll_capture_guard?: boolean;
  roll_lock_warning?: string;
  neutralize_highlights?: boolean;
  spectral_prior_enabled?: boolean;
  spectral_prior_camera_id?: string;
  spectral_prior_backlight?: string;
  spectral_prior_strength?: number;
  optical_diagnostics?: OpticalDiagnostics | null;
  calibration_profile_path?: string;
  calibration_profile_sha256?: string;
  calibration_profile_summary?: {
    source?: string;
    profile_sha256?: string;
    model?: string;
    loocv_mean_de00?: number | null;
    metadata?: { film_stock?: string; camera_model?: string };
  } | null;
  calibration_profile_warning?: string;
  calibration_dmin_status?: CalibrationDminStatus | null;
  auto_grade_darktable?: boolean;
  auto_open_darktable?: boolean;
  defer_raw?: boolean;
  pending_raw_count?: number;
  tolerance_preset?: string;
  thresholds: Record<string, number>;
  frame_seq?: number;
  busy?: boolean;
  error?: boolean;
  size?: [number, number];
  focus?: number[];
  live_exposure?: LiveExposureInfo | null;
  match?: MatchInfo | null;
  delta?: [number, number] | null;
  current_pos?: [number, number] | null;
  overlap_pct?: number;
  novel_pct?: number;
  angle?: number;
  scale?: number;
  held?: number;
  near?: boolean;
  ready?: boolean;
  reason?: string;
}

export interface SessionSummary {
  id: string;
  name: string;
  path: string;
  mode: "demo" | "usb";
  scan_mode?: "free" | "grid";
  bracket_count?: number;
  fmt: string;
  width_mm: number;
  nx: number;
  ny: number;
  total: number;
  captured: number;
  status: "in_progress" | "review_needed" | "completed" | "stitched" | "broken";
  created_at: string;
  updated_at: number;
  has_mosaic: boolean;
  has_raw: boolean;
  resumable: boolean;
  warnings: string[];
  pending_raw_count?: number;
}

export interface CameraDevice {
  model: string;
  port: string;
  certified: boolean;
}

export interface ConflictProcess {
  pid: number;
  name: string;
  matched: string;
}

export interface ProbeReport {
  ok: boolean;
  error?: string;
  model?: string;
  certified?: boolean;
  libgphoto2?: string;
  python_gphoto2?: string;
  writable?: string[];
  fields?: Record<string, CameraField>;
  detected_devices?: CameraDevice[];
  preview?: {
    width: number;
    height: number;
    first_frame_ms: number;
    fps: number;
  };
}

export interface DarktableStatus {
  installed: boolean;
  gui: string | null;
  cli: string | null;
  install_hint: string;
}

export interface FilmStockPreset {
  id: string;
  brand?: "auto" | "fuji" | "kodak" | "cine" | "bw";
  label: string;
  short_label: string;
  subtitle?: string;
  description: string;
  is_bw: boolean;
}

export interface ScannerProfile {
  id: string;
  label: string;
  short_label: string;
  subtitle: string;
  description: string;
}

export interface OpticalDiagnostics {
  matched_camera_id: string;
  camera_label?: string;
  backlight_id: string;
  backlight_label?: string;
  base_rgb_ratio?: number[];
  blue_vs_red_ev?: number | null;
  blue_vs_max_channel_ev?: number | null;
  base_blue_transmission_loss_ev?: number | null;
  blue_loss_ev?: number | null;
  advice?: string;
}

export interface CalibrationDminStatus {
  calibration_dmin: number[];
  current_roll_dmin: number[] | null;
  effective_dmin: number[];
  dmin_policy:
    | "calibration_default"
    | "linear_gain_normalized"
    | "calibration_dmin_preserved_mismatch_warning";
  linear_gain_factor: number;
  channel_ratio_spread: number;
  warning: string;
}

export interface CameraSsfMeta {
  id: string;
  manufacturer: string;
  model: string;
  document_creator: string;
  license: string;
}

export interface IlluminantMeta {
  id: string;
  label: string;
}

export interface ColorCheckerRefMeta {
  id: string;
  label: string;
  illuminant: string;
  source: string;
  license: string;
}

export interface ColorPriorsInfo {
  cameras: CameraSsfMeta[];
  illuminants: IlluminantMeta[];
  colorchecker_references: ColorCheckerRefMeta[];
  matched_camera_id: string;
  backlight_id: string;
  spectral_prior_enabled: boolean;
  spectral_prior_camera_id: string;
  spectral_prior_strength: number;
  diagnostics: OpticalDiagnostics | null;
}

export interface ChartFitMetrics {
  mean_de00: number;
  median_de00: number;
  p95_de00: number;
  max_de00: number;
  neutral_mean_de00: number;
  skin_mean_de00: number;
  out_of_gamut_patches?: number;
  exposure_ev_offset?: number;
  ev_normalized?: {
    mean_de00: number;
    median_de00: number;
    p95_de00: number;
    max_de00: number;
    neutral_mean_de00: number;
    skin_mean_de00: number;
  };
}

export interface ChartFitResponse {
  ok: boolean;
  calibration_file: string;
  profile_sha256: string;
  report_file: string;
  model: string;
  ridge: number;
  loocv_mean_de00: number | null;
  dmin: number[];
  train_metrics: ChartFitMetrics;
  validation_metrics?: ChartFitMetrics | null;
  activated?: boolean;
}

export interface EngineConnection {
  host: string;
  port: number;
  token: string;
  workspace: string;
}
