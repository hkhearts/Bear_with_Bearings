export type NavSection =
  | 'overview'
  | 'experiment'
  | 'simulator'
  | 'vibration'
  | 'health'
  | 'rul'
  | 'history'
  | 'diagnostics';

export type SimulationState =
  | 'IDLE'
  | 'INITIALIZING'
  | 'WARMING_UP'
  | 'RUNNING'
  | 'PAUSED'
  | 'STOPPED'
  | 'COMPLETED'
  | 'ERROR'
  | 'EMERGENCY_STOP';

export interface ThresholdConfig {
  method: string;
  baseline_start_idx: number;
  baseline_end_idx: number;
  baseline_count: number;
  warning_rms: number;
  critical_rms: number;
  warning_kurtosis: number;
  critical_kurtosis: number;
  hysteresis_count: number;
}

export interface SystemStatus {
  backend_connected: boolean;
  model_bundle_loaded: boolean;
  model_bundle_load_error: string | null;
  model_bundle_load_ms: number | null;
  execution_path: string;
  inference_device: string;
  model_version: string | null;
  sequence_length: number;
  sampling_rate_hz: number;
  expected_snapshot_length: number;
  nominal_rpm: number;
  thresholds: ThresholdConfig | null;
  health_index_config: Record<string, number> | null;
  feature_schema_summary: {
    num_features: number;
    kurtosis_convention: string;
  };
  cuda_available: boolean;
  gpu_name: string | null;
  mojo_available: boolean;
  mojo_error: string | null;
  max_available: boolean;
  max_gpu_ok: boolean;
}

export interface DatasetItem {
  id: string;
  label: string;
  role: 'TRAINING_CALIBRATION' | 'UNSEEN_EVALUATION';
  fault_description: string;
  default: boolean;
  experiment_name: '2nd_test' | '1st_test';
  readme_set_id: string;
  bearing_name: string;
  channels_1based: number[];
  available: boolean;
  snapshot_count: number;
  samples_per_snapshot: number;
  sampling_rate_hz: number;
  nominal_interval_seconds: number;
  start_timestamp: string | null;
  end_timestamp: string | null;
  duration_hours: number;
}

export interface DatasetInventory {
  dataset_ok: boolean;
  selectable_experiments: DatasetItem[];
  inventoried_unused: {
    experiment_name: string;
    readme_set_id: string;
    snapshot_count: number;
    role: string;
  };
}

export interface InferenceResult {
  input_mode: 'RAW' | 'FEATURE' | 'HYBRID';
  num_snapshots_processed: number;
  rul_available: boolean;
  rul_unavailable_reason: string | null;
  predicted_rul_hours: number | null;
  predicted_rul_minutes: number | null;
  predicted_rul_cycles: number | null;
  cycles_assumption: string;
  health_index: number;
  ae_reconstruction_error: number;
  rms: number;
  kurtosis: number;
  kurtosis_convention: string;
  current_status: 'HEALTHY' | 'WARNING' | 'CRITICAL';
  threshold_mode: 'automatic' | 'manual' | 'hybrid';
  warning_thresholds: { rms: number; kurtosis: number; health_index: number };
  critical_thresholds: { rms: number; kurtosis: number; health_index: number };
  prediction_uncertainty: {
    std_hours: number | null;
    std_minutes: number | null;
    method: string;
  };
  bearing_metadata: Record<string, unknown>;
  model_version: string;
  inference_device: string;
  inference_latency_ms: number;
}

export interface VisualSignals {
  waveform: {
    time_ms: number[];
    amplitude: number[];
    original_samples: number;
    displayed_points: number;
  };
  fft_spectrum: {
    freqs_hz: number[];
    magnitudes: number[];
    backend: string;
  };
  envelope_spectrum: {
    freqs_hz: number[];
    magnitudes: number[];
    bandpass_hz: [number, number];
    backend: string;
  };
  spectral_kurtosis: {
    freqs_hz: number[];
    sk_values: number[];
    peak_freq_hz: number;
    peak_sk: number;
    optimal_band_hz: [number, number];
    backend: string;
  };
  mojo_time_stats: {
    values: Record<string, number>;
    backend: string;
  };
  signal_processing_ms: number;
}

export interface HistoryPoint {
  snapshot_index: number;
  timestamp: string;
  dataset_elapsed_hours: number;
  rms: number;
  kurtosis: number;
  abs_peak: number;
  crest_factor: number;
  ae_reconstruction_error: number;
  health_index: number;
  predicted_rul_hours: number | null;
  predicted_rul_minutes: number | null;
  predicted_rul_cycles: number | null;
  uncertainty_std_hours: number | null;
  rul_delta_hours: number | null;
  rul_available: boolean;
  status: string;
  machine_condition: string;
}

export interface AlertEvent {
  event_timestamp: string;
  recorded_at_utc: string;
  snapshot_index: number;
  rms: number;
  kurtosis: number;
  health_index: number;
  applicable_thresholds: {
    warning_rms: number;
    critical_rms: number;
    warning_kurtosis: number;
    critical_kurtosis: number;
  };
  classification: 'WARNING' | 'CRITICAL' | 'RECOVERY' | 'HEALTHY';
  trigger_reason: string;
}

export interface SnapshotPayload {
  type: string;
  session_id: string;
  experiment_id: string;
  state: SimulationState;
  experiment_name: string;
  readme_set_id: string;
  bearing_name: string;
  channels_1based: number[];
  start_index: number;
  end_index: number;
  current_index: number;
  total_available_snapshots: number;
  processed_count: number;
  warmup_required: number;
  warmup_remaining: number;
  dataset_timestamp: string;
  dataset_elapsed_seconds: number;
  simulation_elapsed_seconds: number;
  playback_speed: number;
  nominal_rpm: number;
  sampling_rate_hz: number;
  samples_per_snapshot: number;
  machine_condition: string;
  last_rul_prediction_time: string | null;
  rul_delta_hours: number | null;
  inference: InferenceResult;
  extracted_features: Record<string, number>;
  signals: VisualSignals | null;
  latest_point: HistoryPoint;
  alerts_count: number;
  recent_alerts: AlertEvent[];
}

export interface SessionSummary {
  session_id: string;
  experiment_id: string;
  state: SimulationState;
  experiment_name: string;
  bearing_name: string;
  channels_1based: number[];
  start_index: number;
  end_index: number;
  current_index: number;
  total_available_snapshots: number;
  playback_speed: number;
  nominal_rpm: number;
  threshold_mode: 'automatic' | 'manual' | 'hybrid';
  auto_replay: boolean;
  simulation_elapsed_seconds: number;
  processed_count: number;
  warmup_required: number;
  warmup_remaining: number;
  error_message: string | null;
  latest_snapshot: SnapshotPayload | null;
  history: HistoryPoint[];
  alerts: AlertEvent[];
}

export interface ControlDisplaySettings {
  displayGain: number;
  signalScale: number;
  freqMaxHz: number;
  vibSensitivity: number;
  alertSensitivity: number;
  autoScale: boolean;
  showThresholds: boolean;
  showGrid: boolean;
  showFreqSpectrum: boolean;
  showAdvancedFeatures: boolean;
  soundAlerts: boolean;
  livePrediction: boolean;
  samplingFrequencyDisplay: number;
}
