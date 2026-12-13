import type {
  DatasetInventory,
  SessionSummary,
  SystemStatus,
} from '../types/lab';

const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '');
const WS_BASE = (import.meta.env.VITE_WS_BASE || '').replace(/\/$/, '');

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(apiUrl(url), options);
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // keep HTTP status text
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const labApi = {
  getStatus: () => requestJson<SystemStatus>('/api/status'),
  getDiagnostics: () => requestJson<Record<string, unknown>>('/api/diagnostics'),
  getDatasets: () => requestJson<DatasetInventory>('/api/datasets'),
  getDatasetPreview: (experimentName: string) =>
    requestJson<Record<string, unknown>>(`/api/datasets/${experimentName}/preview`),
  getActiveExperiment: () =>
    requestJson<{ active: boolean; session: SessionSummary | null }>('/api/experiments/active'),

  initExperiment: (payload: {
    experiment_name: '2nd_test' | '1st_test';
    bearing_name: string;
    channel_selection?: 'auto' | 'ch0' | 'ch1';
    start_index?: number;
    end_index?: number | null;
    playback_speed?: number;
    nominal_rpm?: number;
    threshold_mode?: 'automatic' | 'manual' | 'hybrid';
    manual_thresholds?: Record<string, number> | null;
    auto_replay?: boolean;
  }) =>
    requestJson<SessionSummary>('/api/experiments/init', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  controlExperiment: (
    sessionId: string,
    payload: {
      action:
        | 'start'
        | 'pause'
        | 'resume'
        | 'stop'
        | 'reset'
        | 'next'
        | 'prev'
        | 'seek'
        | 'set_speed'
        | 'set_params'
        | 'emergency_stop';
      seek_index?: number;
      playback_speed?: number;
      nominal_rpm?: number;
      threshold_mode?: 'automatic' | 'manual' | 'hybrid';
      manual_thresholds?: Record<string, number> | null;
      auto_replay?: boolean;
    }
  ) =>
    requestJson<SessionSummary>(`/api/experiments/${sessionId}/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getExperimentState: (sessionId: string) =>
    requestJson<SessionSummary>(`/api/experiments/${sessionId}/state`),

  listHistory: () =>
    requestJson<{ experiments: Record<string, unknown>[] }>('/api/history'),

  saveExperiment: (sessionId: string, notes = '') =>
    requestJson<Record<string, unknown>>('/api/history/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, notes }),
    }),

  getSavedExperiment: (experimentId: string) =>
    requestJson<Record<string, unknown>>(`/api/history/${experimentId}`),

  previewCsv: (file: File, samplingRate: number, channelIndex?: number | null) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('sampling_rate', String(samplingRate));
    if (channelIndex !== null && channelIndex !== undefined) {
      fd.append('channel_index', String(channelIndex));
    }
    return requestJson<Record<string, unknown>>('/api/inference/csv/preview', {
      method: 'POST',
      body: fd,
    });
  },

  runCsvInference: (
    file: File,
    params: {
      samplingRate: number;
      channelIndex?: number | null;
      bearingId: string;
      nominalRpm: number;
      thresholdMode: string;
    }
  ) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('sampling_rate', String(params.samplingRate));
    if (params.channelIndex !== null && params.channelIndex !== undefined) {
      fd.append('channel_index', String(params.channelIndex));
    }
    fd.append('bearing_id', params.bearingId);
    fd.append('nominal_rpm', String(params.nominalRpm));
    fd.append('threshold_mode', params.thresholdMode);
    return requestJson<Record<string, unknown>>('/api/inference/csv/run', {
      method: 'POST',
      body: fd,
    });
  },

  runSyntheticStress: (payload: {
    experiment_name: '2nd_test' | '1st_test';
    bearing_name: string;
    snapshot_index: number;
    amplitude_multiplier: number;
    impulse_amplitude: number;
    noise_std: number;
    nominal_rpm: number;
    threshold_mode: 'automatic' | 'manual' | 'hybrid';
  }) =>
    requestJson<Record<string, unknown>>('/api/inference/whatif/synthetic-stress', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};

export function createSimulationSocket(
  sessionId: string,
  onMessage: (msg: Record<string, unknown>) => void,
  onStatusChange: (connected: boolean) => void
): WebSocket {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const derivedWsBase =
    WS_BASE ||
    (API_BASE
      ? API_BASE.replace(/^https:/, 'wss:').replace(/^http:/, 'ws:')
      : `${protocol}//${window.location.host}`);
  const wsUrl = `${derivedWsBase}/ws/simulation/${sessionId}`;
  const ws = new WebSocket(wsUrl);
  ws.onopen = () => onStatusChange(true);
  ws.onclose = () => onStatusChange(false);
  ws.onerror = () => onStatusChange(false);
  ws.onmessage = (evt) => {
    try {
      onMessage(JSON.parse(evt.data));
    } catch {
      // ignore malformed frame
    }
  };
  return ws;
}
