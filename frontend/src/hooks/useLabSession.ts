import { useCallback, useEffect, useRef, useState } from 'react';
import { createSimulationSocket, labApi } from '../services/api';
import type {
  AlertEvent,
  ControlDisplaySettings,
  DatasetInventory,
  HistoryPoint,
  SessionSummary,
  SnapshotPayload,
  SystemStatus,
} from '../types/lab';

export const DEFAULT_CONTROLS: ControlDisplaySettings = {
  displayGain: 1.0,
  signalScale: 1.0,
  freqMaxHz: 10000,
  vibSensitivity: 1.0,
  alertSensitivity: 1.0,
  autoScale: true,
  showThresholds: true,
  showGrid: true,
  showFreqSpectrum: true,
  showAdvancedFeatures: false,
  soundAlerts: false,
  livePrediction: true,
  samplingFrequencyDisplay: 20000,
};

function playAlertBeep(level: 'WARNING' | 'CRITICAL') {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = level === 'CRITICAL' ? 880 : 620;
    gain.gain.setValueAtTime(0.05, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.16);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.17);
  } catch {
    // ignore browser audio restriction
  }
}

export function useLabSession() {
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [inventory, setInventory] = useState<DatasetInventory | null>(null);
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [latestSnapshot, setLatestSnapshot] = useState<SnapshotPayload | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [alerts, setAlerts] = useState<AlertEvent[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [controls, setControls] = useState<ControlDisplaySettings>(DEFAULT_CONTROLS);

  // Separate visual countdown state (interpolates cleanly between valid GRU predictions)
  const [visualCountdownActive, setVisualCountdownActive] = useState(true);
  const [visualCountdownSeconds, setVisualCountdownSeconds] = useState<number | null>(null);
  const lastRulAnchorRef = useRef<{ baseSeconds: number; wallMs: number } | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const [wsReconnectTick, setWsReconnectTick] = useState(0);
  const httpStepBusyRef = useRef(false);
  const soundEnabledRef = useRef(controls.soundAlerts);
  soundEnabledRef.current = controls.soundAlerts;

  const applySessionSummary = useCallback((summary: SessionSummary) => {
    setSession(summary);
    setHistory(summary.history ?? []);
    setAlerts(summary.alerts ?? []);
    if (summary.latest_snapshot) {
      setLatestSnapshot(summary.latest_snapshot);
      const rulH = summary.latest_snapshot.inference.predicted_rul_hours;
      if (summary.latest_snapshot.inference.rul_available && rulH !== null) {
        lastRulAnchorRef.current = { baseSeconds: rulH * 3600, wallMs: Date.now() };
        setVisualCountdownSeconds(rulH * 3600);
      } else {
        lastRulAnchorRef.current = null;
        setVisualCountdownSeconds(null);
      }
    }
  }, []);

  // Initial load: fetch status, datasets, and attach or initialize default Set 2 Bearing 1 session
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        setLoading(true);
        const [st, inv, active] = await Promise.all([
          labApi.getStatus(),
          labApi.getDatasets(),
          labApi.getActiveExperiment(),
        ]);
        if (cancelled) return;
        setSystemStatus(st);
        setInventory(inv);
        if (active.active && active.session) {
          applySessionSummary(active.session);
        } else if (inv.dataset_ok) {
          const created = await labApi.initExperiment({
            experiment_name: '2nd_test',
            bearing_name: 'Bearing_1',
            start_index: 0,
            playback_speed: 2.0,
            nominal_rpm: st.nominal_rpm || 2000,
            threshold_mode: 'automatic',
          });
          if (!cancelled) applySessionSummary(created);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to connect to BEARING LAB backend.');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [applySessionSummary]);

  // WebSocket lifecycle tied to session_id (with clean auto-reconnect on proxy/container drops)
  useEffect(() => {
    if (!session?.session_id) return;
    let disposed = false;
    let reconnectTimer: number | null = null;
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    const ws = createSimulationSocket(
      session.session_id,
      (msg) => {
        if (msg.type === 'initial_sync' && msg.session) {
          applySessionSummary(msg.session as SessionSummary);
          return;
        }
        if (msg.type === 'snapshot_update') {
          const snap = msg as unknown as SnapshotPayload;
          setLatestSnapshot(snap);
          setSession((prev) =>
            prev
              ? {
                  ...prev,
                  state: snap.state,
                  current_index: snap.current_index,
                  processed_count: snap.processed_count,
                  warmup_remaining: snap.warmup_remaining,
                  playback_speed: snap.playback_speed,
                  nominal_rpm: snap.nominal_rpm,
                  simulation_elapsed_seconds: snap.simulation_elapsed_seconds,
                  latest_snapshot: snap,
                }
              : prev
          );
          if (snap.latest_point) {
            setHistory((prev) => {
              // On reset or seek backward, replace cleanly; otherwise append bounded buffer
              if (prev.length > 0 && snap.latest_point.snapshot_index <= prev[prev.length - 1].snapshot_index) {
                const idx = prev.findIndex((p) => p.snapshot_index >= snap.latest_point.snapshot_index);
                const head = idx >= 0 ? prev.slice(0, idx) : prev;
                return [...head, snap.latest_point].slice(-1200);
              }
              return [...prev, snap.latest_point].slice(-1200);
            });
          }
          if (snap.recent_alerts) {
            setAlerts((prev) => {
              const incoming = snap.recent_alerts;
              if (
                soundEnabledRef.current &&
                incoming.length > 0 &&
                (prev.length === 0 || incoming[0].snapshot_index !== prev[0].snapshot_index) &&
                (incoming[0].classification === 'WARNING' || incoming[0].classification === 'CRITICAL')
              ) {
                playAlertBeep(incoming[0].classification);
              }
              return incoming;
            });
          }
          if (snap.inference.rul_available && snap.inference.predicted_rul_hours !== null) {
            const secs = snap.inference.predicted_rul_hours * 3600;
            lastRulAnchorRef.current = { baseSeconds: secs, wallMs: Date.now() };
            setVisualCountdownSeconds(secs);
          } else {
            lastRulAnchorRef.current = null;
            setVisualCountdownSeconds(null);
          }
        } else if (msg.type === 'error' && msg.error) {
          setError(String(msg.error));
        }
      },
      (connected) => {
        setWsConnected(connected);
        if (!connected && !disposed) {
          reconnectTimer = window.setTimeout(() => {
            if (!disposed) setWsReconnectTick((t) => t + 1);
          }, 1500);
        }
      }
    );
    wsRef.current = ws;
    return () => {
      disposed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      ws.close();
      if (wsRef.current === ws) wsRef.current = null;
    };
  }, [session?.session_id, wsReconnectTick, applySessionSummary]);

  // Resilient HTTP step/state fallback when WebSocket is disconnected during active replay
  useEffect(() => {
    const isRunning = session?.state === 'RUNNING' || session?.state === 'WARMING_UP';
    if (!session?.session_id || wsConnected || !isRunning) return;
    const intervalMs = Math.max(250, Math.round(1000 / Math.max(session.playback_speed || 1, 0.25)));
    const id = window.setInterval(async () => {
      if (httpStepBusyRef.current) return;
      httpStepBusyRef.current = true;
      try {
        const updated = await labApi.getExperimentState(session.session_id);
        applySessionSummary(updated);
      } catch {
        // ignore transient poll errors while WS reconnects
      } finally {
        httpStepBusyRef.current = false;
      }
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [session?.session_id, session?.state, session?.playback_speed, wsConnected, applySessionSummary]);

  // Independent visual countdown timer (strictly interpolates from latest GRU prediction when active)
  useEffect(() => {
    const id = window.setInterval(() => {
      if (!visualCountdownActive || !lastRulAnchorRef.current) return;
      const isRunning = session?.state === 'RUNNING';
      if (!isRunning) return;
      const elapsedWallSec = (Date.now() - lastRulAnchorRef.current.wallMs) / 1000;
      const speed = session?.playback_speed ?? 1;
      // Display smooth interpolated tick scaled gently so countdown stays tied to GRU updates
      const next = Math.max(0, lastRulAnchorRef.current.baseSeconds - elapsedWallSec * speed);
      setVisualCountdownSeconds(next);
    }, 250);
    return () => window.clearInterval(id);
  }, [visualCountdownActive, session?.state, session?.playback_speed]);

  const initNewExperiment = useCallback(
    async (params: Parameters<typeof labApi.initExperiment>[0]) => {
      setError(null);
      const created = await labApi.initExperiment(params);
      applySessionSummary(created);
      return created;
    },
    [applySessionSummary]
  );

  const sendControl = useCallback(
    async (
      payload: Parameters<typeof labApi.controlExperiment>[1]
    ) => {
      if (!session?.session_id) return null;
      setError(null);
      try {
        const updated = await labApi.controlExperiment(session.session_id, payload);
        applySessionSummary(updated);
        return updated;
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Control command failed';
        // Transparent stateless recovery if cloud container recycled session memory
        if (/not found|404/i.test(msg)) {
          try {
            const recreated = await labApi.initExperiment({
              experiment_name: session.experiment_name as '2nd_test' | '1st_test',
              bearing_name: session.bearing_name,
              start_index: session.start_index,
              end_index: session.end_index,
              playback_speed: session.playback_speed,
              nominal_rpm: session.nominal_rpm,
              threshold_mode: session.threshold_mode,
              auto_replay: session.auto_replay,
            });
            if (session.current_index > session.start_index && payload.action !== 'reset' && payload.action !== 'seek') {
              await labApi.controlExperiment(recreated.session_id, {
                action: 'seek',
                seek_index: session.current_index,
              });
            }
            const retried = await labApi.controlExperiment(recreated.session_id, payload);
            applySessionSummary(retried);
            return retried;
          } catch (recoveryErr) {
            setError(recoveryErr instanceof Error ? recoveryErr.message : msg);
            return null;
          }
        }
        setError(msg);
        return null;
      }
    },
    [session, applySessionSummary]
  );

  const updateControlSettings = useCallback((patch: Partial<ControlDisplaySettings>) => {
    setControls((prev) => ({ ...prev, ...patch }));
  }, []);

  const calibrateDisplay = useCallback(() => {
    setControls((prev) => ({
      ...prev,
      displayGain: 1.0,
      signalScale: 1.0,
      freqMaxHz: 10000,
      vibSensitivity: 1.0,
      autoScale: true,
    }));
  }, []);

  const resetVisualCountdown = useCallback(() => {
    const rulH = latestSnapshot?.inference.predicted_rul_hours;
    if (latestSnapshot?.inference.rul_available && rulH !== null && rulH !== undefined) {
      lastRulAnchorRef.current = { baseSeconds: rulH * 3600, wallMs: Date.now() };
      setVisualCountdownSeconds(rulH * 3600);
    } else {
      lastRulAnchorRef.current = null;
      setVisualCountdownSeconds(null);
    }
  }, [latestSnapshot]);

  return {
    systemStatus,
    inventory,
    session,
    latestSnapshot,
    history,
    alerts,
    wsConnected,
    loading,
    error,
    setError,
    controls,
    updateControlSettings,
    calibrateDisplay,
    initNewExperiment,
    sendControl,
    visualCountdownActive,
    setVisualCountdownActive,
    visualCountdownSeconds,
    resetVisualCountdown,
  };
}
