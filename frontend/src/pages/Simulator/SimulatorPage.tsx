import React, { useMemo } from 'react';
import { AlertMonitor } from '../../components/alerts/AlertMonitor';
import { LabChart } from '../../components/charts/LabChart';
import { PhysicalControlConsole } from '../../components/controls/PhysicalControlConsole';
import { AnalogHealthGauge } from '../../components/instruments/AnalogHealthGauge';
import { SevenSegmentRul } from '../../components/instruments/SevenSegmentRul';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import { BearingTestRig } from '../../components/machine/BearingTestRig';
import type {
  AlertEvent,
  ControlDisplaySettings,
  SessionSummary,
  SnapshotPayload,
  SystemStatus,
} from '../../types/lab';

interface SimulatorPageProps {
  systemStatus: SystemStatus | null;
  session: SessionSummary | null;
  snapshot: SnapshotPayload | null;
  alerts: AlertEvent[];
  controls: ControlDisplaySettings;
  visualCountdownSeconds: number | null;
  onUpdateControls: (patch: Partial<ControlDisplaySettings>) => void;
  onCalibrateDisplay: () => void;
  onControlAction: (payload: {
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
    auto_replay?: boolean;
  }) => void;
}

export const SimulatorPage: React.FC<SimulatorPageProps> = ({
  systemStatus,
  session,
  snapshot,
  alerts,
  controls,
  visualCountdownSeconds,
  onUpdateControls,
  onCalibrateDisplay,
  onControlAction,
}) => {
  const inf = snapshot?.inference;
  const wf = snapshot?.signals?.waveform;

  const oscOption = useMemo(() => {
    const times = wf?.time_ms ?? [];
    const amps = (wf?.amplitude ?? []).map((v) => v * controls.displayGain);
    const yBound = controls.autoScale ? undefined : controls.signalScale;
    return {
      backgroundColor: 'transparent',
      animation: false,
      grid: { top: 20, right: 16, bottom: 28, left: 48 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: times,
        name: 'ms',
        nameTextStyle: { color: '#909B8C', fontSize: 10 },
        axisLabel: { color: '#909B8C', fontSize: 10 },
        axisLine: { lineStyle: { color: '#53604E' } },
      },
      yAxis: {
        type: 'value' as const,
        name: 'g',
        min: yBound !== undefined ? -yBound : undefined,
        max: yBound !== undefined ? yBound : undefined,
        axisLabel: { color: '#A4D69B', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Vibration (g)',
          type: 'line' as const,
          data: amps,
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 1.2 },
        },
      ],
    };
  }, [wf, controls.displayGain, controls.autoScale, controls.signalScale, controls.showGrid]);

  return (
    <div className="space-y-4">
      {/* Central Apparatus + Live Gauges */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="xl:col-span-8">
          <InstrumentPanel
            title="BEARING CONDITION MONITOR & TEST RIG"
            subtitle={`SNAP #${snapshot?.current_index ?? 0} | ${snapshot?.dataset_timestamp?.replace('T', ' ') ?? '--'}`}
          >
            <BearingTestRig
              state={session?.state ?? 'IDLE'}
              snapshot={snapshot}
              systemStatus={systemStatus}
              vibSensitivity={controls.vibSensitivity}
              onEmergencyStop={() => onControlAction({ action: 'emergency_stop' })}
            />
          </InstrumentPanel>
        </div>

        <div className="space-y-4 xl:col-span-4">
          <InstrumentPanel title="LIVE TELEMETRY READOUTS" subtitle="INFERENCE ENGINE">
            <div className="space-y-3">
              <AnalogHealthGauge
                healthIndex={inf?.health_index}
                status={snapshot?.machine_condition ?? 'HEALTHY'}
              />
              <SevenSegmentRul
                rulAvailable={Boolean(inf?.rul_available)}
                predictedRulHours={inf?.predicted_rul_hours ?? null}
                visualSeconds={visualCountdownSeconds}
                warmupRemaining={session?.warmup_remaining ?? 32}
                warmupRequired={session?.warmup_required ?? 32}
                compact
              />
              <div className="recessed-well grid grid-cols-2 gap-2 p-2.5 font-mono-tech text-xs">
                <div>
                  <span className="text-[10px] text-[#909B8C]">RMS</span>
                  <div className="text-[#F0B94B]">{inf ? `${inf.rms.toFixed(4)} g` : '--'}</div>
                </div>
                <div>
                  <span className="text-[10px] text-[#909B8C]">KURTOSIS</span>
                  <div className="text-[#D8D2BE]">{inf ? inf.kurtosis.toFixed(3) : '--'}</div>
                </div>
                <div>
                  <span className="text-[10px] text-[#909B8C]">DATASET TIME</span>
                  <div className="text-[#D8D2BE]">
                    {snapshot ? `${(snapshot.dataset_elapsed_seconds / 3600).toFixed(2)} h` : '0.00 h'}
                  </div>
                </div>
                <div>
                  <span className="text-[10px] text-[#909B8C]">SIM TIME</span>
                  <div className="text-[#A4D69B]">
                    {snapshot ? `${snapshot.simulation_elapsed_seconds.toFixed(1)} s` : '0.0 s'}
                  </div>
                </div>
              </div>
            </div>
          </InstrumentPanel>
        </div>
      </div>

      {/* Live Vibration Oscilloscope */}
      <InstrumentPanel
        title="LIVE VIBRATION OSCILLOSCOPE"
        subtitle={`20,480 RAW SAMPLES (${wf?.displayed_points ?? 0} DISPLAY POINTS) | GAIN ${controls.displayGain.toFixed(1)}×`}
        rightBadge={
          <span className="font-mono-tech text-[10px] text-[#A4D69B]">
            MOJO BACKEND: {snapshot?.signals?.mojo_time_stats.backend ?? 'standby'}
          </span>
        }
      >
        <LabChart option={oscOption} height={220} hasData={Boolean(wf && wf.time_ms.length > 0)} />
      </InstrumentPanel>

      {/* Physical Control Console */}
      <PhysicalControlConsole
        session={session}
        controls={controls}
        onUpdateControls={onUpdateControls}
        onCalibrateDisplay={onCalibrateDisplay}
        onControlAction={onControlAction}
      />

      <AlertMonitor
        alerts={alerts}
        currentStatus={snapshot?.machine_condition ?? 'HEALTHY'}
        thresholds={systemStatus?.thresholds ?? null}
      />
    </div>
  );
};
