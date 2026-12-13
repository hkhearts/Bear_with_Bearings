import React, { useMemo } from 'react';
import { AnalogHealthGauge } from '../../components/instruments/AnalogHealthGauge';
import { SevenSegmentRul } from '../../components/instruments/SevenSegmentRul';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import { LabChart } from '../../components/charts/LabChart';
import { AlertMonitor } from '../../components/alerts/AlertMonitor';
import type { AlertEvent, HistoryPoint, SessionSummary, SnapshotPayload, SystemStatus } from '../../types/lab';

interface OverviewPageProps {
  systemStatus: SystemStatus | null;
  session: SessionSummary | null;
  snapshot: SnapshotPayload | null;
  history: HistoryPoint[];
  alerts: AlertEvent[];
  visualCountdownSeconds: number | null;
  onNavigateExperiment: () => void;
  onNavigateSimulator: () => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  systemStatus,
  session,
  snapshot,
  history,
  alerts,
  visualCountdownSeconds,
  onNavigateExperiment,
  onNavigateSimulator,
}) => {
  const inf = snapshot?.inference;
  const thresholds = systemStatus?.thresholds ?? null;
  const condition = snapshot?.machine_condition ?? 'IDLE';

  const conditionColor =
    condition === 'CRITICAL' || condition === 'END OF LIFE'
      ? 'text-[#D65C52] border-[#D65C52] bg-[#461A16]'
      : condition === 'WARNING'
        ? 'text-[#F0B94B] border-[#E49B47] bg-[#3E2B14]'
        : 'text-[#A4D69B] border-[#6E9E66] bg-[#1A2E20]';

  const healthOption = useMemo(() => {
    const xs = history.map((p) => p.snapshot_index);
    return {
      backgroundColor: 'transparent',
      grid: { top: 22, right: 16, bottom: 26, left: 42 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: xs,
        axisLabel: { color: '#909B8C', fontSize: 10 },
        axisLine: { lineStyle: { color: '#53604E' } },
      },
      yAxis: {
        type: 'value' as const,
        min: 0,
        max: 100,
        axisLabel: { color: '#909B8C', fontSize: 10 },
        splitLine: { lineStyle: { color: '#2B352E' } },
      },
      series: [
        {
          name: 'Health Index',
          type: 'line' as const,
          data: history.map((p) => p.health_index),
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 2 },
        },
      ],
    };
  }, [history]);

  const rmsKurtOption = useMemo(() => {
    const xs = history.map((p) => p.snapshot_index);
    return {
      backgroundColor: 'transparent',
      grid: { top: 24, right: 44, bottom: 26, left: 46 },
      tooltip: { trigger: 'axis' as const },
      legend: {
        data: ['RMS (g)', 'Kurtosis'],
        textStyle: { color: '#D8D2BE', fontSize: 10 },
        top: 0,
      },
      xAxis: {
        type: 'category' as const,
        data: xs,
        axisLabel: { color: '#909B8C', fontSize: 10 },
        axisLine: { lineStyle: { color: '#53604E' } },
      },
      yAxis: [
        {
          type: 'value' as const,
          name: 'g',
          nameTextStyle: { color: '#909B8C', fontSize: 10 },
          axisLabel: { color: '#F0B94B', fontSize: 10 },
          splitLine: { lineStyle: { color: '#2B352E' } },
        },
        {
          type: 'value' as const,
          name: 'Kurt',
          nameTextStyle: { color: '#909B8C', fontSize: 10 },
          axisLabel: { color: '#B89B62', fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'RMS (g)',
          type: 'line' as const,
          yAxisIndex: 0,
          data: history.map((p) => p.rms),
          showSymbol: false,
          lineStyle: { color: '#F0B94B', width: 1.8 },
        },
        {
          name: 'Kurtosis',
          type: 'line' as const,
          yAxisIndex: 1,
          data: history.map((p) => p.kurtosis),
          showSymbol: false,
          lineStyle: { color: '#B89B62', width: 1.5 },
        },
      ],
    };
  }, [history]);

  return (
    <div className="space-y-4">
      {/* Top Laboratory Banner & Experimental Status Strip */}
      <InstrumentPanel
        title="BEARING TEST FACILITY"
        subtitle="NASA IMS RUN-TO-FAILURE EXPERIMENT"
        rightBadge={
          <div className="flex gap-2">
            <button
              type="button"
              onClick={onNavigateExperiment}
              className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1 text-[11px] text-[#D8D2BE] hover:border-[#B89B62]"
            >
              CONFIGURE EXPERIMENT
            </button>
            <button
              type="button"
              onClick={onNavigateSimulator}
              className="font-mono-tech rounded-[2px] border border-[#B89B62] bg-[#2D2619] px-2.5 py-1 text-[11px] text-[#F0B94B] hover:bg-[#3E3422]"
            >
              OPEN LIVE SIMULATOR
            </button>
          </div>
        }
      >
        <div className="recessed-well grid grid-cols-2 gap-x-4 gap-y-2 p-3 font-mono-tech text-xs sm:grid-cols-5">
          <div>
            <div className="text-[10px] text-[#909B8C]">DATASET</div>
            <div className="text-[#D8D2BE]">NASA IMS</div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">ACTIVE SET / BEARING</div>
            <div className="text-[#F0B94B]">
              {snapshot?.readme_set_id ?? 'Set No. 2'} / {(session?.bearing_name ?? 'Bearing_1').replace('_', ' ')}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">BEARING CONDITION</div>
            <div className="text-[#A4D69B]">{condition}</div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">SAMPLING / SNAPSHOT</div>
            <div className="text-[#D8D2BE]">20 kHz / 20,480 pts</div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">NOMINAL INTERVAL</div>
            <div className="text-[#D8D2BE]">600 seconds</div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">TOTAL SNAPSHOTS</div>
            <div className="text-[#D8D2BE]">{session?.total_available_snapshots ?? 984}</div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">CURRENT INDEX</div>
            <div className="text-[#F0B94B]">#{session?.current_index ?? 0}</div>
          </div>
          <div className="col-span-2">
            <div className="text-[10px] text-[#909B8C]">ACQUISITION TIMESTAMP</div>
            <div className="text-[#D8D2BE]">
              {snapshot?.dataset_timestamp?.replace('T', ' ') ?? '--'}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-[#909B8C]">GRU WARM-UP</div>
            <div className="text-[#D8D2BE]">
              {session?.processed_count ?? 0} / {session?.warmup_required ?? 32}
            </div>
          </div>
        </div>
      </InstrumentPanel>

      {/* Four Primary Readouts */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        <InstrumentPanel title="BEARING HEALTH INDEX" subtitle="AUTOENCODER [0-100]">
          <AnalogHealthGauge
            healthIndex={inf?.health_index}
            status={condition}
          />
        </InstrumentPanel>

        <InstrumentPanel title="REMAINING USEFUL LIFE" subtitle="GRU ESTIMATE">
          <div className="flex h-full flex-col justify-between gap-2">
            <SevenSegmentRul
              rulAvailable={Boolean(inf?.rul_available)}
              predictedRulHours={inf?.predicted_rul_hours ?? null}
              visualSeconds={visualCountdownSeconds}
              warmupRemaining={session?.warmup_remaining ?? 32}
              warmupRequired={session?.warmup_required ?? 32}
              compact
            />
            <div className="recessed-well px-2.5 py-1.5 font-mono-tech text-[11px] text-[#909B8C]">
              EST. CYCLES ({session?.nominal_rpm ?? 2000} RPM):{' '}
              <span className="text-[#D8D2BE]">
                {inf?.predicted_rul_cycles != null
                  ? Math.round(inf.predicted_rul_cycles).toLocaleString()
                  : 'UNAVAILABLE'}
              </span>
            </div>
          </div>
        </InstrumentPanel>

        <InstrumentPanel title="VIBRATION SEVERITY" subtitle="RMS & EXCESS KURTOSIS">
          <div className="space-y-2.5">
            <div className="recessed-well p-3">
              <div className="font-heading text-[11px] uppercase text-[#909B8C]">
                RMS VIBRATION AMPLITUDE
              </div>
              <div className="font-mono-tech mt-0.5 text-2xl font-bold text-[#F0B94B]">
                {inf ? `${inf.rms.toFixed(4)} g` : '--'}
              </div>
              <div className="font-mono-tech mt-1 text-[10px] text-[#909B8C]">
                WARN {thresholds?.warning_rms.toFixed(4) ?? '--'} g | CRIT{' '}
                {thresholds?.critical_rms.toFixed(4) ?? '--'} g
              </div>
            </div>
            <div className="recessed-well p-3">
              <div className="font-heading text-[11px] uppercase text-[#909B8C]">
                FISHER EXCESS KURTOSIS
              </div>
              <div className="font-mono-tech mt-0.5 text-2xl font-bold text-[#D8D2BE]">
                {inf ? inf.kurtosis.toFixed(3) : '--'}
              </div>
              <div className="font-mono-tech mt-1 text-[10px] text-[#909B8C]">
                WARN {thresholds?.warning_kurtosis.toFixed(3) ?? '--'} | CRIT{' '}
                {thresholds?.critical_kurtosis.toFixed(3) ?? '--'}
              </div>
            </div>
          </div>
        </InstrumentPanel>

        <InstrumentPanel title="MACHINE CONDITION" subtitle="THRESHOLD & HYSTERESIS">
          <div className="flex flex-col justify-between gap-3">
            <div className={`rounded-[2px] border p-4 text-center ${conditionColor}`}>
              <div className="font-heading text-xs uppercase tracking-[0.2em] opacity-80">
                ACTIVE STATUS
              </div>
              <div className="font-mono-tech mt-1 text-2xl font-bold tracking-wider">
                {condition}
              </div>
            </div>
            <div className="recessed-well space-y-1 p-2.5 font-mono-tech text-[11px] text-[#909B8C]">
              <div>
                AE RECON MSE:{' '}
                <span className="text-[#D8D2BE]">
                  {inf ? inf.ae_reconstruction_error.toFixed(4) : '--'}
                </span>
              </div>
              <div>
                HYSTERESIS: <span className="text-[#D8D2BE]">{thresholds?.hysteresis_count ?? 3} snaps</span>
              </div>
              <div>
                LATENCY:{' '}
                <span className="text-[#A4D69B]">
                  {inf ? `${inf.inference_latency_ms.toFixed(1)} ms` : '--'}
                </span>
              </div>
            </div>
          </div>
        </InstrumentPanel>
      </div>

      {/* Compact Historical Curves + Recent Event Log */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <InstrumentPanel title="REPLAY HEALTH INDEX CURVE" subtitle="ACTUAL AUTOENCODER OUTPUT">
          <LabChart option={healthOption} height={220} hasData={history.length > 0} />
        </InstrumentPanel>
        <InstrumentPanel title="RMS & EXCESS KURTOSIS TREND" subtitle="CHRONOLOGICAL REPLAY">
          <LabChart option={rmsKurtOption} height={220} hasData={history.length > 0} />
        </InstrumentPanel>
      </div>

      <AlertMonitor
        alerts={alerts}
        currentStatus={condition}
        thresholds={thresholds}
      />
    </div>
  );
};
