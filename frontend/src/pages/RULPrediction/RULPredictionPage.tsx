import React, { useMemo } from 'react';
import { LabChart } from '../../components/charts/LabChart';
import { SevenSegmentRul } from '../../components/instruments/SevenSegmentRul';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import type { HistoryPoint, SessionSummary, SnapshotPayload } from '../../types/lab';

interface RULPredictionPageProps {
  session: SessionSummary | null;
  snapshot: SnapshotPayload | null;
  history: HistoryPoint[];
  visualCountdownActive: boolean;
  visualCountdownSeconds: number | null;
  onToggleCountdown: (active: boolean) => void;
  onResetCountdown: () => void;
}

export const RULPredictionPage: React.FC<RULPredictionPageProps> = ({
  session,
  snapshot,
  history,
  visualCountdownActive,
  visualCountdownSeconds,
  onToggleCountdown,
  onResetCountdown,
}) => {
  const inf = snapshot?.inference;
  const rulPoints = useMemo(() => history.filter((h) => h.rul_available && h.predicted_rul_hours !== null), [history]);

  const rulChartOption = useMemo(() => {
    const xs = rulPoints.map((p) => p.snapshot_index);
    return {
      backgroundColor: 'transparent',
      grid: { top: 26, right: 20, bottom: 28, left: 52 },
      tooltip: { trigger: 'axis' as const },
      legend: {
        data: ['Predicted RUL (h)', 'Upper +1σ (h)', 'Lower -1σ (h)'],
        textStyle: { color: '#D8D2BE', fontSize: 10 },
        top: 0,
      },
      xAxis: {
        type: 'category' as const,
        data: xs,
        name: 'Snapshot',
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        min: 0,
        name: 'RUL (hours)',
        axisLabel: { color: '#F0B94B', fontSize: 10 },
        splitLine: { lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Predicted RUL (h)',
          type: 'line' as const,
          data: rulPoints.map((p) => p.predicted_rul_hours),
          showSymbol: true,
          symbolSize: 4,
          lineStyle: { color: '#F0B94B', width: 2.2 },
          itemStyle: { color: '#F0B94B' },
        },
        {
          name: 'Upper +1σ (h)',
          type: 'line' as const,
          data: rulPoints.map((p) =>
            p.predicted_rul_hours !== null && p.uncertainty_std_hours !== null
              ? Number((p.predicted_rul_hours + p.uncertainty_std_hours).toFixed(3))
              : null
          ),
          showSymbol: false,
          lineStyle: { color: '#B89B62', width: 1, type: 'dashed' as const },
        },
        {
          name: 'Lower -1σ (h)',
          type: 'line' as const,
          data: rulPoints.map((p) =>
            p.predicted_rul_hours !== null && p.uncertainty_std_hours !== null
              ? Math.max(0, Number((p.predicted_rul_hours - p.uncertainty_std_hours).toFixed(3)))
              : null
          ),
          showSymbol: false,
          lineStyle: { color: '#B89B62', width: 1, type: 'dashed' as const },
        },
      ],
    };
  }, [rulPoints]);

  const recentDeltas = useMemo(
    () =>
      rulPoints
        .slice(-10)
        .reverse()
        .map((p) => ({
          idx: p.snapshot_index,
          rul: p.predicted_rul_hours,
          delta: p.rul_delta_hours,
          ts: p.timestamp,
        })),
    [rulPoints]
  );

  return (
    <div className="space-y-4">
      <InstrumentPanel
        title="RUL PREDICTION CONTROL ROOM"
        subtitle="GRU SEQUENTIAL REMAINING USEFUL LIFE ESTIMATE"
        rightBadge={
          <span className="font-mono-tech text-[11px] text-[#909B8C]">
            WARM-UP: {session?.processed_count ?? 0} / {session?.warmup_required ?? 32}
          </span>
        }
      >
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <SevenSegmentRul
              rulAvailable={Boolean(inf?.rul_available)}
              predictedRulHours={inf?.predicted_rul_hours ?? null}
              visualSeconds={visualCountdownSeconds}
              warmupRemaining={session?.warmup_remaining ?? 32}
              warmupRequired={session?.warmup_required ?? 32}
            />
          </div>

          {/* Explicit Distinction of the 4 Timing & Prediction Values */}
          <div className="recessed-well space-y-2 p-3 font-mono-tech text-xs lg:col-span-5">
            <div className="flex justify-between">
              <span className="text-[#909B8C]">1. LATEST GRU PREDICTED RUL</span>
              <span className="text-[#F0B94B]">
                {inf?.rul_available && inf.predicted_rul_hours !== null
                  ? `${inf.predicted_rul_hours.toFixed(3)} h`
                  : 'UNAVAILABLE'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#909B8C]">2. SIMULATION ELAPSED TIME</span>
              <span className="text-[#A4D69B]">
                {snapshot ? `${snapshot.simulation_elapsed_seconds.toFixed(1)} s` : '0.0 s'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#909B8C]">3. DATASET TIMESTAMP</span>
              <span className="text-[#D8D2BE]">
                {snapshot?.dataset_timestamp?.replace('T', ' ') ?? '--'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#909B8C]">4. DISPLAYED INTERPOLATION</span>
              <span className="text-[#D8D2BE]">
                {visualCountdownSeconds !== null
                  ? `${(visualCountdownSeconds / 3600).toFixed(3)} h (${visualCountdownActive ? 'TICKING' : 'PAUSED'})`
                  : 'WAITING'}
              </span>
            </div>
            <div className="flex justify-between border-t border-[#3C4738] pt-1.5">
              <span className="text-[#909B8C]">UNCERTAINTY (±1σ)</span>
              <span className="text-[#D8D2BE]">
                {inf?.prediction_uncertainty.std_hours != null
                  ? `±${inf.prediction_uncertainty.std_hours.toFixed(2)} h`
                  : 'UNAVAILABLE'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#909B8C]">EST. REVOLUTIONS ({session?.nominal_rpm ?? 2000} RPM)</span>
              <span className="text-[#D8D2BE]">
                {inf?.predicted_rul_cycles != null
                  ? Math.round(inf.predicted_rul_cycles).toLocaleString()
                  : 'UNAVAILABLE'}
              </span>
            </div>
            <div className="text-[10px] text-[#909B8C]">
              LAST MODEL UPDATE: {snapshot?.last_rul_prediction_time?.replace('T', ' ').slice(0, 19) ?? 'N/A'}
            </div>
          </div>
        </div>

        {/* Independent Countdown Display Control Panel */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#53604E]/50 pt-3">
          <span className="font-heading text-xs uppercase tracking-wider text-[#B89B62]">
            COUNTDOWN DISPLAY CONTROLS (INDEPENDENT FROM DATASET INFERENCE)
          </span>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onToggleCountdown(true)}
              className="font-mono-tech rounded-[2px] border border-[#6E9E66] bg-[#1E3324] px-2.5 py-1 text-[11px] text-[#A4D69B]"
            >
              START / FOLLOW LATEST
            </button>
            <button
              type="button"
              onClick={() => onToggleCountdown(false)}
              className="font-mono-tech rounded-[2px] border border-[#B89B62] bg-[#362E1D] px-2.5 py-1 text-[11px] text-[#F0B94B]"
            >
              PAUSE VISUAL INTERPOLATION
            </button>
            <button
              type="button"
              onClick={onResetCountdown}
              className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1 text-[11px] text-[#D8D2BE]"
            >
              RESET DISPLAY TO LATEST MODEL OUTPUT
            </button>
          </div>
        </div>
      </InstrumentPanel>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-8">
          <InstrumentPanel
            title="HISTORICAL PREDICTED RUL TRAJECTORY"
            subtitle="WITH ±1σ CALIBRATED UNCERTAINTY BAND"
          >
            <LabChart
              option={rulChartOption}
              height={260}
              hasData={rulPoints.length > 0}
              emptyMessage="WAITING FOR 32 CHRONOLOGICAL SNAPSHOTS TO GENERATE GRU PREDICTIONS"
            />
          </InstrumentPanel>
        </div>

        <div className="lg:col-span-4">
          <InstrumentPanel title="PREDICTION STABILITY LOG" subtitle="SUCCESSIVE STEP DELTAS">
            <div className="recessed-well max-h-[260px] overflow-y-auto divide-y divide-[#3C4738]/60 font-mono-tech text-[11px]">
              {recentDeltas.length === 0 ? (
                <div className="p-3 text-center text-[#909B8C]">NO VALID GRU PREDICTIONS YET</div>
              ) : (
                recentDeltas.map((row) => (
                  <div key={row.idx} className="flex items-center justify-between px-2.5 py-1.5">
                    <span className="text-[#909B8C]">SNAP #{row.idx}</span>
                    <span className="text-[#F0B94B]">{row.rul?.toFixed(2)} h</span>
                    <span className="text-[#D8D2BE]">
                      {row.delta !== null ? `${row.delta >= 0 ? '+' : ''}${row.delta.toFixed(3)} h` : 'INIT'}
                    </span>
                  </div>
                ))
              )}
            </div>
          </InstrumentPanel>
        </div>
      </div>
    </div>
  );
};
