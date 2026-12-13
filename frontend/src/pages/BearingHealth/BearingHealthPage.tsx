import React, { useMemo, useState } from 'react';
import type * as echarts from 'echarts';
import { LabChart } from '../../components/charts/LabChart';
import { AnalogHealthGauge } from '../../components/instruments/AnalogHealthGauge';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import type { HistoryPoint, SnapshotPayload } from '../../types/lab';

interface BearingHealthPageProps {
  snapshot: SnapshotPayload | null;
  history: HistoryPoint[];
}

export const BearingHealthPage: React.FC<BearingHealthPageProps> = ({
  snapshot,
  history,
}) => {
  const [detailedZoom, setDetailedZoom] = useState(false);
  const [showZones, setShowZones] = useState(true);

  const curHi = snapshot?.inference.health_index ?? null;
  const prevPt = history.length >= 2 ? history[history.length - 2] : null;
  const deltaHi = curHi !== null && prevPt ? curHi - prevPt.health_index : null;
  const firstPt = history.length >= 1 ? history[0] : null;
  const overallTrend =
    curHi !== null && firstPt ? curHi - firstPt.health_index : null;

  const healthCurveOption = useMemo<echarts.EChartsOption>(() => {
    const xs = history.map((h) => h.snapshot_index);
    const markArea = showZones
      ? {
          silent: true,
          data: [
            [{ yAxis: 20, itemStyle: { color: 'rgba(228, 155, 71, 0.08)' } }, { yAxis: 60 }] as [
              { yAxis: number; itemStyle: { color: string } },
              { yAxis: number },
            ],
            [{ yAxis: 0, itemStyle: { color: 'rgba(214, 92, 82, 0.10)' } }, { yAxis: 20 }] as [
              { yAxis: number; itemStyle: { color: string } },
              { yAxis: number },
            ],
          ],
        }
      : undefined;
    const markLine = showZones
      ? {
          silent: true,
          symbol: 'none',
          data: [
            { yAxis: 60, lineStyle: { color: '#E49B47', type: 'dashed' as const }, label: { formatter: 'Warning (60)' } },
            { yAxis: 20, lineStyle: { color: '#D65C52', type: 'dashed' as const }, label: { formatter: 'Critical (20)' } },
          ],
        }
      : undefined;
    return {
      backgroundColor: 'transparent',
      grid: { top: 24, right: 20, bottom: detailedZoom ? 48 : 28, left: 46 },
      tooltip: { trigger: 'axis' as const },
      dataZoom: detailedZoom ? [{ type: 'inside' as const }, { type: 'slider' as const, height: 18, bottom: 4 }] : [],
      xAxis: {
        type: 'category' as const,
        data: xs,
        name: 'Snapshot',
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        min: 0,
        max: 100,
        name: 'HI (0-100)',
        axisLabel: { color: '#A4D69B', fontSize: 10 },
        splitLine: { lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Autoencoder Health Index',
          type: 'line' as const,
          data: history.map((h) => h.health_index),
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 2.2 },
          markArea,
          markLine,
        },
      ],
    };
  }, [history, detailedZoom, showZones]);

  const compareOption = useMemo(() => {
    const xs = history.map((h) => h.snapshot_index);
    return {
      backgroundColor: 'transparent',
      grid: { top: 28, right: 48, bottom: 28, left: 48 },
      tooltip: { trigger: 'axis' as const },
      legend: {
        data: ['Health Index', 'RMS (g)', 'Excess Kurtosis'],
        textStyle: { color: '#D8D2BE', fontSize: 10 },
        top: 0,
      },
      xAxis: {
        type: 'category' as const,
        data: xs,
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: [
        {
          type: 'value' as const,
          min: 0,
          max: 100,
          name: 'HI',
          axisLabel: { color: '#A4D69B', fontSize: 10 },
          splitLine: { lineStyle: { color: '#27332B' } },
        },
        {
          type: 'value' as const,
          name: 'RMS / Kurt',
          axisLabel: { color: '#F0B94B', fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'Health Index',
          type: 'line' as const,
          yAxisIndex: 0,
          data: history.map((h) => h.health_index),
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 2 },
        },
        {
          name: 'RMS (g)',
          type: 'line' as const,
          yAxisIndex: 1,
          data: history.map((h) => h.rms),
          showSymbol: false,
          lineStyle: { color: '#F0B94B', width: 1.5 },
        },
        {
          name: 'Excess Kurtosis',
          type: 'line' as const,
          yAxisIndex: 1,
          data: history.map((h) => h.kurtosis),
          showSymbol: false,
          lineStyle: { color: '#E49B47', width: 1.5 },
        },
      ],
    };
  }, [history]);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-8">
          <InstrumentPanel
            title="AUTOENCODER HEALTH INDEX DEGRADATION MONITOR"
            subtitle="100 = HEALTHY BASELINE | 0 = CALIBRATED END OF LIFE"
            rightBadge={
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => setShowZones(!showZones)}
                  className={`font-mono-tech rounded-[2px] border px-2 py-0.5 text-[10px] ${
                    showZones ? 'border-[#B89B62] text-[#F0B94B]' : 'border-[#53604E] text-[#909B8C]'
                  }`}
                >
                  ZONES: {showZones ? 'ON' : 'OFF'}
                </button>
                <button
                  type="button"
                  onClick={() => setDetailedZoom(!detailedZoom)}
                  className={`font-mono-tech rounded-[2px] border px-2 py-0.5 text-[10px] ${
                    detailedZoom ? 'border-[#A4D69B] text-[#A4D69B]' : 'border-[#53604E] text-[#909B8C]'
                  }`}
                >
                  {detailedZoom ? 'DETAILED ZOOM' : 'LINEAR VIEW'}
                </button>
              </div>
            }
          >
            <LabChart option={healthCurveOption} height={290} hasData={history.length > 0} />
          </InstrumentPanel>
        </div>

        <div className="space-y-4 lg:col-span-4">
          <InstrumentPanel title="ANALOG HEALTH DIAL" subtitle="CURRENT SNAPSHOT">
            <AnalogHealthGauge
              healthIndex={curHi}
              status={snapshot?.machine_condition ?? 'HEALTHY'}
            />
          </InstrumentPanel>

          <InstrumentPanel title="HEALTH DIAGNOSTICS" subtitle="STEP-TO-STEP">
            <div className="recessed-well space-y-2 p-3 font-mono-tech text-xs">
              <div className="flex justify-between">
                <span className="text-[#909B8C]">CURRENT HEALTH SCORE</span>
                <span className="text-[#A4D69B]">{curHi !== null ? curHi.toFixed(2) : '--'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#909B8C]">PREVIOUS HEALTH SCORE</span>
                <span className="text-[#D8D2BE]">{prevPt ? prevPt.health_index.toFixed(2) : '--'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#909B8C]">DELTA SINCE PREVIOUS</span>
                <span className={deltaHi !== null && deltaHi < 0 ? 'text-[#E49B47]' : 'text-[#A4D69B]'}>
                  {deltaHi !== null ? `${deltaHi >= 0 ? '+' : ''}${deltaHi.toFixed(2)}` : '--'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#909B8C]">OVERALL SESSION TREND</span>
                <span className="text-[#F0B94B]">
                  {overallTrend !== null ? `${overallTrend >= 0 ? '+' : ''}${overallTrend.toFixed(2)}` : '--'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#909B8C]">THRESHOLD STATUS</span>
                <span className="text-[#D8D2BE]">{snapshot?.inference.current_status ?? '--'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#909B8C]">CURRENT SNAPSHOT</span>
                <span className="text-[#D8D2BE]">#{snapshot?.current_index ?? 0}</span>
              </div>
            </div>
          </InstrumentPanel>
        </div>
      </div>

      <InstrumentPanel
        title="RMS, EXCESS KURTOSIS & HEALTH INDEX COMPARISON"
        subtitle="REAL MEASURED CHRONOLOGICAL TRAJECTORY"
      >
        <LabChart option={compareOption} height={240} hasData={history.length > 0} />
      </InstrumentPanel>
    </div>
  );
};
