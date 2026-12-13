import React, { useMemo } from 'react';
import { LabChart } from '../../components/charts/LabChart';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import type { ControlDisplaySettings, HistoryPoint, SnapshotPayload, SystemStatus } from '../../types/lab';

interface VibrationAnalysisPageProps {
  snapshot: SnapshotPayload | null;
  history: HistoryPoint[];
  systemStatus: SystemStatus | null;
  controls: ControlDisplaySettings;
}

export const VibrationAnalysisPage: React.FC<VibrationAnalysisPageProps> = ({
  snapshot,
  history,
  systemStatus,
  controls,
}) => {
  const sigs = snapshot?.signals;
  const thresholds = systemStatus?.thresholds;
  const feat = snapshot?.extracted_features ?? {};

  const waveformOption = useMemo(() => {
    const t = sigs?.waveform.time_ms ?? [];
    const y = (sigs?.waveform.amplitude ?? []).map((v) => v * controls.displayGain);
    return {
      backgroundColor: 'transparent',
      animation: false,
      grid: { top: 22, right: 16, bottom: 48, left: 52 },
      tooltip: { trigger: 'axis' as const },
      dataZoom: [{ type: 'inside' as const }, { type: 'slider' as const, height: 18, bottom: 4 }],
      xAxis: {
        type: 'category' as const,
        data: t,
        name: 'Time (ms)',
        axisLabel: { color: '#909B8C', fontSize: 10 },
        axisLine: { lineStyle: { color: '#53604E' } },
      },
      yAxis: {
        type: 'value' as const,
        name: 'Accel (g)',
        min: controls.autoScale ? undefined : -controls.signalScale,
        max: controls.autoScale ? undefined : controls.signalScale,
        axisLabel: { color: '#A4D69B', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Raw Signal (g)',
          type: 'line' as const,
          data: y,
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 1.1 },
        },
      ],
    };
  }, [sigs, controls.displayGain, controls.autoScale, controls.signalScale, controls.showGrid]);

  const rmsOption = useMemo(() => {
    const markLines =
      controls.showThresholds && thresholds
        ? {
            silent: true,
            symbol: 'none',
            data: [
              { yAxis: thresholds.warning_rms, lineStyle: { color: '#E49B47', type: 'dashed' as const }, label: { formatter: 'Warn' } },
              { yAxis: thresholds.critical_rms, lineStyle: { color: '#D65C52', type: 'dashed' as const }, label: { formatter: 'Crit' } },
            ],
          }
        : undefined;
    return {
      backgroundColor: 'transparent',
      grid: { top: 22, right: 16, bottom: 26, left: 48 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: history.map((h) => h.snapshot_index),
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        name: 'g',
        axisLabel: { color: '#F0B94B', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'RMS (g)',
          type: 'line' as const,
          data: history.map((h) => h.rms),
          showSymbol: false,
          lineStyle: { color: '#F0B94B', width: 1.8 },
          markLine: markLines,
        },
      ],
    };
  }, [history, controls.showThresholds, controls.showGrid, thresholds]);

  const kurtOption = useMemo(() => {
    const markLines =
      controls.showThresholds && thresholds
        ? {
            silent: true,
            symbol: 'none',
            data: [
              { yAxis: thresholds.warning_kurtosis, lineStyle: { color: '#E49B47', type: 'dashed' as const }, label: { formatter: 'Warn' } },
              { yAxis: thresholds.critical_kurtosis, lineStyle: { color: '#D65C52', type: 'dashed' as const }, label: { formatter: 'Crit' } },
            ],
          }
        : undefined;
    return {
      backgroundColor: 'transparent',
      grid: { top: 22, right: 16, bottom: 26, left: 48 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: history.map((h) => h.snapshot_index),
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        name: 'Excess Kurt',
        axisLabel: { color: '#B89B62', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Excess Kurtosis',
          type: 'line' as const,
          data: history.map((h) => h.kurtosis),
          showSymbol: false,
          lineStyle: { color: '#B89B62', width: 1.8 },
          markLine: markLines,
        },
      ],
    };
  }, [history, controls.showThresholds, controls.showGrid, thresholds]);

  const fftOption = useMemo(() => {
    const freqs = sigs?.fft_spectrum.freqs_hz ?? [];
    const mags = sigs?.fft_spectrum.magnitudes ?? [];
    const pairs = freqs
      .map((f, i) => [f, mags[i]])
      .filter(([f]) => f <= controls.freqMaxHz);
    return {
      backgroundColor: 'transparent',
      animation: false,
      grid: { top: 20, right: 16, bottom: 28, left: 48 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: pairs.map(([f]) => f),
        name: 'Hz',
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        name: 'Amp (g)',
        axisLabel: { color: '#A4D69B', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'FFT Amplitude',
          type: 'line' as const,
          data: pairs.map(([, m]) => m),
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 1.2 },
        },
      ],
    };
  }, [sigs, controls.freqMaxHz, controls.showGrid]);

  const envOption = useMemo(() => {
    const freqs = sigs?.envelope_spectrum.freqs_hz ?? [];
    const mags = sigs?.envelope_spectrum.magnitudes ?? [];
    return {
      backgroundColor: 'transparent',
      animation: false,
      grid: { top: 20, right: 16, bottom: 28, left: 48 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: freqs,
        name: 'Hz',
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        name: 'Env (g)',
        axisLabel: { color: '#F0B94B', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Envelope Spectrum',
          type: 'line' as const,
          data: mags,
          showSymbol: false,
          lineStyle: { color: '#F0B94B', width: 1.2 },
        },
      ],
    };
  }, [sigs, controls.showGrid]);

  const skOption = useMemo(() => {
    const freqs = sigs?.spectral_kurtosis.freqs_hz ?? [];
    const vals = sigs?.spectral_kurtosis.sk_values ?? [];
    return {
      backgroundColor: 'transparent',
      animation: false,
      grid: { top: 20, right: 16, bottom: 28, left: 48 },
      tooltip: { trigger: 'axis' as const },
      xAxis: {
        type: 'category' as const,
        data: freqs,
        name: 'Hz',
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: {
        type: 'value' as const,
        name: 'SK(f)',
        axisLabel: { color: '#E49B47', fontSize: 10 },
        splitLine: { show: controls.showGrid, lineStyle: { color: '#27332B' } },
      },
      series: [
        {
          name: 'Spectral Kurtosis',
          type: 'line' as const,
          data: vals,
          showSymbol: false,
          lineStyle: { color: '#E49B47', width: 1.4 },
        },
      ],
    };
  }, [sigs, controls.showGrid]);

  return (
    <div className="space-y-4">
      <InstrumentPanel
        title="A. RAW VIBRATION WAVEFORM (20,480 SAMPLES @ 20 kHz)"
        subtitle={`SNAP #${snapshot?.current_index ?? 0} | ${snapshot?.dataset_timestamp?.replace('T', ' ') ?? '--'}`}
        rightBadge={
          <span className="font-mono-tech text-[10px] text-[#909B8C]">
            TIME STATS BACKEND: <strong className="text-[#A4D69B]">{sigs?.mojo_time_stats.backend ?? '--'}</strong>
          </span>
        }
      >
        <LabChart option={waveformOption} height={240} hasData={Boolean(sigs?.waveform.time_ms.length)} />
      </InstrumentPanel>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <InstrumentPanel title="B. RMS TREND" subtitle="THRESHOLD OVERLAY">
          <LabChart option={rmsOption} height={220} hasData={history.length > 0} />
        </InstrumentPanel>
        <InstrumentPanel title="C. KURTOSIS TREND" subtitle="FISHER EXCESS CONVENTION">
          <LabChart option={kurtOption} height={220} hasData={history.length > 0} />
        </InstrumentPanel>
      </div>

      {controls.showFreqSpectrum && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <InstrumentPanel
            title="D. FFT SPECTRUM"
            subtitle={`0..${controls.freqMaxHz} Hz | ${sigs?.fft_spectrum.backend ?? ''}`}
          >
            <LabChart option={fftOption} height={210} hasData={Boolean(sigs?.fft_spectrum.freqs_hz.length)} />
          </InstrumentPanel>
          <InstrumentPanel
            title="E. ENVELOPE SPECTRUM"
            subtitle={`BAND ${sigs?.envelope_spectrum.bandpass_hz?.join('-') ?? '--'} Hz | ${sigs?.envelope_spectrum.backend ?? ''}`}
          >
            <LabChart option={envOption} height={210} hasData={Boolean(sigs?.envelope_spectrum.freqs_hz.length)} />
          </InstrumentPanel>
          <InstrumentPanel
            title="F. SPECTRAL KURTOSIS"
            subtitle={`PEAK ${sigs?.spectral_kurtosis.peak_freq_hz ?? '--'} Hz (SK=${sigs?.spectral_kurtosis.peak_sk ?? '--'}) | ${sigs?.spectral_kurtosis.backend ?? ''}`}
          >
            <LabChart option={skOption} height={210} hasData={Boolean(sigs?.spectral_kurtosis.freqs_hz.length)} />
          </InstrumentPanel>
        </div>
      )}

      {controls.showAdvancedFeatures && (
        <InstrumentPanel title="37-FEATURE SNAPSHOT MATRIX" subtitle="MOJO TIME STATS + SPECTRAL + ENVELOPE + SK">
          <div className="recessed-well grid grid-cols-2 gap-2 p-3 font-mono-tech text-[11px] sm:grid-cols-4 lg:grid-cols-6">
            {Object.entries(feat).map(([k, v]) => (
              <div key={k} className="truncate border border-[#2B352E] px-2 py-1">
                <div className="truncate text-[9.5px] text-[#909B8C]">{k}</div>
                <div className="text-[#D8D2BE]">{Number(v).toPrecision(5)}</div>
              </div>
            ))}
          </div>
        </InstrumentPanel>
      )}
    </div>
  );
};
