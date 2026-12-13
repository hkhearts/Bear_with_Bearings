import React, { useEffect, useState } from 'react';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import { labApi } from '../../services/api';
import type { DatasetInventory, DatasetItem, SessionSummary, SystemStatus } from '../../types/lab';

interface ExperimentSetupPageProps {
  inventory: DatasetInventory | null;
  systemStatus: SystemStatus | null;
  session: SessionSummary | null;
  onStartExperiment: (params: {
    experiment_name: '2nd_test' | '1st_test';
    bearing_name: string;
    channel_selection?: 'auto' | 'ch0' | 'ch1';
    start_index?: number;
    end_index?: number | null;
    playback_speed?: number;
    nominal_rpm?: number;
    threshold_mode?: 'automatic' | 'manual' | 'hybrid';
    manual_thresholds?: Record<string, number> | null;
  }) => Promise<void>;
}

export const ExperimentSetupPage: React.FC<ExperimentSetupPageProps> = ({
  inventory,
  systemStatus,
  session,
  onStartExperiment,
}) => {
  const datasets = inventory?.selectable_experiments ?? [];
  const [selectedId, setSelectedId] = useState<string>('set2_bearing1');
  const [channelSel, setChannelSel] = useState<'auto' | 'ch0' | 'ch1'>('auto');
  const [startIdx, setStartIdx] = useState<number>(0);
  const [endIdx, setEndIdx] = useState<number>(983);
  const [speed, setSpeed] = useState<number>(2);
  const [nominalRpm, setNominalRpm] = useState<number>(2000);
  const [threshMode, setThreshMode] = useState<'automatic' | 'manual' | 'hybrid'>('automatic');
  const [manualWarnRms, setManualWarnRms] = useState<string>(
    String(systemStatus?.thresholds?.warning_rms?.toFixed(4) ?? '0.0829')
  );
  const [manualCritRms, setManualCritRms] = useState<string>(
    String(systemStatus?.thresholds?.critical_rms?.toFixed(4) ?? '0.0979')
  );
  const [manualWarnKurt, setManualWarnKurt] = useState<string>(
    String(systemStatus?.thresholds?.warning_kurtosis?.toFixed(3) ?? '0.762')
  );
  const [manualCritKurt, setManualCritKurt] = useState<string>(
    String(systemStatus?.thresholds?.critical_kurtosis?.toFixed(3) ?? '1.115')
  );
  const [starting, setStarting] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);

  // Secondary Input: CSV Upload state
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvSamplingRate, setCsvSamplingRate] = useState<number>(20000);
  const [csvChannelCol, setCsvChannelCol] = useState<string>('');
  const [csvBearingId, setCsvBearingId] = useState<string>('CSV_Uploaded_Bearing');
  const [csvPreview, setCsvPreview] = useState<Record<string, unknown> | null>(null);
  const [csvResult, setCsvResult] = useState<Record<string, unknown> | null>(null);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [csvBusy, setCsvBusy] = useState(false);

  // What-If Synthetic Stress Test state (explicitly separated from NASA data)
  const [stressSnapIdx, setStressSnapIdx] = useState<number>(100);
  const [stressAmp, setStressAmp] = useState<number>(2.0);
  const [stressImpulse, setStressImpulse] = useState<number>(0.25);
  const [stressNoise, setStressNoise] = useState<number>(0.01);
  const [stressResult, setStressResult] = useState<Record<string, unknown> | null>(null);
  const [stressBusy, setStressBusy] = useState(false);

  const selectedDs: DatasetItem | undefined =
    datasets.find((d) => d.id === selectedId) ?? datasets[0];

  useEffect(() => {
    if (selectedDs) {
      setStartIdx(0);
      setEndIdx(Math.max(0, selectedDs.snapshot_count - 1));
      setChannelSel('auto');
    }
  }, [selectedDs?.id]);

  const handleLaunch = async () => {
    if (!selectedDs) return;
    setInitError(null);
    setStarting(true);
    try {
      const manualObj =
        threshMode === 'automatic'
          ? null
          : {
              warning_rms: Number(manualWarnRms),
              critical_rms: Number(manualCritRms),
              warning_kurtosis: Number(manualWarnKurt),
              critical_kurtosis: Number(manualCritKurt),
            };
      await onStartExperiment({
        experiment_name: selectedDs.experiment_name,
        bearing_name: selectedDs.bearing_name,
        channel_selection: channelSel,
        start_index: startIdx,
        end_index: endIdx,
        playback_speed: speed,
        nominal_rpm: nominalRpm,
        threshold_mode: threshMode,
        manual_thresholds: manualObj,
      });
    } catch (err) {
      setInitError(err instanceof Error ? err.message : 'Failed to initialize experiment');
    } finally {
      setStarting(false);
    }
  };

  const handleCsvPreview = async () => {
    if (!csvFile) return;
    setCsvError(null);
    setCsvResult(null);
    setCsvBusy(true);
    try {
      const col = csvChannelCol.trim() === '' ? null : Number(csvChannelCol);
      const prev = await labApi.previewCsv(csvFile, csvSamplingRate, col);
      setCsvPreview(prev);
    } catch (err) {
      setCsvPreview(null);
      setCsvError(err instanceof Error ? err.message : 'CSV validation failed');
    } finally {
      setCsvBusy(false);
    }
  };

  const handleCsvRun = async () => {
    if (!csvFile) return;
    setCsvError(null);
    setCsvBusy(true);
    try {
      const col = csvChannelCol.trim() === '' ? null : Number(csvChannelCol);
      const res = await labApi.runCsvInference(csvFile, {
        samplingRate: csvSamplingRate,
        channelIndex: col,
        bearingId: csvBearingId,
        nominalRpm,
        thresholdMode: threshMode,
      });
      setCsvResult(res);
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : 'CSV inference failed');
    } finally {
      setCsvBusy(false);
    }
  };

  const handleRunSyntheticStress = async () => {
    if (!selectedDs) return;
    setStressBusy(true);
    try {
      const res = await labApi.runSyntheticStress({
        experiment_name: selectedDs.experiment_name,
        bearing_name: selectedDs.bearing_name,
        snapshot_index: Math.min(stressSnapIdx, Math.max(0, selectedDs.snapshot_count - 1)),
        amplitude_multiplier: stressAmp,
        impulse_amplitude: stressImpulse,
        noise_std: stressNoise,
        nominal_rpm: nominalRpm,
        threshold_mode: threshMode,
      });
      setStressResult(res);
    } finally {
      setStressBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* PRIMARY INPUT: NASA IMS DATASET REPLAY */}
      <InstrumentPanel
        title="EXPERIMENT CONTROL ROOM — PRIMARY: NASA IMS DATASET REPLAY"
        subtitle={`ACTIVE SESSION: ${session?.experiment_id ?? 'NONE'}`}
      >
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-7">
            <div className="font-heading text-xs uppercase tracking-wider text-[#B89B62]">
              SELECT EXPERIMENTAL BEARING TRAJECTORY
            </div>
            <div className="space-y-2">
              {datasets.map((ds) => {
                const isSel = ds.id === selectedDs?.id;
                const roleBadge =
                  ds.role === 'TRAINING_CALIBRATION'
                    ? 'border-[#6E9E66] bg-[#1A2E20] text-[#A4D69B]'
                    : 'border-[#B89B62] bg-[#362E1D] text-[#F0B94B]';
                return (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => setSelectedId(ds.id)}
                    className={`w-full rounded-[2px] border p-3 text-left transition-colors ${
                      isSel
                        ? 'border-[#F0B94B] bg-[#24322A]'
                        : 'border-[#3C4738] bg-[#141C17] hover:border-[#53604E]'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono-tech text-xs font-semibold text-[#D8D2BE]">
                        {ds.label}
                      </span>
                      <span className={`font-mono-tech rounded-[2px] border px-1.5 py-0.5 text-[10px] ${roleBadge}`}>
                        {ds.role === 'TRAINING_CALIBRATION'
                          ? 'TRAINING / CALIBRATION'
                          : 'UNSEEN EVALUATION ONLY'}
                      </span>
                    </div>
                    <div className="font-mono-tech mt-1 text-[11px] text-[#909B8C]">
                      {ds.fault_description} | CH {ds.channels_1based.join(' & ')} | {ds.snapshot_count} snapshots ({ds.duration_hours} h)
                    </div>
                  </button>
                );
              })}
            </div>

            {selectedDs && (
              <div className="recessed-well grid grid-cols-2 gap-2 p-2.5 font-mono-tech text-[11px] sm:grid-cols-4">
                <div>START: <span className="text-[#D8D2BE]">{selectedDs.start_timestamp?.slice(0, 10)}</span></div>
                <div>END: <span className="text-[#D8D2BE]">{selectedDs.end_timestamp?.slice(0, 10)}</span></div>
                <div>FS: <span className="text-[#D8D2BE]">{selectedDs.sampling_rate_hz} Hz</span></div>
                <div>PTS/SNAP: <span className="text-[#D8D2BE]">{selectedDs.samples_per_snapshot}</span></div>
              </div>
            )}
          </div>

          <div className="space-y-3 lg:col-span-5">
            <div className="recessed-well space-y-2.5 p-3 font-mono-tech text-xs">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-[#909B8C]">START SNAPSHOT</label>
                  <input
                    type="number"
                    min={0}
                    max={Math.max(0, (selectedDs?.snapshot_count ?? 1) - 1)}
                    value={startIdx}
                    onChange={(e) => setStartIdx(Math.max(0, Number(e.target.value)))}
                    className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[#D8D2BE]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] text-[#909B8C]">END SNAPSHOT</label>
                  <input
                    type="number"
                    min={startIdx}
                    max={Math.max(0, (selectedDs?.snapshot_count ?? 1) - 1)}
                    value={endIdx}
                    onChange={(e) => setEndIdx(Math.max(startIdx, Number(e.target.value)))}
                    className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[#D8D2BE]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-[#909B8C]">CHANNEL MODE</label>
                  <select
                    value={channelSel}
                    onChange={(e) => setChannelSel(e.target.value as 'auto' | 'ch0' | 'ch1')}
                    className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[#D8D2BE]"
                  >
                    <option value="auto">Default Bearing Ch(s)</option>
                    <option value="ch0">Primary Axis (ch0)</option>
                    {(selectedDs?.channels_1based.length ?? 1) > 1 && (
                      <option value="ch1">Secondary Axis (ch1)</option>
                    )}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] text-[#909B8C]">REPLAY SPEED</label>
                  <select
                    value={speed}
                    onChange={(e) => setSpeed(Number(e.target.value))}
                    className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[#F0B94B]"
                  >
                    {[0.25, 0.5, 1, 2, 5, 10, 60].map((s) => (
                      <option key={s} value={s}>{s}× wall-clock</option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-[#909B8C]">NOMINAL RPM</label>
                  <input
                    type="number"
                    min={100}
                    max={20000}
                    value={nominalRpm}
                    onChange={(e) => setNominalRpm(Number(e.target.value))}
                    className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[#D8D2BE]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] text-[#909B8C]">THRESHOLD MODE</label>
                  <select
                    value={threshMode}
                    onChange={(e) => setThreshMode(e.target.value as 'automatic' | 'manual' | 'hybrid')}
                    className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[#D8D2BE]"
                  >
                    <option value="automatic">Automatic (Calibrated)</option>
                    <option value="hybrid">Hybrid Override</option>
                    <option value="manual">Manual Override</option>
                  </select>
                </div>
              </div>

              {threshMode !== 'automatic' && (
                <div className="grid grid-cols-2 gap-2 border-t border-[#3C4738] pt-2">
                  <input type="number" step="0.001" value={manualWarnRms} onChange={(e) => setManualWarnRms(e.target.value)} placeholder="Warn RMS" className="rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[11px]" />
                  <input type="number" step="0.001" value={manualCritRms} onChange={(e) => setManualCritRms(e.target.value)} placeholder="Crit RMS" className="rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[11px]" />
                  <input type="number" step="0.01" value={manualWarnKurt} onChange={(e) => setManualWarnKurt(e.target.value)} placeholder="Warn Kurt" className="rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[11px]" />
                  <input type="number" step="0.01" value={manualCritKurt} onChange={(e) => setManualCritKurt(e.target.value)} placeholder="Crit Kurt" className="rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-[11px]" />
                </div>
              )}

              <button
                type="button"
                disabled={starting || !selectedDs}
                onClick={handleLaunch}
                className="font-heading mt-2 w-full rounded-[2px] border-2 border-[#B89B62] bg-gradient-to-b from-[#2E4B35] to-[#1D3122] py-2.5 text-base font-bold tracking-[0.18em] text-[#F0B94B] shadow-md hover:brightness-110 disabled:opacity-50"
              >
                {starting ? 'INITIALIZING EXPERIMENT...' : 'START EXPERIMENT & LOAD REPLAY'}
              </button>
              {initError && <div className="text-[11px] text-[#D65C52]">{initError}</div>}
            </div>
          </div>
        </div>
      </InstrumentPanel>

      {/* SECONDARY INPUT: RAW VIBRATION CSV UPLOAD */}
      <InstrumentPanel
        title="SECONDARY INPUT: RAW VIBRATION CSV UPLOAD"
        subtitle="SHARED INFERENCE ENGINE (TRAINING MODELS UNMODIFIED)"
      >
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="recessed-well space-y-2.5 p-3 font-mono-tech text-xs lg:col-span-6">
            <p className="font-sans text-xs text-[#909B8C]">
              Upload single-snapshot CSV (<code>20,480</code> rows) or multi-snapshot chronological CSV (stacked <code>N × 20,480</code> rows or wide multi-column <code>20,480</code> rows). Fewer than <code>32</code> snapshots computes Health Index, RMS, kurtosis, and status while marking RUL unavailable.
            </p>
            <input
              type="file"
              accept=".csv,.txt"
              onChange={(e) => {
                setCsvFile(e.target.files?.[0] ?? null);
                setCsvPreview(null);
                setCsvResult(null);
                setCsvError(null);
              }}
              className="block w-full text-xs text-[#D8D2BE] file:mr-3 file:rounded-[2px] file:border file:border-[#B89B62] file:bg-[#2D2619] file:px-2.5 file:py-1 file:text-[#F0B94B]"
            />
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[10px] text-[#909B8C]">SAMPLING RATE (Hz)</label>
                <input
                  type="number"
                  min={1}
                  value={csvSamplingRate}
                  onChange={(e) => setCsvSamplingRate(Number(e.target.value))}
                  className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1"
                />
              </div>
              <div>
                <label className="block text-[10px] text-[#909B8C]">CHANNEL COL (OPTIONAL)</label>
                <input
                  type="text"
                  placeholder="auto"
                  value={csvChannelCol}
                  onChange={(e) => setCsvChannelCol(e.target.value)}
                  className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1"
                />
              </div>
              <div>
                <label className="block text-[10px] text-[#909B8C]">BEARING ID</label>
                <input
                  type="text"
                  value={csvBearingId}
                  onChange={(e) => setCsvBearingId(e.target.value)}
                  className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1"
                />
              </div>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={!csvFile || csvBusy}
                onClick={handleCsvPreview}
                className="rounded-[2px] border border-[#53604E] bg-[#18211C] px-3 py-1.5 text-xs text-[#D8D2BE] hover:border-[#B89B62] disabled:opacity-40"
              >
                VALIDATE & PREVIEW
              </button>
              <button
                type="button"
                disabled={!csvFile || csvBusy}
                onClick={handleCsvRun}
                className="rounded-[2px] border border-[#B89B62] bg-[#2D2619] px-3 py-1.5 text-xs font-semibold text-[#F0B94B] disabled:opacity-40"
              >
                RUN CSV INFERENCE
              </button>
            </div>
            {csvError && <div className="text-[#D65C52]">VALIDATION ERROR: {csvError}</div>}
          </div>

          <div className="recessed-well space-y-2 p-3 font-mono-tech text-[11px] lg:col-span-6">
            <div className="font-heading text-xs uppercase text-[#B89B62]">CSV VALIDATION & INFERENCE OUTPUT</div>
            {csvPreview && (
              <div className="space-y-1 border-b border-[#3C4738] pb-2">
                <div>FILE: {String(csvPreview.filename)} | LAYOUT: <span className="text-[#A4D69B]">{String(csvPreview.detected_layout)}</span></div>
                <div>SNAPSHOTS: {String(csvPreview.num_snapshots)} × {String(csvPreview.samples_per_snapshot)} samples @ {String(csvPreview.sampling_rate_hz)} Hz</div>
              </div>
            )}
            {csvResult ? (
              <div className="space-y-1">
                {(() => {
                  const inf = csvResult.inference as Record<string, unknown>;
                  return (
                    <>
                      <div>HEALTH INDEX: <span className="text-[#A4D69B]">{Number(inf.health_index).toFixed(2)}</span> | STATUS: <span className="text-[#F0B94B]">{String(inf.current_status)}</span></div>
                      <div>RMS: {Number(inf.rms).toFixed(5)} g | KURTOSIS (excess): {Number(inf.kurtosis).toFixed(4)}</div>
                      <div>
                        RUL:{' '}
                        {inf.rul_available
                          ? `${Number(inf.predicted_rul_hours).toFixed(2)} hours`
                          : `UNAVAILABLE (${String(inf.rul_unavailable_reason)})`}
                      </div>
                      <div className="text-[10px] text-[#909B8C]">{String(csvResult.timestamps_note)}</div>
                    </>
                  );
                })()}
              </div>
            ) : (
              <div className="text-[#909B8C]">Select and validate a CSV vibration file to inspect results.</div>
            )}
          </div>
        </div>
      </InstrumentPanel>

      {/* WHAT-IF EXPERIMENTS: EXPLICITLY SEPARATED SYNTHETIC STRESS TEST */}
      <InstrumentPanel
        title="WHAT-IF EXPERIMENTS — SYNTHETIC STRESS TESTING CONSOLE"
        subtitle="EXPLICITLY LABELED SYNTHETIC PERTURBATIONS (NEVER MIXED WITH NASA RESULTS)"
      >
        <div className="mb-2 rounded-[2px] border border-[#E49B47]/70 bg-[#3E2B14]/50 px-3 py-1.5 font-mono-tech text-[11px] text-[#F0B94B]">
          SCIENTIFIC ISOLATION NOTICE: Synthetic stress tests modify an in-memory copy of a single snapshot only. Original NASA IMS recordings and replay histories are never altered.
        </div>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="recessed-well grid grid-cols-2 gap-3 p-3 font-mono-tech text-xs lg:col-span-6">
            <div>
              <label className="block text-[10px] text-[#909B8C]">BASE SNAPSHOT INDEX</label>
              <input type="number" min={0} value={stressSnapIdx} onChange={(e) => setStressSnapIdx(Number(e.target.value))} className="mt-1 w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1" />
            </div>
            <div>
              <label className="block text-[10px] text-[#909B8C]">AMPLITUDE GAIN ({stressAmp.toFixed(1)}×)</label>
              <input type="range" min={0.2} max={10} step={0.2} value={stressAmp} onChange={(e) => setStressAmp(Number(e.target.value))} className="lab-slider mt-2 w-full" />
            </div>
            <div>
              <label className="block text-[10px] text-[#909B8C]">IMPULSE INJECTION ({stressImpulse.toFixed(2)} g)</label>
              <input type="range" min={0} max={3} step={0.05} value={stressImpulse} onChange={(e) => setStressImpulse(Number(e.target.value))} className="lab-slider mt-2 w-full" />
            </div>
            <div>
              <label className="block text-[10px] text-[#909B8C]">NOISE STD ({stressNoise.toFixed(3)} g)</label>
              <input type="range" min={0} max={0.5} step={0.005} value={stressNoise} onChange={(e) => setStressNoise(Number(e.target.value))} className="lab-slider mt-2 w-full" />
            </div>
            <button
              type="button"
              disabled={stressBusy}
              onClick={handleRunSyntheticStress}
              className="col-span-2 rounded-[2px] border border-[#E49B47] bg-[#463218] py-1.5 text-xs font-semibold text-[#F0B94B]"
            >
              {stressBusy ? 'RUNNING STRESS TEST...' : 'RUN SYNTHETIC STRESS PERTURBATION'}
            </button>
          </div>

          <div className="recessed-well p-3 font-mono-tech text-[11px] lg:col-span-6">
            {stressResult ? (
              <div className="space-y-1.5">
                <div className="text-[#E49B47]">{String(stressResult.warning_banner)}</div>
                {(() => {
                  const inf = stressResult.inference as Record<string, unknown>;
                  return (
                    <>
                      <div>SYNTHETIC HI: <span className="text-[#F0B94B]">{Number(inf.health_index).toFixed(2)}</span> | STATUS: <span className="text-[#D65C52]">{String(inf.current_status)}</span></div>
                      <div>SYNTHETIC RMS: {Number(inf.rms).toFixed(4)} g | KURTOSIS: {Number(inf.kurtosis).toFixed(3)}</div>
                      <div>AE RECON ERROR: {Number(inf.ae_reconstruction_error).toFixed(4)}</div>
                    </>
                  );
                })()}
              </div>
            ) : (
              <div className="text-[#909B8C]">
                Adjust amplitude, impulse train, or Gaussian noise to observe threshold and Autoencoder Health Index sensitivity without contaminating NASA dataset results.
              </div>
            )}
          </div>
        </div>
      </InstrumentPanel>
    </div>
  );
};
