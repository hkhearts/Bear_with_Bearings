import React, { useState } from 'react';
import type { ControlDisplaySettings, SessionSummary } from '../../types/lab';
import { InstrumentPanel } from '../laboratory/InstrumentPanel';
import { RotaryDial } from './RotaryDial';
import { ToggleSwitch } from './ToggleSwitch';

interface PhysicalControlConsoleProps {
  session: SessionSummary | null;
  controls: ControlDisplaySettings;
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

const SPEED_OPTIONS = [0.25, 0.5, 1, 2, 5, 10, 60];

export const PhysicalControlConsole: React.FC<PhysicalControlConsoleProps> = ({
  session,
  controls,
  onUpdateControls,
  onCalibrateDisplay,
  onControlAction,
}) => {
  const [rpmDraft, setRpmDraft] = useState<string>(String(session?.nominal_rpm ?? 2000));
  const [snapDraft, setSnapDraft] = useState<string>(String(session?.current_index ?? 0));

  const state = session?.state ?? 'IDLE';
  const isRunning = state === 'RUNNING' || state === 'WARMING_UP';
  const isEstop = state === 'EMERGENCY_STOP';
  const speed = session?.playback_speed ?? 2;
  const maxIdx = Math.max(0, (session?.end_index ?? 983));
  const minIdx = session?.start_index ?? 0;
  const curIdx = session?.current_index ?? 0;

  return (
    <InstrumentPanel
      title="MACHINE CONTROL CONSOLE"
      subtitle="HARDWARE INTERFACE & CALIBRATED PLAYBACK"
      rightBadge={
        <span className="font-mono-tech text-[11px] text-[#909B8C]">
          STATE: <strong className="text-[#F0B94B]">{state}</strong>
        </span>
      }
    >
      <div className="space-y-4">
        {/* A. Physical Push Buttons & Timeline Scrubber */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#53604E]/50 pb-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={isEstop || isRunning}
              onClick={() => onControlAction({ action: state === 'PAUSED' ? 'resume' : 'start' })}
              className="font-mono-tech rounded-[2px] border border-[#6E9E66] bg-[#213B28] px-3 py-1.5 text-xs font-semibold text-[#A4D69B] hover:bg-[#2A4D33] disabled:opacity-40"
            >
              {state === 'PAUSED' ? 'RESUME' : 'START'}
            </button>
            <button
              type="button"
              disabled={!isRunning}
              onClick={() => onControlAction({ action: 'pause' })}
              className="font-mono-tech rounded-[2px] border border-[#B89B62] bg-[#362E1D] px-3 py-1.5 text-xs font-semibold text-[#F0B94B] hover:bg-[#493E27] disabled:opacity-40"
            >
              PAUSE
            </button>
            <button
              type="button"
              disabled={isEstop}
              onClick={() => onControlAction({ action: 'prev' })}
              className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1.5 text-xs text-[#D8D2BE] hover:border-[#B89B62] disabled:opacity-40"
            >
              &lt; PREV
            </button>
            <button
              type="button"
              disabled={isEstop}
              onClick={() => onControlAction({ action: 'next' })}
              className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1.5 text-xs text-[#D8D2BE] hover:border-[#B89B62] disabled:opacity-40"
            >
              STEP &gt;
            </button>
            <button
              type="button"
              onClick={() => onControlAction({ action: 'reset' })}
              className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1.5 text-xs text-[#D8D2BE] hover:border-[#B89B62]"
            >
              RESET
            </button>
            <button
              type="button"
              onClick={onCalibrateDisplay}
              title="Resets visualization scaling only; never alters trained model calibration"
              className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1.5 text-xs text-[#B89B62] hover:border-[#F0B94B]"
            >
              CALIBRATE DISPLAY
            </button>
          </div>

          <button
            type="button"
            onClick={() => onControlAction({ action: 'emergency_stop' })}
            className="font-mono-tech rounded-[2px] border-2 border-[#D65C52] bg-[#5E1E19] px-3.5 py-1.5 text-xs font-bold tracking-wider text-[#F7EAE8] shadow-[0_0_10px_rgba(214,92,82,0.35)] hover:bg-[#7A2721]"
          >
            EMERGENCY STOP
          </button>
        </div>

        {/* Speed Preset Bar + Timeline Slider */}
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <div className="mb-1 flex items-center justify-between">
              <span className="font-heading text-xs uppercase text-[#909B8C]">
                WALL-CLOCK REPLAY SPEED
              </span>
              <span className="font-mono-tech text-xs text-[#F0B94B]">{speed}×</span>
            </div>
            <div className="flex flex-wrap gap-1">
              {SPEED_OPTIONS.map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => onControlAction({ action: 'set_speed', playback_speed: opt })}
                  className={`font-mono-tech rounded-[2px] border px-2 py-1 text-[11px] ${
                    Math.abs(speed - opt) < 0.01
                      ? 'border-[#F0B94B] bg-[#362E1D] text-[#F0B94B]'
                      : 'border-[#3C4738] bg-[#141C17] text-[#909B8C] hover:text-[#D8D2BE]'
                  }`}
                >
                  {opt}×
                </button>
              ))}
            </div>
          </div>

          <div className="lg:col-span-7">
            <div className="mb-1 flex items-center justify-between">
              <span className="font-heading text-xs uppercase text-[#909B8C]">
                CHRONOLOGICAL TIMELINE SEEK (REBUILDS 32-SNAPSHOT GRU BUFFER)
              </span>
              <span className="font-mono-tech text-xs text-[#D8D2BE]">
                SNAP {curIdx} / {maxIdx}
              </span>
            </div>
            <input
              type="range"
              min={minIdx}
              max={maxIdx}
              value={curIdx}
              disabled={isEstop}
              onChange={(e) => onControlAction({ action: 'seek', seek_index: Number(e.target.value) })}
              className="lab-slider w-full"
            />
          </div>
        </div>

        {/* B. Rotary Dials */}
        <div className="grid grid-cols-2 gap-4 border-t border-[#53604E]/50 pt-3 sm:grid-cols-5">
          <RotaryDial
            label="REPLAY SPEED"
            value={speed}
            min={0.25}
            max={60}
            step={0.25}
            unit="×"
            decimals={2}
            onChange={(val) => onControlAction({ action: 'set_speed', playback_speed: val })}
          />
          <RotaryDial
            label="DISPLAY GAIN"
            value={controls.displayGain}
            min={0.2}
            max={5.0}
            step={0.1}
            unit="×"
            decimals={1}
            onChange={(val) => onUpdateControls({ displayGain: val, autoScale: false })}
          />
          <RotaryDial
            label="SIGNAL SCALE"
            value={controls.signalScale}
            min={0.5}
            max={4.0}
            step={0.1}
            unit="g"
            decimals={1}
            onChange={(val) => onUpdateControls({ signalScale: val, autoScale: false })}
          />
          <RotaryDial
            label="FREQ RANGE"
            value={controls.freqMaxHz}
            min={1000}
            max={10000}
            step={500}
            unit="Hz"
            decimals={0}
            onChange={(val) => onUpdateControls({ freqMaxHz: val })}
          />
          <RotaryDial
            label="VIB SENSITIVITY"
            value={controls.vibSensitivity}
            min={0.2}
            max={3.0}
            step={0.1}
            unit="×"
            decimals={1}
            onChange={(val) => onUpdateControls({ vibSensitivity: val })}
          />
        </div>

        {/* C. Sliders & Editable Numeric Inputs */}
        <div className="grid grid-cols-1 gap-3 border-t border-[#53604E]/50 pt-3 lg:grid-cols-3">
          <div className="recessed-well space-y-2 p-2.5">
            <div className="flex justify-between font-mono-tech text-[11px]">
              <span className="text-[#909B8C]">WAVEFORM AMP SCALE</span>
              <span className="text-[#F0B94B]">±{controls.signalScale.toFixed(1)} g</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={5.0}
              step={0.1}
              value={controls.signalScale}
              onChange={(e) => onUpdateControls({ signalScale: Number(e.target.value), autoScale: false })}
              className="lab-slider w-full"
            />
            <div className="flex justify-between font-mono-tech text-[11px]">
              <span className="text-[#909B8C]">ALERT VISUAL SENSITIVITY</span>
              <span className="text-[#F0B94B]">{controls.alertSensitivity.toFixed(2)}×</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={2.0}
              step={0.05}
              value={controls.alertSensitivity}
              onChange={(e) => onUpdateControls({ alertSensitivity: Number(e.target.value) })}
              className="lab-slider w-full"
            />
          </div>

          <div className="recessed-well space-y-2 p-2.5">
            <label className="block font-mono-tech text-[11px] text-[#909B8C]">
              NOMINAL SHAFT RPM (CYCLE CONVERSION INPUT)
            </label>
            <div className="flex gap-1.5">
              <input
                type="number"
                min={100}
                max={20000}
                value={rpmDraft}
                onChange={(e) => setRpmDraft(e.target.value)}
                className="font-mono-tech w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-xs text-[#D8D2BE]"
              />
              <button
                type="button"
                onClick={() => {
                  const v = Number(rpmDraft);
                  if (Number.isFinite(v) && v > 0) {
                    onControlAction({ action: 'set_params', nominal_rpm: v });
                  }
                }}
                className="font-mono-tech rounded-[2px] border border-[#B89B62] bg-[#2D2619] px-2.5 py-1 text-[11px] text-[#F0B94B]"
              >
                APPLY
              </button>
            </div>
            <p className="text-[10px] leading-tight text-[#909B8C]">
              Affects <code className="text-[#D8D2BE]">predicted_rul_cycles</code> (RUL_min × RPM). Does not alter NASA raw vibration signals.
            </p>
          </div>

          <div className="recessed-well space-y-2 p-2.5">
            <label className="block font-mono-tech text-[11px] text-[#909B8C]">
              JUMP TO SNAPSHOT INDEX ({minIdx}..{maxIdx})
            </label>
            <div className="flex gap-1.5">
              <input
                type="number"
                min={minIdx}
                max={maxIdx}
                value={snapDraft}
                onChange={(e) => setSnapDraft(e.target.value)}
                className="font-mono-tech w-full rounded-[2px] border border-[#53604E] bg-[#141C17] px-2 py-1 text-xs text-[#D8D2BE]"
              />
              <button
                type="button"
                disabled={isEstop}
                onClick={() => {
                  const idx = Number(snapDraft);
                  if (Number.isFinite(idx)) {
                    onControlAction({ action: 'seek', seek_index: idx });
                  }
                }}
                className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1 text-[11px] text-[#D8D2BE] hover:border-[#B89B62]"
              >
                SEEK
              </button>
            </div>
            <div className="font-mono-tech text-[10px] text-[#909B8C]">
              SAMPLING FREQ: <span className="text-[#D8D2BE]">{controls.samplingFrequencyDisplay} Hz</span> (FIXED NASA IMS)
            </div>
          </div>
        </div>

        {/* D. Toggle Switches */}
        <div className="grid grid-cols-2 gap-2 border-t border-[#53604E]/50 pt-3 sm:grid-cols-4">
          <ToggleSwitch
            label="AUTO REPLAY"
            checked={Boolean(session?.auto_replay)}
            onChange={(v) => onControlAction({ action: 'set_params', auto_replay: v })}
          />
          <ToggleSwitch
            label="AUTO SCALE"
            checked={controls.autoScale}
            onChange={(v) => onUpdateControls({ autoScale: v })}
          />
          <ToggleSwitch
            label="SHOW THRESHOLDS"
            checked={controls.showThresholds}
            onChange={(v) => onUpdateControls({ showThresholds: v })}
          />
          <ToggleSwitch
            label="SHOW GRID"
            checked={controls.showGrid}
            onChange={(v) => onUpdateControls({ showGrid: v })}
          />
          <ToggleSwitch
            label="FREQ SPECTRUM"
            checked={controls.showFreqSpectrum}
            onChange={(v) => onUpdateControls({ showFreqSpectrum: v })}
          />
          <ToggleSwitch
            label="ADV FEATURES"
            checked={controls.showAdvancedFeatures}
            onChange={(v) => onUpdateControls({ showAdvancedFeatures: v })}
          />
          <ToggleSwitch
            label="SOUND ALERTS"
            checked={controls.soundAlerts}
            onChange={(v) => onUpdateControls({ soundAlerts: v })}
          />
          <ToggleSwitch
            label="LIVE PREDICTION"
            checked={controls.livePrediction}
            onChange={(v) => onUpdateControls({ livePrediction: v })}
          />
        </div>
      </div>
    </InstrumentPanel>
  );
};
