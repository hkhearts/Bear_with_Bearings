import React, { useState } from 'react';
import type { SimulationState, SnapshotPayload, SystemStatus } from '../../types/lab';

interface BearingTestRigProps {
  state: SimulationState;
  snapshot: SnapshotPayload | null;
  systemStatus: SystemStatus | null;
  vibSensitivity: number;
  onEmergencyStop?: () => void;
}

type InspectTarget = 'motor' | 'bearing' | 'sensor' | 'daq' | null;

export const BearingTestRig: React.FC<BearingTestRigProps> = ({
  state,
  snapshot,
  systemStatus,
  vibSensitivity,
  onEmergencyStop,
}) => {
  const [inspecting, setInspecting] = useState<InspectTarget>(null);

  const isRunning = state === 'RUNNING' || state === 'WARMING_UP';
  const isWarning =
    snapshot?.inference.current_status === 'WARNING' ||
    snapshot?.inference.current_status === 'CRITICAL';
  const isCritical =
    snapshot?.inference.current_status === 'CRITICAL' ||
    snapshot?.machine_condition === 'END OF LIFE';

  const rms = snapshot?.inference.rms ?? 0.075;
  const kurtosis = snapshot?.inference.kurtosis ?? 0.4;
  const healthIndex = snapshot?.inference.health_index ?? 100;
  const rpm = snapshot?.nominal_rpm ?? systemStatus?.nominal_rpm ?? 2000;
  const speed = snapshot?.playback_speed ?? 1;

  // Vibration animation intensity derived directly from measured RMS & sensitivity knob
  const vibPx = isRunning
    ? Math.min(4.5, Math.max(0.35, (rms / 0.12) * vibSensitivity * 1.1))
    : 0;
  const spinDurationSec = Math.max(0.18, 1.4 / Math.sqrt(Math.max(0.25, speed) * (rpm / 2000)));

  const lamps = [
    { label: 'POWER', on: Boolean(systemStatus?.backend_connected), color: '#A4D69B' },
    { label: 'MOTOR ACTIVE', on: isRunning, color: '#A4D69B' },
    { label: 'SENSOR CONNECTED', on: Boolean(snapshot), color: '#A4D69B' },
    { label: 'DATA ACQUISITION', on: isRunning || Boolean(snapshot), color: '#F0B94B' },
    { label: 'AI INFERENCE', on: Boolean(systemStatus?.model_bundle_loaded && snapshot), color: '#A4D69B' },
    { label: 'BEARING WARNING', on: isWarning, color: isCritical ? '#D65C52' : '#E49B47' },
  ];

  const activeBearingLabel = snapshot?.bearing_name?.replace('_', ' ') ?? 'Bearing 1';
  const activeChannels = snapshot?.channels_1based?.join(' & ') ?? '1';

  return (
    <div className="space-y-2.5">
      {/* Status Lamps Bar */}
      <div className="recessed-well flex flex-wrap items-center justify-between gap-2 px-3 py-2">
        <div className="flex flex-wrap items-center gap-3">
          {lamps.map((lamp) => (
            <div key={lamp.label} className="flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-2.5 rounded-full border border-[#111713]"
                style={{
                  backgroundColor: lamp.on ? lamp.color : '#2B352E',
                  boxShadow: lamp.on ? `0 0 8px ${lamp.color}` : 'none',
                }}
              />
              <span className="font-mono-tech text-[10px] tracking-wider text-[#D8D2BE]">
                {lamp.label}
              </span>
            </div>
          ))}
        </div>
        <span className="font-mono-tech text-[11px] text-[#B89B62]">
          REXNORD ZA-2115 RIG | {rpm.toFixed(0)} RPM (NOMINAL)
        </span>
      </div>

      {/* Interactive Layered SVG Apparatus */}
      <div className="recessed-well relative overflow-hidden p-2">
        <svg viewBox="0 0 820 270" className="w-full h-auto select-none">
          <defs>
            <linearGradient id="steelGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#6D766D" />
              <stop offset="45%" stopColor="#A9B2A8" />
              <stop offset="100%" stopColor="#464E46" />
            </linearGradient>
            <linearGradient id="motorBody" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#35443A" />
              <stop offset="50%" stopColor="#4A5C50" />
              <stop offset="100%" stopColor="#232E27" />
            </linearGradient>
            <linearGradient id="brassHousing" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#C8AC70" />
              <stop offset="55%" stopColor="#997E49" />
              <stop offset="100%" stopColor="#604F2C" />
            </linearGradient>
          </defs>

          {/* Heavy cast-iron laboratory bench baseplate */}
          <rect x="20" y="218" width="780" height="24" rx="2" fill="#1C241F" stroke="#53604E" strokeWidth="1.5" />
          <line x1="20" y1="226" x2="800" y2="226" stroke="#3C4738" strokeWidth="1" />
          {[55, 195, 345, 495, 645, 765].map((bx) => (
            <rect key={bx} x={bx} y="214" width="12" height="6" fill="#7D867C" stroke="#111713" />
          ))}

          {/* Electric Drive Motor (Clickable) */}
          <g
            className="cursor-pointer transition-opacity hover:opacity-90"
            onClick={() => setInspecting(inspecting === 'motor' ? null : 'motor')}
          >
            <rect x="42" y="106" width="146" height="112" rx="3" fill="url(#motorBody)" stroke="#53604E" strokeWidth="1.8" />
            {/* Cooling fins */}
            {[118, 130, 142, 154, 166, 178, 190, 202].map((fy) => (
              <line key={fy} x1="54" y1={fy} x2="174" y2={fy} stroke="#232E27" strokeWidth="3" />
            ))}
            <rect x="78" y="88" width="46" height="18" fill="#2A362E" stroke="#53604E" />
            <text x="115" y="165" textAnchor="middle" fill="#D8D2BE" fontSize="11" fontFamily="Barlow Condensed, sans-serif" letterSpacing="1.5">
              AC DRIVE MOTOR
            </text>
            <text x="115" y="181" textAnchor="middle" fill={isRunning ? '#A4D69B' : '#909B8C'} fontSize="10" fontFamily="JetBrains Mono, monospace">
              {isRunning ? `${rpm.toFixed(0)} RPM` : 'STANDBY'}
            </text>
          </g>

          {/* Drive Coupling & Rotating Shaft */}
          <rect x="188" y="138" width="24" height="44" rx="2" fill="#5D665C" stroke="#2D362F" />
          <rect x="212" y="148" width="380" height="24" fill="url(#steelGrad)" stroke="#2E362F" strokeWidth="1.2" />

          {/* Animated Shaft Rotation Marker Stripes */}
          {isRunning && (
            <g>
              {[230, 285, 340, 395, 450, 505, 555].map((sx) => (
                <line
                  key={sx}
                  x1={sx}
                  y1="149"
                  x2={sx + 10}
                  y2="171"
                  stroke="#2B352D"
                  strokeWidth="2.5"
                  opacity="0.65"
                >
                  <animateTransform
                    attributeName="transform"
                    type="translate"
                    values="0 0; 18 0; 0 0"
                    dur={`${spinDurationSec}s`}
                    repeatCount="indefinite"
                  />
                </line>
              ))}
            </g>
          )}

          {/* Hydraulic / Spring Radial Load (6000 lbs IMS specification) */}
          <rect x="330" y="54" width="136" height="22" rx="2" fill="#2A352E" stroke="#53604E" />
          <text x="398" y="69" textAnchor="middle" fill="#B89B62" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            RADIAL LOAD: 6,000 LBS
          </text>
          <line x1="364" y1="76" x2="364" y2="122" stroke="#7E887D" strokeWidth="5" />
          <line x1="432" y1="76" x2="432" y2="122" stroke="#7E887D" strokeWidth="5" />

          {/* Four Bearing Housings along Shaft (Active Bearing highlighted) */}
          {[
            { name: 'Bearing 1', x: 252, key: 'Bearing_1' },
            { name: 'Bearing 2', x: 344, key: 'Bearing_2' },
            { name: 'Bearing 3', x: 420, key: 'Bearing_3' },
            { name: 'Bearing 4', x: 512, key: 'Bearing_4' },
          ].map((b) => {
            const isActive = (snapshot?.bearing_name ?? 'Bearing_1') === b.key;
            const ringColor = isActive
              ? isCritical
                ? '#D65C52'
                : isWarning
                  ? '#E49B47'
                  : '#A4D69B'
              : '#53604E';

            return (
              <g
                key={b.key}
                className={isActive && isRunning ? 'animate-rig-vibrate cursor-pointer' : 'cursor-pointer'}
                style={
                  isActive
                    ? ({
                        '--vib-amp': `${vibPx}px`,
                        '--vib-period': `${Math.max(0.08, 0.22 - vibPx * 0.025)}s`,
                      } as React.CSSProperties)
                    : undefined
                }
                onClick={() => setInspecting(inspecting === 'bearing' ? null : 'bearing')}
              >
                <rect
                  x={b.x}
                  y="114"
                  width="54"
                  height="104"
                  rx="2"
                  fill={isActive ? '#26342B' : '#1E2822'}
                  stroke={ringColor}
                  strokeWidth={isActive ? 2.2 : 1.3}
                />
                {/* Spinning Bearing Race & Rollers */}
                <circle
                  cx={b.x + 27}
                  cy="160"
                  r="20"
                  fill="#141B17"
                  stroke={isActive ? 'url(#brassHousing)' : '#637060'}
                  strokeWidth="3"
                />
                <g
                  style={{
                    transformOrigin: `${b.x + 27}px 160px`,
                    animation: isRunning ? `shaft-spin ${spinDurationSec}s linear infinite` : 'none',
                  }}
                >
                  {[0, 60, 120, 180, 240, 300].map((deg) => {
                    const rad = (deg * Math.PI) / 180;
                    return (
                      <circle
                        key={deg}
                        cx={b.x + 27 + Math.cos(rad) * 14}
                        cy={160 + Math.sin(rad) * 14}
                        r="3.2"
                        fill={isActive ? '#F0B94B' : '#909B8C'}
                      />
                    );
                  })}
                </g>
                <circle cx={b.x + 27} cy="160" r="8" fill="#8C968B" stroke="#111713" />
                <text
                  x={b.x + 27}
                  y="209"
                  textAnchor="middle"
                  fill={isActive ? '#D8D2BE' : '#909B8C'}
                  fontSize="9"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {b.name}
                </text>
              </g>
            );
          })}

          {/* PCB 353B33 ICP Accelerometer Mounted on Active Bearing (Clickable) */}
          {(() => {
            const activeIdx =
              snapshot?.bearing_name === 'Bearing_3'
                ? 447
                : snapshot?.bearing_name === 'Bearing_4'
                  ? 539
                  : 279;
            return (
              <g>
                <g
                  className="cursor-pointer"
                  onClick={() => setInspecting(inspecting === 'sensor' ? null : 'sensor')}
                >
                  <rect
                    x={activeIdx - 9}
                    y="88"
                    width="18"
                    height="26"
                    rx="1"
                    fill="url(#brassHousing)"
                    stroke="#F0B94B"
                    strokeWidth="1.4"
                  />
                  <line x1={activeIdx} y1="88" x2={activeIdx} y2="42" stroke="#E49B47" strokeWidth="2" />
                  <circle cx={activeIdx} cy="88" r="3" fill="#F0B94B" />
                  <text
                    x={activeIdx}
                    y="34"
                    textAnchor="middle"
                    fill="#F0B94B"
                    fontSize="9.5"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    ICP ACCEL (CH {activeChannels})
                  </text>
                </g>
                {/* Coaxial Signal Cable to NI DAQ 6062E */}
                <path
                  d={`M ${activeIdx} 42 L 620 42 L 620 116`}
                  fill="none"
                  stroke={isRunning ? '#A4D69B' : '#B89B62'}
                  strokeWidth="2"
                  strokeDasharray={isRunning ? '6 4' : 'none'}
                />
              </g>
            );
          })()}

          {/* NI DAQ 6062E Data Acquisition & AI Unit (Clickable) */}
          <g
            className="cursor-pointer"
            onClick={() => setInspecting(inspecting === 'daq' ? null : 'daq')}
          >
            <rect x="595" y="116" width="195" height="102" rx="3" fill="#18211C" stroke="#B89B62" strokeWidth="1.6" />
            <text x="692" y="135" textAnchor="middle" fill="#B89B62" fontSize="10.5" fontFamily="Barlow Condensed, sans-serif" letterSpacing="1.2">
              NI DAQ 6062E / AI MODULE
            </text>
            <rect x="610" y="144" width="165" height="44" rx="2" fill="#0B100D" stroke="#3C4738" />
            <text x="618" y="160" fill="#A4D69B" fontSize="10" fontFamily="JetBrains Mono, monospace">
              RMS: {rms.toFixed(4)} g | KURT: {kurtosis.toFixed(2)}
            </text>
            <text x="618" y="177" fill="#F0B94B" fontSize="10" fontFamily="JetBrains Mono, monospace">
              HI: {healthIndex.toFixed(1)} | {snapshot?.inference.current_status ?? 'READY'}
            </text>
            {/* Physical E-Stop Button on Apparatus */}
            <g
              onClick={(e) => {
                e.stopPropagation();
                onEmergencyStop?.();
              }}
              className="cursor-pointer"
            >
              <rect x="610" y="195" width="76" height="16" rx="2" fill="#7C2520" stroke="#D65C52" />
              <text x="648" y="206" textAnchor="middle" fill="#D8D2BE" fontSize="8.5" fontFamily="JetBrains Mono, monospace">
                E-STOP
              </text>
            </g>
            <text x="735" y="206" textAnchor="middle" fill="#909B8C" fontSize="8.5" fontFamily="JetBrains Mono, monospace">
              20 kHz / 20480
            </text>
          </g>
        </svg>

        {/* Interactive Click Inspection Drawer */}
        {inspecting && (
          <div className="mt-2 border-t border-[#53604E] bg-[#141C17] px-3 py-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-heading uppercase tracking-wider text-[#B89B62]">
                INSPECTION: {inspecting.toUpperCase()}
              </span>
              <button
                type="button"
                onClick={() => setInspecting(null)}
                className="font-mono-tech text-[11px] text-[#909B8C] hover:text-[#D8D2BE]"
              >
                [CLOSE]
              </button>
            </div>
            {inspecting === 'bearing' && (
              <div className="font-mono-tech mt-1 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                <div>ACTIVE: <span className="text-[#D8D2BE]">{activeBearingLabel}</span></div>
                <div>TYPE: <span className="text-[#D8D2BE]">Rexnord ZA-2115</span></div>
                <div>HEALTH INDEX: <span className="text-[#A4D69B]">{healthIndex.toFixed(2)}</span></div>
                <div>STATUS: <span className="text-[#F0B94B]">{snapshot?.machine_condition ?? 'IDLE'}</span></div>
              </div>
            )}
            {inspecting === 'sensor' && (
              <div className="font-mono-tech mt-1 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                <div>MODEL: <span className="text-[#D8D2BE]">PCB 353B33 ICP</span></div>
                <div>CHANNEL(S): <span className="text-[#D8D2BE]">{activeChannels}</span></div>
                <div>SAMPLING: <span className="text-[#D8D2BE]">{snapshot?.sampling_rate_hz ?? 20000} Hz</span></div>
                <div>SNAPSHOT LEN: <span className="text-[#D8D2BE]">{snapshot?.samples_per_snapshot ?? 20480}</span></div>
              </div>
            )}
            {inspecting === 'motor' && (
              <div className="font-mono-tech mt-1 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                <div>DRIVE: <span className="text-[#D8D2BE]">AC Coupled Belt</span></div>
                <div>NOMINAL SPEED: <span className="text-[#D8D2BE]">{rpm.toFixed(0)} RPM</span></div>
                <div>RADIAL LOAD: <span className="text-[#D8D2BE]">6,000 lbs</span></div>
                <div>STATE: <span className="text-[#A4D69B]">{state}</span></div>
              </div>
            )}
            {inspecting === 'daq' && (
              <div className="font-mono-tech mt-1 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                <div>CARD: <span className="text-[#D8D2BE]">NI DAQ 6062E</span></div>
                <div>DEVICE: <span className="text-[#D8D2BE]">{systemStatus?.inference_device ?? 'N/A'}</span></div>
                <div>LATENCY: <span className="text-[#D8D2BE]">{snapshot?.inference.inference_latency_ms ?? '--'} ms</span></div>
                <div>MODEL VER: <span className="text-[#D8D2BE]">{systemStatus?.model_version ?? '1.0.0'}</span></div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
