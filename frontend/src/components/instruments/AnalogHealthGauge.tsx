import React from 'react';

interface AnalogHealthGaugeProps {
  healthIndex: number | null | undefined;
  status?: string;
}

export const AnalogHealthGauge: React.FC<AnalogHealthGaugeProps> = ({
  healthIndex,
  status = 'HEALTHY',
}) => {
  const valid = healthIndex !== null && healthIndex !== undefined && Number.isFinite(healthIndex);
  const clamped = valid ? Math.max(0, Math.min(100, healthIndex as number)) : 0;
  // Sweep from -130 deg (0 = EOL) to +130 deg (100 = Healthy)
  const angleDeg = -130 + (clamped / 100) * 260;

  const statusColor =
    status === 'CRITICAL' || status === 'END OF LIFE'
      ? '#D65C52'
      : status === 'WARNING'
        ? '#E49B47'
        : '#A4D69B';

  const ticks = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];

  return (
    <div className="recessed-well flex flex-col items-center justify-center p-3">
      <svg viewBox="0 0 220 165" className="w-full max-w-[215px]">
        {/* Outer brass bezel */}
        <circle cx="110" cy="102" r="78" fill="#141B17" stroke="#B89B62" strokeWidth="2.5" />
        <circle cx="110" cy="102" r="72" fill="none" stroke="#3C4738" strokeWidth="1" />

        {/* Zone arcs (0..20 red, 20..60 amber, 60..100 phosphor green) */}
        <path
          d="M 48.5 148.5 A 74 74 0 0 1 39.2 79.4"
          fill="none"
          stroke="#D65C52"
          strokeWidth="5"
          opacity="0.7"
        />
        <path
          d="M 39.2 79.4 A 74 74 0 0 1 135.2 32.5"
          fill="none"
          stroke="#E49B47"
          strokeWidth="5"
          opacity="0.65"
        />
        <path
          d="M 135.2 32.5 A 74 74 0 0 1 171.5 148.5"
          fill="none"
          stroke="#A4D69B"
          strokeWidth="5"
          opacity="0.75"
        />

        {/* Calibration ticks */}
        {ticks.map((val) => {
          const deg = -130 + (val / 100) * 260 - 90;
          const rad = (deg * Math.PI) / 180;
          const x1 = 110 + Math.cos(rad) * 58;
          const y1 = 102 + Math.sin(rad) * 58;
          const x2 = 110 + Math.cos(rad) * 67;
          const y2 = 102 + Math.sin(rad) * 67;
          const tx = 110 + Math.cos(rad) * 47;
          const ty = 102 + Math.sin(rad) * 47 + 3;
          return (
            <g key={val}>
              <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#D8D2BE" strokeWidth={val % 20 === 0 ? 1.8 : 1} />
              {val % 20 === 0 && (
                <text
                  x={tx}
                  y={ty}
                  textAnchor="middle"
                  fill="#909B8C"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {val}
                </text>
              )}
            </g>
          );
        })}

        <text
          x="110"
          y="78"
          textAnchor="middle"
          fill="#909B8C"
          fontSize="7.5"
          letterSpacing="1.5"
          fontFamily="Barlow Condensed, sans-serif"
        >
          AE HEALTH INDEX
        </text>

        {/* Moving needle */}
        <g
          transform={`rotate(${angleDeg} 110 102)`}
          style={{ transition: 'transform 280ms cubic-bezier(0.22, 1, 0.36, 1)' }}
        >
          <polygon points="108,108 112,108 110.8,38 109.2,38" fill="#F0B94B" />
        </g>
        <circle cx="110" cy="102" r="7" fill="#B89B62" stroke="#111713" strokeWidth="2" />

        {/* Digital sub-readout */}
        <rect x="74" y="126" width="72" height="24" rx="2" fill="#0B100D" stroke="#53604E" />
        <text
          x="110"
          y="142"
          textAnchor="middle"
          fill={statusColor}
          fontSize="13.5"
          fontWeight="700"
          fontFamily="JetBrains Mono, monospace"
        >
          {valid ? clamped.toFixed(1) : '--.-'}
        </text>
      </svg>
    </div>
  );
};
