import React, { useCallback, useRef } from 'react';

interface RotaryDialProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  decimals?: number;
  onChange: (nextValue: number) => void;
}

export const RotaryDial: React.FC<RotaryDialProps> = ({
  label,
  value,
  min,
  max,
  step = 0.1,
  unit = '',
  decimals = 2,
  onChange,
}) => {
  const dragRef = useRef<{ startY: number; startVal: number } | null>(null);
  const clamped = Math.max(min, Math.min(max, value));
  const norm = (clamped - min) / Math.max(1e-9, max - min);
  const angle = -135 + norm * 270;

  const commit = useCallback(
    (raw: number) => {
      const snapped = Math.round(raw / step) * step;
      const bounded = Math.max(min, Math.min(max, Number(snapped.toFixed(4))));
      onChange(bounded);
    },
    [min, max, step, onChange]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { startY: e.clientY, startVal: clamped };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    const dy = dragRef.current.startY - e.clientY;
    const range = max - min;
    commit(dragRef.current.startVal + (dy / 120) * range);
  };

  const handlePointerUp = () => {
    dragRef.current = null;
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
      e.preventDefault();
      commit(clamped + step);
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
      e.preventDefault();
      commit(clamped - step);
    }
  };

  return (
    <div className="flex flex-col items-center gap-1.5 select-none">
      <div
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={clamped}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onKeyDown={handleKeyDown}
        title={`${label}: drag vertically or use arrow keys`}
        className="relative flex h-16 w-16 cursor-ns-resize items-center justify-center rounded-full focus:outline-none focus:ring-1 focus:ring-[#F0B94B]"
      >
        <svg viewBox="0 0 80 80" className="h-full w-full">
          {/* Calibration ticks */}
          {Array.from({ length: 11 }).map((_, idx) => {
            const deg = -135 + (idx / 10) * 270 - 90;
            const rad = (deg * Math.PI) / 180;
            const x1 = 40 + Math.cos(rad) * 31;
            const y1 = 40 + Math.sin(rad) * 31;
            const x2 = 40 + Math.cos(rad) * 36;
            const y2 = 40 + Math.sin(rad) * 36;
            return <line key={idx} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#909B8C" strokeWidth="1.2" />;
          })}
          {/* Outer brass ring */}
          <circle cx="40" cy="40" r="26" fill="#18211C" stroke="#B89B62" strokeWidth="2" />
          <circle cx="40" cy="40" r="20" fill="#232E27" stroke="#53604E" strokeWidth="1" />
          {/* Rotating indicator */}
          <g transform={`rotate(${angle} 40 40)`}>
            <line x1="40" y1="40" x2="40" y2="17" stroke="#F0B94B" strokeWidth="2.5" strokeLinecap="round" />
            <circle cx="40" cy="40" r="5" fill="#B89B62" />
          </g>
        </svg>
      </div>
      <span className="font-heading text-[11px] uppercase tracking-wider text-[#909B8C]">
        {label}
      </span>
      <span className="font-mono-tech rounded border border-[#3C4738] bg-[#0E1410] px-1.5 py-0.5 text-[11px] text-[#F0B94B]">
        {clamped.toFixed(decimals)}{unit ? ` ${unit}` : ''}
      </span>
    </div>
  );
};
