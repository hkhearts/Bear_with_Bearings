import React from 'react';

interface SevenSegmentRulProps {
  rulAvailable: boolean;
  predictedRulHours: number | null;
  visualSeconds: number | null;
  warmupRemaining: number;
  warmupRequired: number;
  showSeconds?: boolean;
  compact?: boolean;
}

export const SevenSegmentRul: React.FC<SevenSegmentRulProps> = ({
  rulAvailable,
  predictedRulHours,
  visualSeconds,
  warmupRemaining,
  warmupRequired,
  showSeconds = true,
  compact = false,
}) => {
  if (!rulAvailable || predictedRulHours === null) {
    return (
      <div className="recessed-well crt-scanlines flex flex-col items-center justify-center p-4 text-center">
        <span className="font-heading text-xs uppercase tracking-[0.18em] text-[#E49B47]">
          RUL CALCULATING
        </span>
        <div className="font-mono-tech mt-1 text-sm font-semibold text-[#F0B94B] amber-glow">
          WAITING FOR {warmupRequired} CHRONOLOGICAL SNAPSHOTS
        </div>
        <div className="font-mono-tech mt-2 text-xs text-[#909B8C]">
          WARM-UP REMAINING: <span className="text-[#D8D2BE]">{warmupRemaining}</span> / {warmupRequired}
        </div>
      </div>
    );
  }

  const displaySecs = Math.max(
    0,
    visualSeconds !== null ? visualSeconds : predictedRulHours * 3600
  );
  const hrs = Math.floor(displaySecs / 3600);
  const mins = Math.floor((displaySecs % 3600) / 60);
  const secs = Math.floor(displaySecs % 60);
  const isEol = predictedRulHours <= 0.5;

  const pad = (n: number) => String(n).padStart(2, '0');

  return (
    <div className="recessed-well crt-scanlines flex flex-col items-center justify-center px-4 py-3">
      <span className="font-heading text-[11px] uppercase tracking-[0.2em] text-[#909B8C]">
        ESTIMATED REMAINING USEFUL LIFE (GRU MODEL ESTIMATE)
      </span>
      <div
        className={`font-mono-tech mt-1.5 flex items-baseline gap-2 font-bold tracking-wider ${
          compact ? 'text-2xl sm:text-3xl' : 'text-4xl sm:text-5xl'
        } ${isEol ? 'text-[#D65C52] critical-glow' : 'text-[#F0B94B] amber-glow'}`}
      >
        <span>{pad(hrs)}</span>
        <span className="text-sm font-medium text-[#B89B62]">H</span>
        <span>{pad(mins)}</span>
        <span className="text-sm font-medium text-[#B89B62]">M</span>
        {showSeconds && (
          <>
            <span>{pad(secs)}</span>
            <span className="text-sm font-medium text-[#B89B62]">S</span>
          </>
        )}
      </div>
      <span className="font-mono-tech mt-1 text-[11px] text-[#909B8C]">
        {isEol
          ? 'PREDICTED END OF LIFE REACHED'
          : `LATEST MODEL OUTPUT: ${predictedRulHours.toFixed(2)} H (${(predictedRulHours * 60).toFixed(0)} MIN)`}
      </span>
    </div>
  );
};
