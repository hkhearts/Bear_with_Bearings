import React from 'react';
import type { AlertEvent, ThresholdConfig } from '../../types/lab';
import { InstrumentPanel } from '../laboratory/InstrumentPanel';

interface AlertMonitorProps {
  alerts: AlertEvent[];
  currentStatus: string;
  thresholds: ThresholdConfig | null;
}

export const AlertMonitor: React.FC<AlertMonitorProps> = ({
  alerts,
  currentStatus,
  thresholds,
}) => {
  const isCrit = currentStatus === 'CRITICAL' || currentStatus === 'END OF LIFE';
  const isWarn = currentStatus === 'WARNING';

  return (
    <InstrumentPanel
      title="INDUSTRIAL ALERT MONITOR"
      subtitle={`HYSTERESIS=${thresholds?.hysteresis_count ?? 3} SNAPSHOTS`}
      rightBadge={
        <div className="flex items-center gap-2">
          <span
            className={`font-mono-tech rounded-[2px] border px-2 py-0.5 text-[10px] font-bold ${
              isCrit
                ? 'border-[#D65C52] bg-[#5E1E19] text-[#F7EAE8]'
                : isWarn
                  ? 'border-[#E49B47] bg-[#463218] text-[#F0B94B]'
                  : 'border-[#53604E] bg-[#18281D] text-[#A4D69B]'
            }`}
          >
            {currentStatus}
          </span>
        </div>
      }
    >
      {thresholds && (
        <div className="recessed-well mb-2.5 grid grid-cols-2 gap-2 px-2.5 py-1.5 font-mono-tech text-[11px] sm:grid-cols-4">
          <div>
            WARN RMS: <span className="text-[#E49B47]">{thresholds.warning_rms.toFixed(4)} g</span>
          </div>
          <div>
            CRIT RMS: <span className="text-[#D65C52]">{thresholds.critical_rms.toFixed(4)} g</span>
          </div>
          <div>
            WARN KURT: <span className="text-[#E49B47]">{thresholds.warning_kurtosis.toFixed(3)}</span>
          </div>
          <div>
            CRIT KURT: <span className="text-[#D65C52]">{thresholds.critical_kurtosis.toFixed(3)}</span>
          </div>
        </div>
      )}

      <div className="recessed-well max-h-52 overflow-y-auto divide-y divide-[#3C4738]/60">
        {alerts.length === 0 ? (
          <div className="font-mono-tech p-3 text-center text-xs text-[#909B8C]">
            NO THRESHOLD TRANSITIONS RECORDED IN CURRENT SESSION
          </div>
        ) : (
          alerts.map((al, i) => {
            const badgeStyle =
              al.classification === 'CRITICAL'
                ? 'text-[#D65C52] border-[#D65C52]/70 bg-[#5E1E19]/60'
                : al.classification === 'WARNING'
                  ? 'text-[#E49B47] border-[#E49B47]/70 bg-[#463218]/60'
                  : 'text-[#A4D69B] border-[#A4D69B]/70 bg-[#1B3322]/60';
            return (
              <div key={`${al.snapshot_index}-${i}`} className="flex flex-col gap-1 px-2.5 py-2 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className={`font-mono-tech rounded-[2px] border px-1.5 py-0.5 text-[10px] font-semibold ${badgeStyle}`}>
                      {al.classification}
                    </span>
                    <span className="font-mono-tech text-[11px] text-[#D8D2BE]">
                      SNAP #{al.snapshot_index}
                    </span>
                  </div>
                  <span className="font-mono-tech text-[10px] text-[#909B8C]">
                    {al.event_timestamp.replace('T', ' ')}
                  </span>
                </div>
                <div className="font-mono-tech text-[11px] text-[#909B8C]">
                  {al.trigger_reason} (HI={al.health_index.toFixed(1)})
                </div>
              </div>
            );
          })
        )}
      </div>
    </InstrumentPanel>
  );
};
