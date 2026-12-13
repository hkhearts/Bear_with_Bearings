import React from 'react';

interface InstrumentPanelProps {
  title: string;
  subtitle?: string;
  rightBadge?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

export const InstrumentPanel: React.FC<InstrumentPanelProps> = ({
  title,
  subtitle,
  rightBadge,
  children,
  className = '',
}) => {
  return (
    <section className={`instrument-panel relative p-3.5 ${className}`}>
      {/* Corner micro screws */}
      <span className="pointer-events-none absolute top-1.5 left-1.5 h-1.5 w-1.5 rounded-full border border-[#53604E] bg-[#161E19]" />
      <span className="pointer-events-none absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full border border-[#53604E] bg-[#161E19]" />
      <span className="pointer-events-none absolute bottom-1.5 left-1.5 h-1.5 w-1.5 rounded-full border border-[#53604E] bg-[#161E19]" />
      <span className="pointer-events-none absolute bottom-1.5 right-1.5 h-1.5 w-1.5 rounded-full border border-[#53604E] bg-[#161E19]" />

      <header className="mb-2.5 flex items-center justify-between border-b border-[#53604E]/60 pb-1.5 px-1">
        <div className="flex items-baseline gap-2.5">
          <h2 className="font-heading text-sm font-semibold uppercase tracking-[0.12em] text-[#D8D2BE]">
            {title}
          </h2>
          {subtitle && (
            <span className="font-mono-tech text-[11px] text-[#909B8C]">{subtitle}</span>
          )}
        </div>
        {rightBadge && <div className="flex items-center gap-2">{rightBadge}</div>}
      </header>

      <div>{children}</div>
    </section>
  );
};
