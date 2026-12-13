import React from 'react';

interface ToggleSwitchProps {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  description?: string;
}

export const ToggleSwitch: React.FC<ToggleSwitchProps> = ({
  label,
  checked,
  onChange,
  description,
}) => {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      title={description}
      onClick={() => onChange(!checked)}
      className="flex items-center justify-between gap-2 rounded-[2px] border border-[#3C4738] bg-[#141C17] px-2.5 py-1.5 text-left transition-colors hover:border-[#B89B62]"
    >
      <span className="font-mono-tech text-[11px] uppercase text-[#D8D2BE]">{label}</span>
      <span className="flex items-center gap-1.5">
        <span
          className="inline-block h-2 w-2 rounded-full"
          style={{
            backgroundColor: checked ? '#A4D69B' : '#3C4738',
            boxShadow: checked ? '0 0 6px #A4D69B' : 'none',
          }}
        />
        <span
          className={`relative inline-flex h-4 w-8 items-center rounded-[2px] border border-[#53604E] ${
            checked ? 'bg-[#2C4233]' : 'bg-[#0E1410]'
          }`}
        >
          <span
            className={`inline-block h-3 w-3 rounded-[1px] bg-[#B89B62] transition-transform ${
              checked ? 'translate-x-4' : 'translate-x-0.5'
            }`}
          />
        </span>
      </span>
    </button>
  );
};
