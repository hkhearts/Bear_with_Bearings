import React from 'react';
import {
  Activity,
  Cpu,
  FolderClock,
  Gauge,
  HeartPulse,
  LayoutDashboard,
  Sliders,
  Timer,
} from 'lucide-react';
import type { NavSection, SessionSummary, SnapshotPayload, SystemStatus } from '../../types/lab';

interface LabLayoutProps {
  activeSection: NavSection;
  onSelectSection: (s: NavSection) => void;
  systemStatus: SystemStatus | null;
  session: SessionSummary | null;
  latestSnapshot: SnapshotPayload | null;
  wsConnected: boolean;
  error: string | null;
  onDismissError: () => void;
  children: React.ReactNode;
}

const NAV_ITEMS: { id: NavSection; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Laboratory Overview', icon: LayoutDashboard },
  { id: 'experiment', label: 'Experiment Setup', icon: Sliders },
  { id: 'simulator', label: 'Live Simulator', icon: Cpu },
  { id: 'vibration', label: 'Vibration Analysis', icon: Activity },
  { id: 'health', label: 'Bearing Health', icon: HeartPulse },
  { id: 'rul', label: 'RUL Prediction', icon: Timer },
  { id: 'history', label: 'Experiment History', icon: FolderClock },
  { id: 'diagnostics', label: 'System Diagnostics', icon: Gauge },
];

export const LabLayout: React.FC<LabLayoutProps> = ({
  activeSection,
  onSelectSection,
  systemStatus,
  session,
  latestSnapshot,
  wsConnected,
  error,
  onDismissError,
  children,
}) => {
  const simState = session?.state ?? 'IDLE';
  const isLive = simState === 'RUNNING' || simState === 'WARMING_UP';
  const isEstop = simState === 'EMERGENCY_STOP';

  return (
    <div className="lab-surface flex min-h-screen flex-col text-[#D8D2BE]">
      {/* Persistent Top Instrument Header */}
      <header className="sticky top-0 z-30 border-b border-[#53604E] bg-[#18211C]/95 px-4 py-2.5 backdrop-blur-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 rounded-[2px] border border-[#B89B62] bg-[#111713] px-2.5 py-1">
              <span
                className="inline-block h-2.5 w-2.5 rounded-full"
                style={{
                  backgroundColor: isEstop ? '#D65C52' : isLive ? '#A4D69B' : '#909B8C',
                  boxShadow: isLive ? '0 0 8px #A4D69B' : isEstop ? '0 0 8px #D65C52' : 'none',
                }}
              />
              <span className="font-heading text-base font-bold tracking-[0.16em] text-[#F0B94B]">
                BEARING LAB
              </span>
            </div>
            <div className="hidden sm:block">
              <div className="font-heading text-xs uppercase tracking-[0.12em] text-[#D8D2BE]">
                NASA IMS BEARING INTELLIGENCE & PREDICTIVE MAINTENANCE SIMULATOR
              </div>
              <div className="font-mono-tech text-[10px] text-[#909B8C]">
                EXP: {session?.experiment_name ?? '2nd_test'} | BEARING:{' '}
                {session?.bearing_name ?? 'Bearing_1'} (CH {session?.channels_1based?.join('&') ?? '1'})
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[11px]">
            {isLive && (
              <span className="flex items-center gap-1.5 rounded-[2px] border border-[#A4D69B] bg-[#1C3322] px-2 py-0.5 font-semibold text-[#A4D69B]">
                <span className="h-2 w-2 animate-pulse rounded-full bg-[#A4D69B]" />
                LIVE SIMULATION
              </span>
            )}
            <span className="rounded-[2px] border border-[#53604E] bg-[#111713] px-2 py-0.5">
              BUNDLE:{' '}
              <strong className={systemStatus?.model_bundle_loaded ? 'text-[#A4D69B]' : 'text-[#D65C52]'}>
                {systemStatus?.model_bundle_loaded ? 'LOADED' : 'MISSING'}
              </strong>
            </span>
            <span className="rounded-[2px] border border-[#53604E] bg-[#111713] px-2 py-0.5">
              BACKEND:{' '}
              <strong className="text-[#F0B94B]">
                {systemStatus?.execution_path ?? 'CHECKING'}
              </strong>{' '}
              ({systemStatus?.inference_device ?? '--'})
            </span>
            <span className="rounded-[2px] border border-[#53604E] bg-[#111713] px-2 py-0.5">
              STATE:{' '}
              <strong className={isEstop ? 'text-[#D65C52]' : 'text-[#D8D2BE]'}>{simState}</strong>
            </span>
          </div>
        </div>
      </header>

      {error && (
        <div className="flex items-center justify-between border-b border-[#D65C52] bg-[#461A16] px-4 py-1.5 font-mono-tech text-xs text-[#F7EAE8]">
          <span>ERROR: {error}</span>
          <button type="button" onClick={onDismissError} className="underline">
            DISMISS
          </button>
        </div>
      )}

      {/* Main Body: Left Navigation Rail + Central Workspace */}
      <div className="flex flex-1 flex-col md:flex-row">
        <aside className="w-full shrink-0 border-b border-[#53604E] bg-[#18211C] md:w-56 md:border-r md:border-b-0">
          <div className="border-b border-[#53604E]/50 px-3 py-2 font-heading text-[11px] uppercase tracking-[0.16em] text-[#B89B62]">
            LAB MENU
          </div>
          <nav className="flex flex-row gap-1 overflow-x-auto p-2 md:flex-col">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectSection(item.id)}
                  className={`flex shrink-0 items-center gap-2.5 rounded-[2px] border px-2.5 py-2 text-left text-xs transition-colors ${
                    active
                      ? 'border-[#B89B62] bg-[#24322A] text-[#F0B94B]'
                      : 'border-transparent bg-transparent text-[#D8D2BE] hover:border-[#53604E] hover:bg-[#202B24]'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span className="font-medium tracking-wide">{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Compact Keyboard Shortcuts Reference */}
          <div className="hidden border-t border-[#53604E]/50 p-3 font-mono-tech text-[10px] text-[#909B8C] md:block">
            <div className="mb-1 font-heading text-[11px] uppercase tracking-wider text-[#B89B62]">
              SHORTCUTS
            </div>
            <div>SPACE : PAUSE / RESUME</div>
            <div>RIGHT : NEXT SNAPSHOT</div>
            <div>LEFT  : PREV SNAPSHOT</div>
            <div>R     : RESET</div>
            <div>ESC   : STOP</div>
          </div>
        </aside>

        <main className="flex-1 overflow-x-hidden p-3 sm:p-4">{children}</main>
      </div>

      {/* Persistent Status Footer */}
      <footer className="border-t border-[#53604E] bg-[#18211C] px-4 py-1.5 font-mono-tech text-[11px] text-[#909B8C]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            DATASET: NASA IMS | ACTIVE EXP ID: {session?.experiment_id ?? '--'} | MODEL:{' '}
            {systemStatus?.model_version ?? '1.0.0'} | FS:{' '}
            {latestSnapshot?.sampling_rate_hz ?? systemStatus?.sampling_rate_hz ?? 20000} Hz
          </div>
          <div className="flex items-center gap-3">
            <span>
              API:{' '}
              <strong className={systemStatus?.backend_connected ? 'text-[#A4D69B]' : 'text-[#D65C52]'}>
                {systemStatus?.backend_connected ? 'CONNECTED' : 'OFFLINE'}
              </strong>
            </span>
            <span>
              WS STREAM:{' '}
              <strong className={wsConnected ? 'text-[#A4D69B]' : 'text-[#E49B47]'}>
                {wsConnected ? 'SYNCED' : 'RECONNECTING'}
              </strong>
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
};
