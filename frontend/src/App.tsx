import React, { useEffect, useState } from 'react';
import { LabLayout } from './components/layout/LabLayout';
import { useLabSession } from './hooks/useLabSession';
import { BearingHealthPage } from './pages/BearingHealth/BearingHealthPage';
import { DiagnosticsPage } from './pages/Diagnostics/DiagnosticsPage';
import { ExperimentHistoryPage } from './pages/ExperimentHistory/ExperimentHistoryPage';
import { ExperimentSetupPage } from './pages/ExperimentSetup/ExperimentSetupPage';
import { OverviewPage } from './pages/Overview/OverviewPage';
import { RULPredictionPage } from './pages/RULPrediction/RULPredictionPage';
import { SimulatorPage } from './pages/Simulator/SimulatorPage';
import { VibrationAnalysisPage } from './pages/VibrationAnalysis/VibrationAnalysisPage';
import type { NavSection } from './types/lab';

export const App: React.FC = () => {
  const [activeSection, setActiveSection] = useState<NavSection>('overview');
  const {
    systemStatus,
    inventory,
    session,
    latestSnapshot,
    history,
    alerts,
    wsConnected,
    loading,
    error,
    setError,
    controls,
    updateControlSettings,
    calibrateDisplay,
    initNewExperiment,
    sendControl,
    visualCountdownActive,
    setVisualCountdownActive,
    visualCountdownSeconds,
    resetVisualCountdown,
  } = useLabSession();

  // Global keyboard shortcuts (Space, ArrowRight, ArrowLeft, R, Escape) ignoring text inputs
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }

      if (e.code === 'Space') {
        e.preventDefault();
        const st = session?.state;
        if (st === 'RUNNING' || st === 'WARMING_UP') {
          sendControl({ action: 'pause' });
        } else if (st === 'PAUSED' || st === 'IDLE' || st === 'STOPPED') {
          sendControl({ action: st === 'PAUSED' ? 'resume' : 'start' });
        }
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        sendControl({ action: 'next' });
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        sendControl({ action: 'prev' });
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        sendControl({ action: 'reset' });
      } else if (e.code === 'Escape') {
        e.preventDefault();
        sendControl({ action: 'stop' });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [session?.state, sendControl]);

  if (loading && !systemStatus) {
    return (
      <div className="lab-surface flex min-h-screen items-center justify-center">
        <div className="instrument-panel p-6 text-center font-mono-tech text-xs">
          <div className="font-heading text-lg font-bold tracking-[0.2em] text-[#F0B94B]">
            BEARING LAB
          </div>
          <div className="mt-2 text-[#A4D69B]">
            INITIALIZING LABORATORY BACKEND & LOADING MODEL BUNDLE...
          </div>
        </div>
      </div>
    );
  }

  return (
    <LabLayout
      activeSection={activeSection}
      onSelectSection={setActiveSection}
      systemStatus={systemStatus}
      session={session}
      latestSnapshot={latestSnapshot}
      wsConnected={wsConnected}
      error={error}
      onDismissError={() => setError(null)}
    >
      {activeSection === 'overview' && (
        <OverviewPage
          systemStatus={systemStatus}
          session={session}
          snapshot={latestSnapshot}
          history={history}
          alerts={alerts}
          visualCountdownSeconds={visualCountdownSeconds}
          onNavigateExperiment={() => setActiveSection('experiment')}
          onNavigateSimulator={() => setActiveSection('simulator')}
        />
      )}

      {activeSection === 'experiment' && (
        <ExperimentSetupPage
          inventory={inventory}
          systemStatus={systemStatus}
          session={session}
          onStartExperiment={async (params) => {
            await initNewExperiment(params);
            setActiveSection('simulator');
          }}
        />
      )}

      {activeSection === 'simulator' && (
        <SimulatorPage
          systemStatus={systemStatus}
          session={session}
          snapshot={latestSnapshot}
          alerts={alerts}
          controls={controls}
          visualCountdownSeconds={visualCountdownSeconds}
          onUpdateControls={updateControlSettings}
          onCalibrateDisplay={calibrateDisplay}
          onControlAction={sendControl}
        />
      )}

      {activeSection === 'vibration' && (
        <VibrationAnalysisPage
          snapshot={latestSnapshot}
          history={history}
          systemStatus={systemStatus}
          controls={controls}
        />
      )}

      {activeSection === 'health' && (
        <BearingHealthPage snapshot={latestSnapshot} history={history} />
      )}

      {activeSection === 'rul' && (
        <RULPredictionPage
          session={session}
          snapshot={latestSnapshot}
          history={history}
          visualCountdownActive={visualCountdownActive}
          visualCountdownSeconds={visualCountdownSeconds}
          onToggleCountdown={setVisualCountdownActive}
          onResetCountdown={resetVisualCountdown}
        />
      )}

      {activeSection === 'history' && <ExperimentHistoryPage session={session} />}

      {activeSection === 'diagnostics' && (
        <DiagnosticsPage systemStatus={systemStatus} wsConnected={wsConnected} />
      )}
    </LabLayout>
  );
};

export default App;
