import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { LabChart } from '../../components/charts/LabChart';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import { apiUrl, labApi } from '../../services/api';
import type { HistoryPoint, SessionSummary } from '../../types/lab';

interface ExperimentHistoryPageProps {
  session: SessionSummary | null;
}

export const ExperimentHistoryPage: React.FC<ExperimentHistoryPageProps> = ({ session }) => {
  const [savedList, setSavedList] = useState<Record<string, unknown>[]>([]);
  const [selectedExp, setSelectedExp] = useState<Record<string, unknown> | null>(null);
  const [notes, setNotes] = useState('');
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await labApi.listHistory();
      setSavedList(res.experiments ?? []);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleSaveCurrent = async () => {
    if (!session?.session_id) return;
    try {
      const saved = await labApi.saveExperiment(session.session_id, notes);
      setStatusMsg(`Saved experiment ${saved.experiment_id}`);
      setNotes('');
      await refresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Save failed');
    }
  };

  const handleOpen = async (expId: string) => {
    try {
      const detail = await labApi.getSavedExperiment(expId);
      setSelectedExp(detail);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Load failed');
    }
  };

  const selectedHistory = (selectedExp?.history as HistoryPoint[] | undefined) ?? [];

  const detailOption = useMemo(() => {
    return {
      backgroundColor: 'transparent',
      grid: { top: 24, right: 48, bottom: 28, left: 48 },
      tooltip: { trigger: 'axis' as const },
      legend: { data: ['Health Index', 'Predicted RUL (h)'], textStyle: { color: '#D8D2BE', fontSize: 10 }, top: 0 },
      xAxis: {
        type: 'category' as const,
        data: selectedHistory.map((h) => h.snapshot_index),
        axisLabel: { color: '#909B8C', fontSize: 10 },
      },
      yAxis: [
        { type: 'value' as const, min: 0, max: 100, name: 'HI', axisLabel: { color: '#A4D69B', fontSize: 10 } },
        { type: 'value' as const, min: 0, name: 'RUL (h)', axisLabel: { color: '#F0B94B', fontSize: 10 }, splitLine: { show: false } },
      ],
      series: [
        {
          name: 'Health Index',
          type: 'line' as const,
          yAxisIndex: 0,
          data: selectedHistory.map((h) => h.health_index),
          showSymbol: false,
          lineStyle: { color: '#A4D69B', width: 2 },
        },
        {
          name: 'Predicted RUL (h)',
          type: 'line' as const,
          yAxisIndex: 1,
          data: selectedHistory.map((h) => h.predicted_rul_hours),
          showSymbol: false,
          lineStyle: { color: '#F0B94B', width: 1.8 },
        },
      ],
    };
  }, [selectedHistory]);

  return (
    <div className="space-y-4">
      <InstrumentPanel
        title="SAVE CURRENT EXPERIMENT RUN"
        subtitle={session?.experiment_id ?? '--'}
      >
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            placeholder="Optional engineering observation notes..."
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            className="font-mono-tech min-w-[240px] flex-1 rounded-[2px] border border-[#53604E] bg-[#111713] px-2.5 py-1.5 text-xs text-[#D8D2BE]"
          />
          <button
            type="button"
            onClick={handleSaveCurrent}
            className="font-mono-tech rounded-[2px] border border-[#B89B62] bg-[#2D2619] px-3 py-1.5 text-xs font-semibold text-[#F0B94B]"
          >
            SAVE TO REPOSITORY
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-3 py-1.5 text-xs text-[#D8D2BE]"
          >
            PRINT / PDF REPORT
          </button>
        </div>
        {statusMsg && (
          <div className="font-mono-tech mt-2 text-xs text-[#A4D69B]">{statusMsg}</div>
        )}
      </InstrumentPanel>

      <InstrumentPanel title="SAVED EXPERIMENT ARCHIVE" subtitle={`${savedList.length} RECORD(S)`}>
        <div className="recessed-well overflow-x-auto">
          <table className="w-full text-left font-mono-tech text-[11px]">
            <thead className="border-b border-[#53604E] text-[#B89B62]">
              <tr>
                <th className="p-2">EXPERIMENT ID</th>
                <th className="p-2">SOURCE / BEARING</th>
                <th className="p-2">SNAPSHOTS</th>
                <th className="p-2">LATEST HI</th>
                <th className="p-2">LATEST RMS</th>
                <th className="p-2">LATEST RUL</th>
                <th className="p-2">WARN/CRIT</th>
                <th className="p-2">ACTIONS</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#2B352E]">
              {savedList.length === 0 ? (
                <tr>
                  <td colSpan={8} className="p-4 text-center text-[#909B8C]">
                    NO SAVED EXPERIMENTS YET. RUN A SIMULATION AND CLICK SAVE.
                  </td>
                </tr>
              ) : (
                savedList.map((exp) => {
                  const id = String(exp.experiment_id);
                  return (
                    <tr key={id} className="hover:bg-[#1B241E]">
                      <td className="p-2 text-[#F0B94B]">{id}</td>
                      <td className="p-2">{String(exp.dataset_source)} / {String(exp.bearing_identifier)}</td>
                      <td className="p-2">{String(exp.initial_snapshot)}..{String(exp.final_snapshot)} ({String(exp.processed_snapshots)})</td>
                      <td className="p-2 text-[#A4D69B]">{Number(exp.latest_health_index).toFixed(1)}</td>
                      <td className="p-2">{Number(exp.latest_rms).toFixed(4)} g</td>
                      <td className="p-2">
                        {exp.latest_valid_rul_hours != null
                          ? `${Number(exp.latest_valid_rul_hours).toFixed(2)} h`
                          : 'N/A'}
                      </td>
                      <td className="p-2">{String(exp.warning_count)} / {String(exp.critical_count)}</td>
                      <td className="p-2 flex gap-2">
                        <button
                          type="button"
                          onClick={() => handleOpen(id)}
                          className="rounded border border-[#53604E] px-2 py-0.5 text-[#D8D2BE] hover:border-[#B89B62]"
                        >
                          OPEN
                        </button>
                        <a
                          href={apiUrl(`/api/history/${id}/export/csv`)}
                          target="_blank"
                          rel="noreferrer"
                          className="rounded border border-[#53604E] px-2 py-0.5 text-[#A4D69B] hover:border-[#A4D69B]"
                        >
                          CSV
                        </a>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </InstrumentPanel>

      {selectedExp && (
        <InstrumentPanel
          title={`REOPENED EXPERIMENT: ${String(selectedExp.experiment_id)}`}
          subtitle={`${String(selectedExp.start_timestamp)} -> ${String(selectedExp.end_timestamp)}`}
        >
          <LabChart option={detailOption} height={260} hasData={selectedHistory.length > 0} />
        </InstrumentPanel>
      )}
    </div>
  );
};
