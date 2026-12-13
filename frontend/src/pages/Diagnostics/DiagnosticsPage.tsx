import React, { useEffect, useState } from 'react';
import { InstrumentPanel } from '../../components/laboratory/InstrumentPanel';
import { labApi } from '../../services/api';
import type { SystemStatus } from '../../types/lab';

interface DiagnosticsPageProps {
  systemStatus: SystemStatus | null;
  wsConnected: boolean;
}

export const DiagnosticsPage: React.FC<DiagnosticsPageProps> = ({
  systemStatus,
  wsConnected,
}) => {
  const [diag, setDiag] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const res = await labApi.getDiagnostics();
      setDiag(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const cuda = (diag?.cuda as Record<string, unknown>) ?? {};
  const gpuMem = (diag?.gpu_memory_mb as Record<string, number>) ?? {};
  const compat = (diag?.max_mojo_compatibility as Record<string, unknown>) ?? {};
  const checksums = (diag?.artifact_checksums_sha256 as Record<string, string>) ?? {};
  const mojoBench = (diag?.mojo_benchmarks as Record<string, unknown>) ?? null;
  const maxBench = (diag?.max_benchmarks as Record<string, unknown>) ?? null;

  const statusRows = [
    { label: 'PYTHON RUNTIME', ok: Boolean(diag?.python_version), val: String(diag?.python_version ?? '--') },
    { label: 'PYTORCH ENGINE', ok: Boolean(diag?.torch_version), val: String(diag?.torch_version ?? '--') },
    { label: 'CUDA GPU ACCELERATION', ok: Boolean(cuda.cuda_available), val: cuda.cuda_available ? `${cuda.device_name} (CC ${cuda.compute_capability})` : 'CPU FALLBACK' },
    { label: 'MODULAR MAX GRAPH', ok: Boolean(compat.max_graph_cpu_ok), val: `MAX ${compat.max_version ?? '--'} (CPU=${compat.max_graph_cpu_ok}, GPU=${compat.max_graph_gpu_ok})` },
    { label: 'MOJO CUSTOM OPS', ok: Boolean(compat.mojo_custom_op_library_ok), val: `${compat.mojo_cli_version ?? 'Mojo'} (CustomOp=${compat.mojo_custom_op_library_ok})` },
    { label: 'MODEL BUNDLE', ok: Boolean(systemStatus?.model_bundle_loaded), val: `v${systemStatus?.model_version ?? '--'} (load ${systemStatus?.model_bundle_load_ms ?? '--'} ms)` },
    { label: 'API & WEBSOCKET', ok: Boolean(systemStatus?.backend_connected && wsConnected), val: `API=${systemStatus?.backend_connected} | WS=${wsConnected}` },
  ];

  return (
    <div className="space-y-4">
      <InstrumentPanel
        title="HYBRID EXECUTION & SYSTEM DIAGNOSTICS"
        subtitle={loading ? 'PROBING BACKEND...' : `ACTIVE PATH: ${systemStatus?.execution_path ?? '--'}`}
        rightBadge={
          <button
            type="button"
            onClick={load}
            className="font-mono-tech rounded-[2px] border border-[#53604E] bg-[#18211C] px-2.5 py-1 text-[11px] text-[#D8D2BE] hover:border-[#B89B62]"
          >
            REFRESH PROBE
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
          {statusRows.map((row) => (
            <div key={row.label} className="recessed-well flex items-start justify-between gap-2 p-2.5">
              <div>
                <div className="font-heading text-[11px] uppercase tracking-wider text-[#909B8C]">
                  {row.label}
                </div>
                <div className="font-mono-tech mt-0.5 text-xs text-[#D8D2BE]">{row.val}</div>
              </div>
              <span
                className={`font-mono-tech rounded-[2px] border px-1.5 py-0.5 text-[10px] font-bold ${
                  row.ok
                    ? 'border-[#6E9E66] bg-[#1B3322] text-[#A4D69B]'
                    : 'border-[#E49B47] bg-[#3E2B14] text-[#F0B94B]'
                }`}
              >
                {row.ok ? 'OPERATIONAL' : 'FALLBACK'}
              </span>
            </div>
          ))}
        </div>

        <div className="recessed-well mt-3 grid grid-cols-2 gap-2 p-2.5 font-mono-tech text-[11px] sm:grid-cols-4">
          <div>ALLOCATED VRAM: <span className="text-[#F0B94B]">{gpuMem.allocated_mb ?? 0} MB</span></div>
          <div>RESERVED VRAM: <span className="text-[#D8D2BE]">{gpuMem.reserved_mb ?? 0} MB</span></div>
          <div>PEAK VRAM: <span className="text-[#A4D69B]">{gpuMem.max_allocated_mb ?? 0} MB</span></div>
          <div>TOTAL GPU VRAM: <span className="text-[#D8D2BE]">{String(cuda.total_vram_mb ?? '--')} MB</span></div>
        </div>
      </InstrumentPanel>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <InstrumentPanel title="MOJO & MAX VERIFIED BENCHMARKS" subtitle="MEASURED EXECUTION LATENCY">
          <div className="recessed-well space-y-2 p-3 font-mono-tech text-[11px]">
            {mojoBench ? (
              <div>
                <div className="mb-1 text-[#B89B62]">MOJO CUSTOM OP LIBRARY (20,480 SAMPLES):</div>
                <pre className="overflow-x-auto text-[10.5px] text-[#D8D2BE]">
                  {JSON.stringify((mojoBench as Record<string, unknown>).results, null, 2)}
                </pre>
              </div>
            ) : (
              <div className="text-[#909B8C]">Mojo benchmark JSON not generated yet.</div>
            )}
            {maxBench && (
              <div className="border-t border-[#3C4738] pt-2">
                <div className="mb-1 text-[#B89B62]">MAX ENGINE VS PYTORCH (BATCH=32, SEQ=32):</div>
                <div>
                  PyTorch CPU: {String(maxBench.pytorch_cpu_ms)} ms | PyTorch CUDA: {String(maxBench.pytorch_gpu_ms)} ms | MAX CPU: {String(maxBench.max_cpu_ms)} ms | MAX GPU: {String(maxBench.max_gpu_ms)} ms
                </div>
              </div>
            )}
          </div>
        </InstrumentPanel>

        <InstrumentPanel title="MODEL CHECKPOINT SHA-256 CHECKSUMS" subtitle="VERIFIED READ-ONLY ARTIFACTS">
          <div className="recessed-well max-h-60 overflow-y-auto divide-y divide-[#2B352E] font-mono-tech text-[10.5px]">
            {Object.entries(checksums).map(([fname, sha]) => (
              <div key={fname} className="flex justify-between gap-3 px-2.5 py-1.5">
                <span className="text-[#F0B94B]">{fname}</span>
                <span className="truncate text-[#909B8C]">{sha}</span>
              </div>
            ))}
          </div>
        </InstrumentPanel>
      </div>
    </div>
  );
};
