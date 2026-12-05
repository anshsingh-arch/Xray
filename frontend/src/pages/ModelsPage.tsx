import React, { useEffect, useState } from 'react';
import { Cpu, CheckCircle2, Clock, ShieldAlert, RefreshCw } from 'lucide-react';
import { fetchModels } from '../services/api';
import type { ModelRegistryEntry, ModelRegistryResponse } from '../types/api';

function statusBadge(status: ModelRegistryEntry['status']): { label: string; cls: string } {
  switch (status) {
    case 'active_pretrained':
      return { label: 'Active (Pretrained)', cls: 'bg-emerald-100 text-emerald-800' };
    case 'active_trained':
      return { label: 'Active (Trained)', cls: 'bg-emerald-100 text-emerald-800' };
    case 'awaiting_training_checkpoint':
      return { label: 'Awaiting Trained Checkpoint', cls: 'bg-amber-100 text-amber-800' };
    case 'research_not_trained':
      return { label: 'Research Only (Untrained)', cls: 'bg-slate-200 text-slate-700' };
    case 'unsupported_no_validated_dataset':
      return { label: 'Unsupported (No Validated Dataset)', cls: 'bg-rose-100 text-rose-800' };
  }
}

export const ModelsPage: React.FC = () => {
  const [registry, setRegistry] = useState<ModelRegistryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      setRegistry(await fetchModels());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to fetch model registry.');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
  }, []);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-900">MultiBone AI Model Registry</h1>
            <p className="text-xs text-slate-500">
              Live checkpoint status, supported anatomical regions, datasets, licenses, and honest evaluation availability.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh Registry
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {registry && (
        <div className="grid gap-4 md:grid-cols-2">
          {registry.models.map((m) => {
            const badge = statusBadge(m.status);
            return (
              <div
                key={m.model_id}
                className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
              >
                <div>
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <h2 className="text-sm font-bold text-slate-900">{m.model_name}</h2>
                    <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${badge.cls}`}>
                      {m.checkpoint_present ? (
                        <CheckCircle2 className="h-3 w-3" />
                      ) : m.status === 'unsupported_no_validated_dataset' ? (
                        <ShieldAlert className="h-3 w-3" />
                      ) : (
                        <Clock className="h-3 w-3" />
                      )}
                      {badge.label}
                    </span>
                  </div>

                  <dl className="mt-3 grid grid-cols-3 gap-x-2 gap-y-1.5 text-xs">
                    <dt className="text-slate-500">Architecture</dt>
                    <dd className="col-span-2 font-mono text-slate-800">{m.architecture}</dd>
                    <dt className="text-slate-500">Version</dt>
                    <dd className="col-span-2 font-mono text-slate-800">{m.model_version}</dd>
                    <dt className="text-slate-500">Population</dt>
                    <dd className="col-span-2 capitalize text-slate-800">{m.patient_population.replace('_', ' ')}</dd>
                    <dt className="text-slate-500">Dataset</dt>
                    <dd className="col-span-2 text-slate-700">{m.training_dataset}</dd>
                    <dt className="text-slate-500">License</dt>
                    <dd className="col-span-2 text-slate-700">{m.license_info}</dd>
                  </dl>

                  <div className="mt-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Supported Regions
                    </p>
                    <div className="mt-1 flex flex-wrap gap-1.5">
                      {m.supported_anatomy.map((reg) => (
                        <span
                          key={reg}
                          className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700"
                        >
                          {reg}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                {m.limitations.length > 0 && (
                  <div className="mt-4 rounded-lg bg-amber-50/70 p-2.5 text-[11px] text-amber-950">
                    {m.limitations.map((lim, i) => (
                      <p key={i}>• {lim}</p>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
