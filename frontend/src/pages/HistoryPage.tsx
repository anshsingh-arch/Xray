import React, { useEffect, useState } from 'react';
import { History, RefreshCw, ShieldCheck } from 'lucide-react';
import { fetchHistory } from '../services/api';
import type { HistoryResponse } from '../types/api';

export const HistoryPage: React.FC = () => {
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchHistory(50);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to fetch history.');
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
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-100 text-slate-700">
            <History className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-900">De-Identified Analysis History</h1>
            <p className="text-xs text-slate-500">
              Protected metadata only — no patient identifiers, filenames, images, or raw report text stored.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {data && !data.database_connected && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          {data.note ?? 'PostgreSQL is not currently connected; analysis history is unavailable.'}
        </div>
      )}

      {data && data.database_connected && (
        <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
          <div className="flex items-center gap-2 border-b border-slate-200 bg-slate-50 px-4 py-2.5 text-xs text-slate-600">
            <ShieldCheck className="h-4 w-4 text-emerald-600" />
            <span>Showing {data.count} de-identified records</span>
          </div>

          {data.records.length === 0 ? (
            <p className="p-8 text-center text-sm text-slate-500">
              No analysis records stored yet.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Timestamp (UTC)</th>
                    <th className="px-4 py-3 font-semibold">Pipeline</th>
                    <th className="px-4 py-3 font-semibold">Format</th>
                    <th className="px-4 py-3 font-semibold">Status</th>
                    <th className="px-4 py-3 font-semibold">Model / Method</th>
                    <th className="px-4 py-3 font-semibold">SHA-256 Prefix</th>
                    <th className="px-4 py-3 font-semibold">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.records.map((rec) => (
                    <tr key={rec.id} className="hover:bg-slate-50">
                      <td className="px-4 py-3 font-mono text-slate-700">
                        {new Date(rec.created_at).toISOString().replace('T', ' ').slice(0, 19)}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`rounded-full px-2.5 py-0.5 font-medium ${
                            rec.pipeline === 'xray_image'
                              ? 'bg-indigo-100 text-indigo-800'
                              : 'bg-teal-100 text-teal-800'
                          }`}
                        >
                          {rec.pipeline === 'xray_image' ? 'X-Ray Image' : 'Report NLP'}
                        </span>
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-700">{rec.input_format}</td>
                      <td className="px-4 py-3 font-medium text-slate-800">{rec.overall_status}</td>
                      <td className="px-4 py-3 font-mono text-slate-600">{rec.model_or_method}</td>
                      <td className="px-4 py-3 font-mono text-slate-500">
                        {rec.content_sha256.slice(0, 12)}…
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-700">
                        {rec.processing_time_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
