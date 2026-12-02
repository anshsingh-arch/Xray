import React from 'react';
import { Activity, FileText, History, Scan, CheckCircle2, AlertCircle } from 'lucide-react';
import type { HealthResponse } from '../types/api';

interface HomePageProps {
  health: HealthResponse | null;
  healthError: string | null;
  onNavigate: (page: 'xray' | 'report' | 'history') => void;
}

export const HomePage: React.FC<HomePageProps> = ({ health, healthError, onNavigate }) => {
  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700">
              <Activity className="h-3.5 w-3.5 text-indigo-600" />
              Medical Imaging &amp; Clinical NLP Research System
            </span>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-slate-900">
              XRay Intelligence Dashboard
            </h1>
            <p className="mt-1 max-w-2xl text-sm text-slate-600">
              Two independent analysis pipelines: TorchXRayVision DenseNet121 inference for adult
              frontal chest radiographs (PA/AP), and deterministic PDF/OCR + NegEx parsing for
              radiology reports.
            </p>
          </div>
        </div>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="flex flex-col justify-between rounded-2xl border border-indigo-200 bg-white p-6 shadow-sm">
          <div>
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
              <Scan className="h-6 w-6" />
            </div>
            <h2 className="mt-4 text-lg font-semibold text-slate-900">
              Pipeline A: Chest X-Ray Image Analysis
            </h2>
            <p className="mt-1.5 text-sm text-slate-600">
              Upload adult frontal chest radiographs (<code>.dcm</code>, <code>.png</code>,{' '}
              <code>.jpg</code>). Handles DICOM MONOCHROME1 inversion, rescale slope/intercept,
              windowing, image quality validation, and 18-label TorchXRayVision inference.
            </p>
            <ul className="mt-4 space-y-1.5 text-xs text-slate-600">
              <li>• Checkpoint: <code>densenet121-res224-all</code></li>
              <li>• Scope: Adult PA/AP frontal chest radiographs only</li>
              <li>• Automatic quality failure &amp; out-of-scope abstention</li>
            </ul>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('xray')}
            className="mt-6 w-full rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700"
          >
            Analyze Chest X-Ray Image
          </button>
        </div>

        <div className="flex flex-col justify-between rounded-2xl border border-teal-200 bg-white p-6 shadow-sm">
          <div>
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-50 text-teal-600">
              <FileText className="h-6 w-6" />
            </div>
            <h2 className="mt-4 text-lg font-semibold text-slate-900">
              Pipeline B: Radiology Report Analysis
            </h2>
            <p className="mt-1.5 text-sm text-slate-600">
              Upload digital PDFs, scanned PDFs, or report photographs. Extracts sections, detects
              present/negated/uncertain findings anchored to exact source sentences, and highlights
              follow-up recommendations.
            </p>
            <ul className="mt-4 space-y-1.5 text-xs text-slate-600">
              <li>• Engines: PyMuPDF + RapidOCR (PaddleOCR PP-OCRv4)</li>
              <li>• OCR confidence &amp; legibility gate prevents fabricated results</li>
              <li>• Preserves verbatim source sentences for every finding</li>
            </ul>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('report')}
            className="mt-6 w-full rounded-xl bg-teal-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-teal-700"
          >
            Analyze Radiology Report
          </button>
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">Backend &amp; Model Status</h3>
          {healthError ? (
            <div className="mt-3 flex items-center gap-2 text-sm text-rose-700">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>Backend unreachable: {healthError}</span>
            </div>
          ) : health ? (
            <dl className="mt-3 grid grid-cols-2 gap-y-2 text-xs">
              <dt className="text-slate-500">API Status</dt>
              <dd className="flex items-center gap-1 font-medium text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" /> {health.status}
              </dd>
              <dt className="text-slate-500">Imaging Model</dt>
              <dd className="font-mono text-slate-800">{health.imaging_model}</dd>
              <dt className="text-slate-500">Execution Device</dt>
              <dd className="font-mono text-slate-800">{health.imaging_device}</dd>
              <dt className="text-slate-500">OCR Engine</dt>
              <dd className="font-mono text-slate-800">{health.ocr_engine}</dd>
              <dt className="text-slate-500">PostgreSQL</dt>
              <dd className={health.database.connected ? 'font-medium text-emerald-700' : 'text-amber-700'}>
                {health.database.connected
                  ? `Connected (${health.database.dialect ?? 'postgresql'})`
                  : `Unavailable (${health.database.error ?? 'disconnected'})`}
              </dd>
            </dl>
          ) : (
            <p className="mt-3 text-xs text-slate-500">Checking backend readiness...</p>
          )}
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">De-Identified Analysis History</h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
              Uploaded images and reports are processed in temporary directories and immediately
              deleted. Only SHA-256 content hashes and de-identified summaries are recorded when
              PostgreSQL is active.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="mt-4 inline-flex items-center justify-center gap-2 rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <History className="h-4 w-4" />
            View Protected History
          </button>
        </div>
      </div>
    </div>
  );
};
