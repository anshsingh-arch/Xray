import React, { useState } from 'react';
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  FileText,
  HelpCircle,
  Info,
  Scan,
  Sparkles,
} from 'lucide-react';
import { ReportTextViewer } from '../components/ReportTextViewer';
import { XRayViewer } from '../components/XRayViewer';
import type { ActiveResult, PathologyFinding } from '../types/api';

interface ResultsPageProps {
  result: ActiveResult | null;
  onBackToUpload: (kind: 'xray' | 'report') => void;
}

function scoreBarColor(status: PathologyFinding['status']): string {
  if (status === 'elevated_signal') return 'bg-rose-500';
  if (status === 'borderline_uncertain') return 'bg-amber-500';
  return 'bg-slate-400';
}

function statusBadge(status: PathologyFinding['status']): { text: string; cls: string } {
  if (status === 'elevated_signal') {
    return { text: 'Elevated Signal', cls: 'bg-rose-100 text-rose-800' };
  }
  if (status === 'borderline_uncertain') {
    return { text: 'Borderline / Uncertain', cls: 'bg-amber-100 text-amber-800' };
  }
  return { text: 'Low Signal', cls: 'bg-slate-100 text-slate-700' };
}

export const ResultsPage: React.FC<ResultsPageProps> = ({ result, onBackToUpload }) => {
  const [highlightedSentence, setHighlightedSentence] = useState<string | null>(null);

  if (!result) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center shadow-sm">
        <p className="text-base font-semibold text-slate-800">No active analysis result yet</p>
        <p className="mt-1 text-sm text-slate-500">
          Run a chest X-ray image or radiology report analysis to inspect results here.
        </p>
        <div className="mt-5 flex justify-center gap-3">
          <button
            type="button"
            onClick={() => onBackToUpload('xray')}
            className="rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
          >
            Upload X-Ray
          </button>
          <button
            type="button"
            onClick={() => onBackToUpload('report')}
            className="rounded-xl bg-teal-600 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-700"
          >
            Upload Report
          </button>
        </div>
      </div>
    );
  }

  if (result.kind === 'xray') {
    const { data, previewUrl, fileName } = result;
    const isAbstained = data.overall_status === 'inconclusive_abstained';

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-200 bg-white px-6 py-4 shadow-sm">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
              <Scan className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900">Chest X-Ray Analysis Results</h1>
              <p className="text-xs text-slate-500">
                Model: <code>{data.model_name}</code> · Format: {data.input_format} ·{' '}
                {data.processing_time_ms} ms
              </p>
            </div>
          </div>
          <span
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              isAbstained
                ? 'bg-rose-100 text-rose-800'
                : 'bg-indigo-100 text-indigo-800'
            }`}
          >
            {isAbstained ? 'Inconclusive / Abstained' : 'Inference Completed'}
          </span>
        </div>

        {isAbstained && (
          <div className="rounded-2xl border border-rose-300 bg-rose-50 p-5 text-rose-900">
            <div className="flex items-start gap-3">
              <AlertOctagon className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" />
              <div>
                <h2 className="text-sm font-bold">
                  Image Quality / Scope Check Failed — Model Abstained
                </h2>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-xs">
                  {data.abstention_reasons.map((reason, i) => (
                    <li key={i}>{reason}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-5">
            <XRayViewer
              previewUrl={previewUrl}
              fileName={fileName}
              inputFormat={data.input_format}
              dicomMetadata={data.dicom_metadata}
            />

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">Image Quality Diagnostics</h3>
              <dl className="mt-3 grid grid-cols-2 gap-y-1.5 text-xs">
                <dt className="text-slate-500">Status</dt>
                <dd className="font-semibold uppercase text-slate-800">{data.quality.status}</dd>
                <dt className="text-slate-500">Dimensions</dt>
                <dd className="font-mono">
                  {data.quality.width} × {data.quality.height}
                </dd>
                <dt className="text-slate-500">Dynamic Range</dt>
                <dd className="font-mono">{data.quality.dynamic_range.toFixed(1)}</dd>
                <dt className="text-slate-500">Sharpness (Lap. Var)</dt>
                <dd className="font-mono">{data.quality.sharpness_score.toFixed(2)}</dd>
                <dt className="text-slate-500">Clipped Low / High</dt>
                <dd className="font-mono">
                  {(data.quality.clipped_low_ratio * 100).toFixed(1)}% /{' '}
                  {(data.quality.clipped_high_ratio * 100).toFixed(1)}%
                </dd>
              </dl>
              {data.quality.warnings.length > 0 && (
                <div className="mt-3 rounded-lg bg-amber-50 p-2.5 text-xs text-amber-900">
                  {data.quality.warnings.map((w, i) => (
                    <p key={i}>• {w}</p>
                  ))}
                </div>
              )}
            </div>

            {data.dicom_metadata && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <h3 className="text-sm font-semibold text-slate-900">
                  De-Identified DICOM Technical Metadata
                </h3>
                <dl className="mt-2 grid grid-cols-2 gap-y-1 text-xs">
                  <dt className="text-slate-500">Modality</dt>
                  <dd className="font-mono">{data.dicom_metadata.modality ?? '—'}</dd>
                  <dt className="text-slate-500">Photometric</dt>
                  <dd className="font-mono">
                    {data.dicom_metadata.photometric_interpretation ?? '—'}
                  </dd>
                  <dt className="text-slate-500">MONOCHROME1 Inverted</dt>
                  <dd>{data.dicom_metadata.monochrome1_inverted ? 'Yes' : 'No'}</dd>
                  <dt className="text-slate-500">Rescale / Window Applied</dt>
                  <dd>
                    {data.dicom_metadata.rescale_applied ? 'Rescale' : 'None'} /{' '}
                    {data.dicom_metadata.window_applied ? 'Windowed' : 'Min-Max'}
                  </dd>
                </dl>
              </div>
            )}
          </div>

          <div className="space-y-4 lg:col-span-7">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold text-slate-900">
                  TorchXRayVision Uncalibrated Scores (18 Supported Labels)
                </h2>
                <span className="text-xs text-slate-500">Operating threshold: 0.50</span>
              </div>

              {data.findings.length === 0 ? (
                <p className="mt-4 text-sm text-slate-500">
                  No scores returned because the pipeline abstained on this input.
                </p>
              ) : (
                <div className="mt-4 space-y-3">
                  {data.findings.map((finding) => {
                    const badge = statusBadge(finding.status);
                    return (
                      <div key={finding.label} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-slate-800">{finding.label}</span>
                          <div className="flex items-center gap-2">
                            <span className={`rounded px-2 py-0.5 font-medium ${badge.cls}`}>
                              {badge.text}
                            </span>
                            <span className="w-14 text-right font-mono font-semibold text-slate-900">
                              {finding.score.toFixed(3)}
                            </span>
                          </div>
                        </div>
                        <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            className={`h-full rounded-full ${scoreBarColor(finding.status)}`}
                            style={{ width: `${Math.min(100, Math.max(0, finding.score * 100))}%` }}
                          />
                          <div
                            className="absolute top-0 bottom-0 w-0.5 bg-slate-700/70"
                            style={{ left: '50%' }}
                            title="Operating threshold (0.50)"
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-xs text-amber-950">
              <div className="flex items-center gap-2 font-semibold">
                <Info className="h-4 w-4 text-amber-700" />
                Model Limitations &amp; Uncertainty Warnings
              </div>
              <ul className="mt-2 list-disc space-y-1 pl-5">
                {data.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (result.kind === 'multibone') {
    const { data } = result;
    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-200 bg-white px-6 py-4 shadow-sm">
          <div>
            <h1 className="text-lg font-bold text-slate-900">
              MultiBone AI Routed Analysis — {data.detected_region}
            </h1>
            <p className="text-xs text-slate-500">
              Model: <code>{data.selected_model ?? 'None selected'}</code> · Source: {data.region_source} ·{' '}
              {data.processing_time_ms} ms
            </p>
          </div>
          <span className="rounded-full bg-indigo-100 px-3 py-1 text-xs font-semibold text-indigo-800">
            {data.status}
          </span>
        </div>

        {data.processing_errors.length > 0 && (
          <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-950">
            {data.processing_errors.map((err, i) => (
              <p key={i}>• {err}</p>
            ))}
          </div>
        )}

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm text-xs">
          <p className="font-semibold text-slate-900">Human Review Status: {data.human_review_status}</p>
          <p className="mt-1 text-slate-600">Uncertainty: {data.uncertainty_status}</p>
          {data.detection_boxes.length > 0 && (
            <div className="mt-3">
              <p className="font-semibold text-slate-900">Localized Detection Boxes ({data.detection_boxes.length})</p>
              <ul className="mt-1 space-y-1 font-mono">
                {data.detection_boxes.map((b, i) => (
                  <li key={i}>
                    {b.label} (score={b.score.toFixed(3)}) [{b.x1}, {b.y1}, {b.x2}, {b.y2}]
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    );
  }

  // Pipeline B: Radiology Report Analysis Results
  const { data } = result;
  const isUnreliable = data.reliability_status === 'unreliable_ocr';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-teal-200 bg-white px-6 py-4 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-50 text-teal-600">
            <FileText className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-900">Radiology Report Analysis Results</h1>
            <p className="text-xs text-slate-500">
              Format: {data.input_format} · Method: <code>{data.extraction_method}</code> ·{' '}
              {data.processing_time_ms} ms
            </p>
          </div>
        </div>
        <span
          className={`rounded-full px-3 py-1 text-xs font-semibold ${
            isUnreliable ? 'bg-rose-100 text-rose-800' : 'bg-teal-100 text-teal-800'
          }`}
        >
          {isUnreliable ? 'Unreliable OCR — Interpretation Halted' : 'Reliable Extraction'}
        </span>
      </div>

      {isUnreliable && (
        <div className="rounded-2xl border border-rose-300 bg-rose-50 p-5 text-rose-900">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" />
            <div>
              <h2 className="text-sm font-bold">OCR Reliability Check Failed</h2>
              <p className="mt-1 text-xs">{data.reliability_message}</p>
            </div>
          </div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <ReportTextViewer
            extractedText={data.extracted_text}
            highlightedSentence={highlightedSentence}
            extractionMethod={data.extraction_method}
          />

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">Extraction &amp; OCR Metrics</h3>
            <dl className="mt-2 grid grid-cols-2 gap-y-1 text-xs">
              <dt className="text-slate-500">OCR Used</dt>
              <dd>{data.ocr_metrics.ocr_used ? 'Yes (RapidOCR)' : 'No (Digital PDF)'}</dd>
              <dt className="text-slate-500">Pages</dt>
              <dd>{data.ocr_metrics.page_count}</dd>
              <dt className="text-slate-500">Characters Extracted</dt>
              <dd>{data.ocr_metrics.extracted_char_count}</dd>
              <dt className="text-slate-500">Mean OCR Confidence</dt>
              <dd>
                {data.ocr_metrics.mean_confidence !== null
                  ? `${(data.ocr_metrics.mean_confidence * 100).toFixed(1)}%`
                  : 'N/A (Digital Text)'}
              </dd>
            </dl>
          </div>
        </div>

        <div className="space-y-4 lg:col-span-7">
          <div className="rounded-xl border border-teal-200 bg-teal-50/50 p-5 shadow-sm">
            <div className="flex items-center gap-2 text-sm font-semibold text-teal-950">
              <Sparkles className="h-4 w-4 text-teal-700" />
              Plain-Language Summary (Grounded in Extracted Sentences)
            </div>
            <p className="mt-2 text-sm leading-relaxed text-slate-800">
              {data.plain_language_summary}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-base font-semibold text-slate-900">
              Extracted Medical Terms &amp; Negation / Uncertainty ({data.extracted_findings.length})
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Click any item below to highlight its exact verbatim source sentence on the left.
            </p>

            {data.extracted_findings.length === 0 ? (
              <p className="mt-4 text-sm text-slate-500">
                No structured medical findings extracted from this document.
              </p>
            ) : (
              <div className="mt-4 space-y-2.5">
                {data.extracted_findings.map((item, idx) => {
                  const isSelected = highlightedSentence === item.source_sentence;
                  const statusCfg =
                    item.status === 'present'
                      ? {
                          label: 'Present',
                          cls: 'bg-rose-100 text-rose-800',
                          icon: <AlertTriangle className="h-3.5 w-3.5" />,
                        }
                      : item.status === 'uncertain'
                        ? {
                            label: 'Uncertain',
                            cls: 'bg-amber-100 text-amber-800',
                            icon: <HelpCircle className="h-3.5 w-3.5" />,
                          }
                        : {
                            label: 'Negated / Absent',
                            cls: 'bg-emerald-100 text-emerald-800',
                            icon: <CheckCircle2 className="h-3.5 w-3.5" />,
                          };

                  return (
                    <button
                      key={`${item.term}-${idx}`}
                      type="button"
                      onClick={() =>
                        setHighlightedSentence(isSelected ? null : item.source_sentence)
                      }
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        isSelected
                          ? 'border-amber-400 bg-amber-50/70'
                          : 'border-slate-200 hover:border-teal-300 hover:bg-slate-50'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold text-slate-900">{item.term}</span>
                          <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                            {item.section}
                          </span>
                        </div>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${statusCfg.cls}`}
                        >
                          {statusCfg.icon}
                          {statusCfg.label}
                          {item.polarity_cue ? ` ("${item.polarity_cue}")` : ''}
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs italic text-slate-600">
                        Source: &ldquo;{item.source_sentence}&rdquo;
                      </p>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {data.recommendations.length > 0 && (
            <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-4">
              <h3 className="text-sm font-semibold text-indigo-950">
                Explicit Follow-Up Recommendations Found in Report
              </h3>
              <ul className="mt-2 space-y-2 text-xs text-indigo-950">
                {data.recommendations.map((rec, idx) => (
                  <li key={idx}>
                    <button
                      type="button"
                      onClick={() => setHighlightedSentence(rec.source_sentence)}
                      className="text-left underline decoration-indigo-300 hover:text-indigo-700"
                    >
                      [{rec.section}] {rec.source_sentence}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-xs text-amber-950">
            <div className="flex items-center gap-2 font-semibold">
              <Info className="h-4 w-4 text-amber-700" />
              Report Extraction Limitations
            </div>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              {data.limitations.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
