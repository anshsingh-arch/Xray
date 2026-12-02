import React, { useState } from 'react';
import { AlertTriangle, FileText, Loader2 } from 'lucide-react';
import { DropzoneCard } from '../components/DropzoneCard';
import { useAsyncUpload } from '../hooks/useAnalysisUpload';
import { uploadReport } from '../services/api';
import type { RadiologyReportAnalysisResponse } from '../types/api';

interface UploadReportPageProps {
  onComplete: (result: RadiologyReportAnalysisResponse, file: File) => void;
}

export const UploadReportPage: React.FC<UploadReportPageProps> = ({ onComplete }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const { loading, error, run } = useAsyncUpload<RadiologyReportAnalysisResponse>();

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedFile) return;
    const res = await run(() => uploadReport(selectedFile));
    if (res) {
      onComplete(res, selectedFile);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="rounded-2xl border border-teal-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-50 text-teal-600">
            <FileText className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-900">Upload Radiology Report</h1>
            <p className="text-xs text-slate-600">
              Digital PDF, scanned PDF, or JPG/PNG photograph of a radiology report
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-5">
          <DropzoneCard
            title="Drag & drop a radiology report or click to browse"
            subtitle="Maximum file size: 25 MB. Extracted findings remain strictly anchored to verbatim source sentences."
            accept=".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg"
            acceptedExtensions={['.pdf', '.png', '.jpg', '.jpeg']}
            accent="report"
            loading={loading}
            selectedFile={selectedFile}
            onSelectFile={setSelectedFile}
          />

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={!selectedFile || loading}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-teal-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-teal-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Extracting Text &amp; Running Medical NLP...
              </>
            ) : (
              'Run Radiology Report Analysis'
            )}
          </button>
        </form>
      </div>
    </div>
  );
};
