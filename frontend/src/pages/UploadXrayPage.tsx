import React, { useState } from 'react';
import { AlertTriangle, Loader2, Scan } from 'lucide-react';
import { DropzoneCard } from '../components/DropzoneCard';
import { useAsyncUpload } from '../hooks/useAnalysisUpload';
import { uploadXRay } from '../services/api';
import type { XRayAnalysisResponse } from '../types/api';

interface UploadXrayPageProps {
  onComplete: (result: XRayAnalysisResponse, file: File, previewUrl?: string) => void;
}

export const UploadXrayPage: React.FC<UploadXrayPageProps> = ({ onComplete }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | undefined>(undefined);
  const { loading, error, run } = useAsyncUpload<XRayAnalysisResponse>();

  function handleSelect(file: File) {
    setSelectedFile(file);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    if (!file.name.toLowerCase().endsWith('.dcm')) {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl(undefined);
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedFile) return;
    const res = await run(() => uploadXRay(selectedFile));
    if (res) {
      onComplete(res, selectedFile, previewUrl);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="rounded-2xl border border-indigo-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <Scan className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-900">Upload Chest X-Ray Image</h1>
            <p className="text-xs text-slate-600">
              Adult frontal chest radiographs (PA / AP) only — DICOM (.dcm), PNG, or JPEG
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-5">
          <DropzoneCard
            title="Drag & drop a chest X-ray file or click to browse"
            subtitle="Maximum file size: 50 MB. Processed ephemerally without retaining uploaded images."
            accept=".dcm,.png,.jpg,.jpeg,image/png,image/jpeg,application/dicom"
            acceptedExtensions={['.dcm', '.png', '.jpg', '.jpeg']}
            accent="imaging"
            loading={loading}
            selectedFile={selectedFile}
            onSelectFile={handleSelect}
          />

          {previewUrl && (
            <div className="rounded-xl border border-slate-200 bg-slate-950 p-3 text-center">
              <img
                src={previewUrl}
                alt="Selected chest X-ray preview"
                className="mx-auto max-h-64 rounded object-contain"
              />
            </div>
          )}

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
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Quality Checks &amp; DenseNet121 Inference...
              </>
            ) : (
              'Run Chest X-Ray Analysis'
            )}
          </button>
        </form>
      </div>
    </div>
  );
};
