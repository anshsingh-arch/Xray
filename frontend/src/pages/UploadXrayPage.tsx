import React, { useState } from 'react';
import { AlertTriangle, Compass, Loader2, Scan } from 'lucide-react';
import { DropzoneCard } from '../components/DropzoneCard';
import { useAsyncUpload } from '../hooks/useAnalysisUpload';
import { analyzeMultiBone, classifyAnatomy, uploadXRay } from '../services/api';
import type {
  AnatomyClassificationResponse,
  MultiBoneAnalysisResponse,
  XRayAnalysisResponse,
} from '../types/api';

const ANATOMY_REGIONS = [
  'auto',
  'chest',
  'shoulder',
  'humerus',
  'elbow',
  'forearm',
  'wrist',
  'hand',
  'finger',
  'hip',
  'femur',
  'knee',
  'leg',
  'ankle',
  'foot',
  'spine',
  'skull',
] as const;

interface UploadXrayPageProps {
  onComplete: (result: XRayAnalysisResponse, file: File, previewUrl?: string) => void;
  onCompleteMultiBone?: (result: MultiBoneAnalysisResponse, file: File, previewUrl?: string) => void;
}

export const UploadXrayPage: React.FC<UploadXrayPageProps> = ({
  onComplete,
  onCompleteMultiBone,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | undefined>(undefined);
  const [manualRegion, setManualRegion] = useState<string>('auto');
  const [ageGroup, setAgeGroup] = useState<'adult' | 'pediatric'>('adult');
  const [anatomyResult, setAnatomyResult] = useState<AnatomyClassificationResponse | null>(null);

  const { loading, error, setError, run } = useAsyncUpload<XRayAnalysisResponse>();
  const [routingLoading, setRoutingLoading] = useState(false);

  function handleSelect(file: File) {
    setSelectedFile(file);
    setAnatomyResult(null);
    setError(null);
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

  async function handleClassifyAnatomy() {
    if (!selectedFile) return;
    setRoutingLoading(true);
    setError(null);
    try {
      const res = await classifyAnatomy(selectedFile);
      setAnatomyResult(res);
      if (!res.requires_manual_selection && res.detected_region !== 'uncertain') {
        setManualRegion(res.detected_region);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Anatomy classification failed.');
    } finally {
      setRoutingLoading(false);
    }
  }

  async function handleMultiBoneRoute() {
    if (!selectedFile || !onCompleteMultiBone) return;
    setRoutingLoading(true);
    setError(null);
    try {
      const res = await analyzeMultiBone(selectedFile, manualRegion, ageGroup);
      onCompleteMultiBone(res, selectedFile, previewUrl);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'MultiBone routing failed.');
    } finally {
      setRoutingLoading(false);
    }
  }

  const busy = loading || routingLoading;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="rounded-2xl border border-indigo-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <Scan className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-900">Upload X-Ray Image</h1>
            <p className="text-xs text-slate-600">
              Adult frontal chest X-ray pipeline (active) &amp; MultiBone anatomy router — DICOM (.dcm), PNG, or JPEG
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-5">
          <DropzoneCard
            title="Drag & drop an X-ray file or click to browse"
            subtitle="Maximum file size: 50 MB. Processed ephemerally without retaining uploaded images."
            accept=".dcm,.png,.jpg,.jpeg,image/png,image/jpeg,application/dicom"
            acceptedExtensions={['.dcm', '.png', '.jpg', '.jpeg']}
            accent="imaging"
            loading={busy}
            selectedFile={selectedFile}
            onSelectFile={handleSelect}
          />

          {previewUrl && (
            <div className="rounded-xl border border-slate-200 bg-slate-950 p-3 text-center">
              <img
                src={previewUrl}
                alt="Selected X-ray preview"
                className="mx-auto max-h-64 rounded object-contain"
              />
            </div>
          )}

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
                <Compass className="h-4 w-4 text-indigo-600" />
                MultiBone Anatomy Classification &amp; Manual Region Selection
              </div>
              <button
                type="button"
                disabled={!selectedFile || busy}
                onClick={() => void handleClassifyAnatomy()}
                className="rounded-lg border border-indigo-300 bg-white px-3 py-1 text-xs font-semibold text-indigo-700 hover:bg-indigo-50 disabled:opacity-50"
              >
                Auto-Classify Anatomy
              </button>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <label className="block text-xs text-slate-600">
                Anatomical Region
                <select
                  aria-label="Anatomical Region"
                  value={manualRegion}
                  onChange={(e) => setManualRegion(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  {ANATOMY_REGIONS.map((reg) => (
                    <option key={reg} value={reg}>
                      {reg === 'auto' ? 'Auto-detect (DICOM / Vision)' : reg}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-xs text-slate-600">
                Patient Population
                <select
                  aria-label="Patient Population"
                  value={ageGroup}
                  onChange={(e) => setAgeGroup(e.target.value as 'adult' | 'pediatric')}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  <option value="adult">Adult</option>
                  <option value="pediatric">Pediatric (isolated wrist model)</option>
                </select>
              </label>
            </div>

            {anatomyResult && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-950">
                <p className="font-semibold">
                  Detected: <code>{anatomyResult.detected_region}</code> ({anatomyResult.classification_method})
                </p>
                {anatomyResult.warnings.map((w, i) => (
                  <p key={i} className="mt-0.5">
                    • {w}
                  </p>
                ))}
              </div>
            )}
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <button
              type="submit"
              disabled={!selectedFile || busy}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running Chest DenseNet121...
                </>
              ) : (
                'Run Chest X-Ray Analysis'
              )}
            </button>

            <button
              type="button"
              disabled={!selectedFile || busy || !onCompleteMultiBone}
              onClick={() => void handleMultiBoneRoute()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-indigo-600 bg-white px-5 py-3 text-sm font-semibold text-indigo-700 transition hover:bg-indigo-50 disabled:cursor-not-allowed disabled:border-slate-300 disabled:text-slate-400"
            >
              {routingLoading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Routing MultiBone AI...
                </>
              ) : (
                'Route via MultiBone AI'
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
