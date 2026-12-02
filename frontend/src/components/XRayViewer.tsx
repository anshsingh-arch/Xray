import React, { useState } from 'react';
import { Contrast, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import type { DicomMetadataSummary } from '../types/api';

interface XRayViewerProps {
  previewUrl?: string;
  fileName: string;
  inputFormat: 'DICOM' | 'PNG' | 'JPEG';
  dicomMetadata: DicomMetadataSummary | null;
}

export const XRayViewer: React.FC<XRayViewerProps> = ({
  previewUrl,
  fileName,
  inputFormat,
  dicomMetadata,
}) => {
  const [zoom, setZoom] = useState(1);
  const [contrast, setContrast] = useState(100);
  const [invert, setInvert] = useState(false);

  return (
    <div className="rounded-xl border border-slate-200 bg-slate-950 text-slate-100 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
            Radiograph Viewport
          </span>
          <p className="text-xs text-slate-400">
            Format: {inputFormat} {dicomMetadata?.view_position ? `· View: ${dicomMetadata.view_position}` : ''}
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
            className="rounded-md bg-slate-800 p-1.5 text-slate-200 hover:bg-slate-700"
            title="Zoom out"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <span className="min-w-12 text-center text-xs text-slate-300">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
            className="rounded-md bg-slate-800 p-1.5 text-slate-200 hover:bg-slate-700"
            title="Zoom in"
          >
            <ZoomIn className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setInvert((v) => !v)}
            className={`rounded-md px-2 py-1 text-xs font-medium ${
              invert ? 'bg-indigo-600 text-white' : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
            }`}
            title="Toggle grayscale invert"
          >
            Invert
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setContrast(100);
              setInvert(false);
            }}
            className="rounded-md bg-slate-800 p-1.5 text-slate-200 hover:bg-slate-700"
            title="Reset display"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="flex min-h-80 items-center justify-center overflow-auto p-4">
        {previewUrl && inputFormat !== 'DICOM' ? (
          <img
            src={previewUrl}
            alt={`Uploaded radiograph ${fileName}`}
            style={{
              transform: `scale(${zoom})`,
              filter: `contrast(${contrast}%) ${invert ? 'invert(1)' : ''}`,
            }}
            className="max-h-96 rounded object-contain transition-transform duration-150"
          />
        ) : (
          <div className="max-w-sm rounded-lg border border-slate-800 bg-slate-900 p-5 text-center">
            <p className="text-sm font-medium text-slate-200">
              {inputFormat === 'DICOM'
                ? 'DICOM Pixel Buffer Processed Server-Side'
                : 'No local image preview available'}
            </p>
            <p className="mt-1.5 text-xs text-slate-400">
              {inputFormat === 'DICOM'
                ? 'Browsers do not natively render raw DICOM pixel data; normalization, MONOCHROME1 inversion, and windowing were executed in the imaging backend.'
                : 'Re-upload from the X-Ray page to preview locally.'}
            </p>
          </div>
        )}
      </div>

      {previewUrl && inputFormat !== 'DICOM' && (
        <div className="flex items-center gap-3 border-t border-slate-800 px-4 py-2.5 text-xs text-slate-300">
          <Contrast className="h-4 w-4 text-slate-400" />
          <label htmlFor="contrast-slider" className="whitespace-nowrap">
            Display Contrast: {contrast}%
          </label>
          <input
            id="contrast-slider"
            type="range"
            min={50}
            max={200}
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="w-full accent-indigo-500"
          />
        </div>
      )}
    </div>
  );
};
