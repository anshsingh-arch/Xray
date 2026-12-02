import React, { useRef, useState } from 'react';
import { UploadCloud, FileWarning } from 'lucide-react';

interface DropzoneCardProps {
  title: string;
  subtitle: string;
  accept: string;
  acceptedExtensions: string[];
  accent: 'imaging' | 'report';
  loading: boolean;
  selectedFile: File | null;
  onSelectFile: (file: File) => void;
}

export const DropzoneCard: React.FC<DropzoneCardProps> = ({
  title,
  subtitle,
  accept,
  acceptedExtensions,
  accent,
  loading,
  selectedFile,
  onSelectFile,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [localValidationError, setLocalValidationError] = useState<string | null>(null);

  const borderTheme =
    accent === 'imaging'
      ? isDragging
        ? 'border-indigo-500 bg-indigo-50/70'
        : 'border-indigo-200 hover:border-indigo-400 bg-white'
      : isDragging
        ? 'border-teal-500 bg-teal-50/70'
        : 'border-teal-200 hover:border-teal-400 bg-white';

  const iconTheme = accent === 'imaging' ? 'text-indigo-600 bg-indigo-50' : 'text-teal-600 bg-teal-50';

  function validateAndPick(file: File | undefined) {
    if (!file) return;
    const lower = file.name.toLowerCase();
    const valid = acceptedExtensions.some((ext) => lower.endsWith(ext));
    if (!valid) {
      setLocalValidationError(
        `Unsupported file extension. Accepted formats: ${acceptedExtensions.join(', ')}`
      );
      return;
    }
    setLocalValidationError(null);
    onSelectFile(file);
  }

  return (
    <div className="space-y-2">
      <div
        role="button"
        tabIndex={0}
        aria-label={title}
        onClick={() => !loading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !loading) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          validateAndPick(e.dataTransfer.files[0]);
        }}
        className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition-colors ${borderTheme} ${
          loading ? 'pointer-events-none opacity-60' : ''
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept={accept}
          data-testid="file-upload-input"
          className="hidden"
          onChange={(e) => validateAndPick(e.target.files?.[0])}
        />
        <div className={`mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-full ${iconTheme}`}>
          <UploadCloud className="h-6 w-6" />
        </div>
        <p className="text-base font-semibold text-slate-800">{title}</p>
        <p className="mt-1 text-sm text-slate-500">{subtitle}</p>
        <div className="mt-4 flex flex-wrap justify-center gap-2">
          {acceptedExtensions.map((ext) => (
            <span
              key={ext}
              className="rounded-md bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700"
            >
              {ext.toUpperCase()}
            </span>
          ))}
        </div>
        {selectedFile && (
          <div className="mt-4 inline-flex items-center gap-2 rounded-lg bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-800">
            <span>Selected: {selectedFile.name}</span>
            <span className="text-slate-500">
              ({(selectedFile.size / 1024).toFixed(1)} KB)
            </span>
          </div>
        )}
      </div>

      {localValidationError && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
          <FileWarning className="h-4 w-4 shrink-0" />
          <span>{localValidationError}</span>
        </div>
      )}
    </div>
  );
};
