import React from 'react';
import { FileText } from 'lucide-react';

interface ReportTextViewerProps {
  extractedText: string;
  highlightedSentence: string | null;
  extractionMethod: string;
}

export const ReportTextViewer: React.FC<ReportTextViewerProps> = ({
  extractedText,
  highlightedSentence,
  extractionMethod,
}) => {
  const renderHighlighted = () => {
    if (!extractedText.trim()) {
      return (
        <p className="italic text-slate-400">
          No readable text was extracted from this document.
        </p>
      );
    }

    if (!highlightedSentence) {
      return <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-800">{extractedText}</pre>;
    }

    const idx = extractedText.indexOf(highlightedSentence);
    if (idx === -1) {
      return <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-800">{extractedText}</pre>;
    }

    const before = extractedText.slice(0, idx);
    const match = extractedText.slice(idx, idx + highlightedSentence.length);
    const after = extractedText.slice(idx + highlightedSentence.length);

    return (
      <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-800">
        {before}
        <mark className="rounded bg-amber-200 px-1 py-0.5 font-semibold text-slate-900">
          {match}
        </mark>
        {after}
      </pre>
    );
  };

  return (
    <div className="rounded-xl border border-teal-200 bg-white shadow-sm">
      <div className="flex items-center justify-between border-b border-slate-200 bg-teal-50/50 px-4 py-3">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-teal-700" />
          <h3 className="text-sm font-semibold text-slate-900">Source Report Text</h3>
        </div>
        <span className="rounded bg-teal-100 px-2 py-0.5 text-xs font-medium text-teal-800">
          {extractionMethod}
        </span>
      </div>
      <div className="max-h-[480px] overflow-y-auto p-4">{renderHighlighted()}</div>
      {highlightedSentence && (
        <div className="border-t border-slate-100 bg-amber-50/60 px-4 py-2 text-xs text-amber-900">
          Highlighting verbatim source sentence selected on the right.
        </div>
      )}
    </div>
  );
};
