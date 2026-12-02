import React from 'react';
import { ShieldAlert } from 'lucide-react';

export const DisclaimerBanner: React.FC = () => {
  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-950">
      <div className="flex items-start gap-2.5">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
        <p className="leading-relaxed">
          <strong>Research &amp; Educational Prototype Only:</strong> Chest X-ray analysis is restricted
          to adult frontal chest radiographs (PA/AP). Model outputs are uncalibrated neural network
          scores—not clinically calibrated probabilities and not confirmed diagnoses. Never use this
          tool as a substitute for a qualified radiologist.
        </p>
      </div>
    </div>
  );
};
