import React, { useEffect, useState } from 'react';
import { Activity, Cpu, FileText, History, Home, Scan, BarChart3 } from 'lucide-react';
import { DisclaimerBanner } from './components/DisclaimerBanner';
import { HistoryPage } from './pages/HistoryPage';
import { HomePage } from './pages/HomePage';
import { ModelsPage } from './pages/ModelsPage';
import { ResultsPage } from './pages/ResultsPage';
import { UploadReportPage } from './pages/UploadReportPage';
import { UploadXrayPage } from './pages/UploadXrayPage';
import { fetchHealth } from './services/api';
import type { ActiveResult, HealthResponse } from './types/api';

type PageKey = 'home' | 'xray' | 'report' | 'results' | 'models' | 'history';

export const App: React.FC = () => {
  const [page, setPage] = useState<PageKey>('home');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [activeResult, setActiveResult] = useState<ActiveResult | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        setHealthError(err instanceof Error ? err.message : 'Unable to reach API');
      });
  }, []);

  const navItems: { key: PageKey; label: string; icon: React.ReactNode }[] = [
    { key: 'home', label: 'Dashboard', icon: <Home className="h-4 w-4" /> },
    { key: 'xray', label: 'Upload X-Ray', icon: <Scan className="h-4 w-4" /> },
    { key: 'report', label: 'Upload Report', icon: <FileText className="h-4 w-4" /> },
    { key: 'results', label: 'Results', icon: <BarChart3 className="h-4 w-4" /> },
    { key: 'models', label: 'Models', icon: <Cpu className="h-4 w-4" /> },
    { key: 'history', label: 'History', icon: <History className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <button
            type="button"
            onClick={() => setPage('home')}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <span className="block text-sm font-bold tracking-tight text-slate-900">
                XRay Intelligence
              </span>
              <span className="block text-[11px] text-slate-500">
                Research Chest Radiograph &amp; Report Workbench
              </span>
            </div>
          </button>

          <nav className="flex flex-wrap items-center gap-1" aria-label="Main navigation">
            {navItems.map((item) => {
              const active = page === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setPage(item.key)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    active
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  {item.icon}
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        <DisclaimerBanner />

        {page === 'home' && (
          <HomePage
            health={health}
            healthError={healthError}
            onNavigate={(next) => setPage(next)}
          />
        )}

        {page === 'xray' && (
          <UploadXrayPage
            onComplete={(data, file, previewUrl) => {
              setActiveResult({ kind: 'xray', data, fileName: file.name, previewUrl });
              setPage('results');
            }}
            onCompleteMultiBone={(data, file, previewUrl) => {
              setActiveResult({ kind: 'multibone', data, fileName: file.name, previewUrl });
              setPage('results');
            }}
          />
        )}

        {page === 'report' && (
          <UploadReportPage
            onComplete={(data, file) => {
              setActiveResult({ kind: 'report', data, fileName: file.name });
              setPage('results');
            }}
          />
        )}

        {page === 'results' && (
          <ResultsPage
            result={activeResult}
            onBackToUpload={(kind) => setPage(kind)}
          />
        )}

        {page === 'models' && <ModelsPage />}

        {page === 'history' && <HistoryPage />}
      </main>
    </div>
  );
};

export default App;
