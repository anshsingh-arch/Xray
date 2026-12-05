import type {
  AnatomyClassificationResponse,
  HealthResponse,
  HistoryResponse,
  ModelRegistryResponse,
  MultiBoneAnalysisResponse,
  RadiologyReportAnalysisResponse,
  XRayAnalysisResponse,
} from '../types/api';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === 'string') {
      return body.detail;
    }
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with status ${response.status}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function uploadXRay(file: File): Promise<XRayAnalysisResponse> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API_BASE}/api/analyze/xray`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function uploadReport(file: File): Promise<RadiologyReportAnalysisResponse> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API_BASE}/api/analyze/report`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function fetchHistory(limit = 30): Promise<HistoryResponse> {
  const res = await fetch(`${API_BASE}/api/history?limit=${limit}`);
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function fetchModels(): Promise<ModelRegistryResponse> {
  const res = await fetch(`${API_BASE}/api/models`);
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function classifyAnatomy(file: File): Promise<AnatomyClassificationResponse> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API_BASE}/api/classify/anatomy`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function analyzeMultiBone(
  file: File,
  manualRegion?: string,
  patientAgeGroup: 'adult' | 'pediatric' = 'adult'
): Promise<MultiBoneAnalysisResponse> {
  const form = new FormData();
  form.append('file', file);
  if (manualRegion && manualRegion !== 'auto') {
    form.append('manual_region', manualRegion);
  }
  form.append('patient_age_group', patientAgeGroup);
  const res = await fetch(`${API_BASE}/api/analyze/multibone`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}
