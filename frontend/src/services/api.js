import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

const client = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

export function resolveArtifactUrl(pathOrUrl) {
  if (!pathOrUrl) return '';
  if (pathOrUrl.startsWith('http://') || pathOrUrl.startsWith('https://')) {
    return pathOrUrl;
  }
  return `${API_BASE}${pathOrUrl}`;
}

export async function fetchHealth() {
  const { data } = await client.get('/api/health');
  return data;
}

export async function fetchAnalyses(limit = 50) {
  const { data } = await client.get('/api/analyses', { params: { limit } });
  return data;
}

export async function uploadImagePair(preFile, postFile, onUploadProgress) {
  const formData = new FormData();
  formData.append('pre_image', preFile);
  formData.append('post_image', postFile);
  const { data } = await client.post('/api/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress,
  });
  return data;
}

export async function runAnalysis({
  analysisId,
  modelType = 'siamese',
  includeExplainability = true,
  asyncMode = false,
}) {
  const { data } = await client.post('/api/analyze', {
    analysis_id: analysisId,
    model_type: modelType,
    include_explainability: includeExplainability,
    async_mode: asyncMode,
  });
  return data;
}

export async function fetchAnalysisResult(analysisId) {
  const { data } = await client.get(`/api/results/${analysisId}`);
  return data;
}

export async function fetchAnalysisStatistics(analysisId) {
  const { data } = await client.get(`/api/statistics/${analysisId}`);
  return data;
}

export async function fetchEvaluationSummary() {
  const { data } = await client.get('/api/evaluation-summary');
  return data;
}

export function getPdfReportUrl(analysisId) {
  return `${API_BASE}/api/report/${analysisId}`;
}

export function extractApiError(err) {
  if (err?.response?.data?.detail) {
    return typeof err.response.data.detail === 'string'
      ? err.response.data.detail
      : JSON.stringify(err.response.data.detail);
  }
  if (err?.message) return err.message;
  return 'Unexpected network or server error.';
}
