import { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { fetchAnalyses, fetchAnalysisResult, fetchHealth, extractApiError } from '../services/api';

const AnalysisContext = createContext(null);

export function AnalysisProvider({ children }) {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [analyses, setAnalyses] = useState([]);
  const [analysesLoading, setAnalysesLoading] = useState(false);
  const [selectedId, setSelectedId] = useState(() => localStorage.getItem('disastereye_selected_id') || '');
  const [currentResult, setCurrentResult] = useState(null);
  const [resultLoading, setResultLoading] = useState(false);
  const [resultError, setResultError] = useState(null);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealthError(extractApiError(err));
    }
  }, []);

  const refreshAnalyses = useCallback(async () => {
    setAnalysesLoading(true);
    try {
      const rows = await fetchAnalyses(50);
      setAnalyses(rows);
      if (!selectedId && rows.length > 0) {
        const completed = rows.find((r) => r.status === 'completed') || rows[0];
        setSelectedId(completed.analysis_id);
        localStorage.setItem('disastereye_selected_id', completed.analysis_id);
      }
    } catch {
      // Handled gracefully on Dashboard / health indicator
    } finally {
      setAnalysesLoading(false);
    }
  }, [selectedId]);

  const loadAnalysis = useCallback(async (analysisId) => {
    if (!analysisId) {
      setCurrentResult(null);
      return null;
    }
    setSelectedId(analysisId);
    localStorage.setItem('disastereye_selected_id', analysisId);
    setResultLoading(true);
    setResultError(null);
    try {
      const data = await fetchAnalysisResult(analysisId);
      setCurrentResult(data);
      return data;
    } catch (err) {
      setResultError(extractApiError(err));
      return null;
    } finally {
      setResultLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshAnalyses();
  }, [refreshHealth, refreshAnalyses]);

  useEffect(() => {
    if (selectedId && (!currentResult || currentResult.analysis_id !== selectedId)) {
      loadAnalysis(selectedId);
    }
  }, [selectedId, currentResult, loadAnalysis]);

  return (
    <AnalysisContext.Provider
      value={{
        health,
        healthError,
        analyses,
        analysesLoading,
        selectedId,
        currentResult,
        resultLoading,
        resultError,
        setCurrentResult,
        refreshHealth,
        refreshAnalyses,
        loadAnalysis,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
}

export function useAnalysis() {
  const ctx = useContext(AnalysisContext);
  if (!ctx) {
    throw new Error('useAnalysis must be used within AnalysisProvider');
  }
  return ctx;
}
