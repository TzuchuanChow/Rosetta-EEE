import { useState, useCallback, useMemo } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { annotationApi, backendApi, uploadApi } from '../api/client';
import type { BackendComparison, BackendInfo, SourceFile } from '../types';

// ---- Inline icons ----
const ThumbsUpIcon = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905 0 .714-.211 1.412-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5" />
  </svg>
);

const ThumbsDownIcon = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M10 14H5.236a2 2 0 01-1.789-2.894l3.5-7A2 2 0 018.736 3h4.018a2 2 0 01.485.06l3.76.94m-7 10v5a2 2 0 002 2h.096c.5 0 .905-.405.905-.904 0-.715.211-1.413.608-2.008L17 13V4m-7 10h2m5-10h2a2 2 0 012 2v6a2 2 0 01-2 2h-2.5" />
  </svg>
);

const Spinner = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={`animate-spin ${className}`} fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
  </svg>
);

const SortAscIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 15l7-7 7 7" />
  </svg>
);

const SortDescIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
  </svg>
);

// ---- Helpers ----
type SortField = 'text' | 'user_label' | string; // string covers dynamic backend names

interface SortConfig {
  field: SortField;
  direction: 'asc' | 'desc';
}

function scoreColor(score: number | null | undefined): string {
  if (score == null) return 'text-gray-300';
  if (score >= 0.7) return 'text-green-600';
  if (score >= 0.4) return 'text-amber-600';
  return 'text-red-600';
}

function scoreBg(score: number | null | undefined): string {
  if (score == null) return 'bg-gray-50';
  if (score >= 0.7) return 'bg-green-50';
  if (score >= 0.4) return 'bg-amber-50';
  return 'bg-red-50';
}

function formatScore(score: number | null | undefined): string {
  if (score == null) return '-';
  return score.toFixed(4);
}

// ---- Component ----
export default function ComparePage() {
  // ---- State ----
  const [selectedSourceId, setSelectedSourceId] = useState<string>('');
  const [selectedBackends, setSelectedBackends] = useState<Set<string>>(new Set());
  const [batchSize, setBatchSize] = useState<number>(20);
  const [results, setResults] = useState<BackendComparison[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sort, setSort] = useState<SortConfig>({ field: 'text', direction: 'asc' });
  const [userLabels, setUserLabels] = useState<Record<string, boolean | null>>({});

  // ---- Queries ----
  const {
    data: files,
    isLoading: filesLoading,
    isError: filesError,
  } = useQuery<SourceFile[]>({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const {
    data: backendsData,
    isLoading: backendsLoading,
  } = useQuery<{ backends: BackendInfo[] }>({
    queryKey: ['backends'],
    queryFn: () => backendApi.list(),
  });

  const backends: BackendInfo[] = backendsData?.backends ?? [];

  // ---- Mutation ----
  const compareMutation = useMutation({
    mutationFn: () =>
      annotationApi.compare({
        source_id: selectedSourceId || undefined,
        backends: Array.from(selectedBackends),
        batch_size: batchSize,
      }),
    onSuccess: (data: { results: BackendComparison[] }) => {
      setResults(data.results);
      setError(null);

      // Seed user labels from any existing data
      const labels: Record<string, boolean | null> = {};
      for (const r of data.results) {
        labels[r.sentence_id] = r.user_label;
      }
      setUserLabels(labels);
    },
    onError: (err: Error) => {
      setError(err.message);
      setResults(null);
    },
  });

  // ---- Derived: sorted backend list for consistent column order ----
  const backendNames = useMemo(() => {
    return Array.from(selectedBackends).sort();
  }, [selectedBackends]);

  // ---- Derived: sorted results ----
  const sortedResults = useMemo(() => {
    if (!results) return null;

    const sorted = [...results];

    sorted.sort((a, b) => {
      let cmp = 0;

      if (sort.field === 'text') {
        cmp = a.text.localeCompare(b.text);
      } else if (sort.field === 'user_label') {
        const la = userLabels[a.sentence_id];
        const lb = userLabels[b.sentence_id];
        if (la == null && lb == null) cmp = 0;
        else if (la == null) cmp = 1;
        else if (lb == null) cmp = -1;
        else cmp = (la === lb) ? 0 : la ? -1 : 1;
      } else {
        // Backend score column
        const sa = a.scores[sort.field];
        const sb = b.scores[sort.field];
        const na = sa != null ? sa : -Infinity;
        const nb = sb != null ? sb : -Infinity;
        cmp = na - nb;
      }

      return sort.direction === 'asc' ? cmp : -cmp;
    });

    return sorted;
  }, [results, sort, userLabels]);

  // ---- Derived: summary metrics ----
  const summary = useMemo(() => {
    if (!results || results.length === 0) return null;

    // Per-backend precision@K
    const perBackend: Record<string, { total: number; positive: number; precision: number }> = {};

    for (const name of backendNames) {
      let total = 0;
      let positive = 0;
      for (const r of results) {
        const score = r.scores[name];
        const label = userLabels[r.sentence_id] ?? r.user_label;
        if (score != null && label != null) {
          total++;
          if (label) positive++;
        }
      }
      perBackend[name] = {
        total,
        positive,
        precision: total > 0 ? positive / total : 0,
      };
    }

    // Agreement/disagreement matrix between backends
    const matrix: Record<string, Record<string, { agree: number; disagree: number; total: number }>> = {};

    for (let i = 0; i < backendNames.length; i++) {
      const a = backendNames[i];
      if (!matrix[a]) matrix[a] = {};

      for (let j = i + 1; j < backendNames.length; j++) {
        const b = backendNames[j];
        if (!matrix[b]) matrix[b] = {};

        let agree = 0;
        let disagree = 0;
        let total = 0;

        for (const r of results) {
          const sa = r.scores[a];
          const sb = r.scores[b];
          if (sa == null || sb == null) continue;
          total++;
          // Agree if both are on the same side of 0.5
          if ((sa >= 0.5) === (sb >= 0.5)) {
            agree++;
          } else {
            disagree++;
          }
        }

        matrix[a][b] = { agree, disagree, total };
        if (!matrix[b][a]) matrix[b][a] = { agree, disagree, total };
        else Object.assign(matrix[b][a], { agree, disagree, total });
      }
    }

    // Sentences with highest disagreement between backends
    const maxDisagree: BackendComparison[] = [];

    if (backendNames.length >= 2) {
      const scored = results
        .map(r => {
          const scores = backendNames.map(n => r.scores[n]).filter(s => s != null) as number[];
          if (scores.length < 2) return { ...r, variance: 0 };
          const mean = scores.reduce((sum, s) => sum + s, 0) / scores.length;
          const variance = scores.reduce((sum, s) => sum + (s - mean) ** 2, 0) / scores.length;
          return { ...r, variance };
        })
        .sort((a, b) => b.variance - a.variance);

      maxDisagree.push(...scored.slice(0, 5));
    }

    return { perBackend, matrix, maxDisagree };
  }, [results, backendNames, userLabels]);

  // ---- Handlers ----
  const handleSourceChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    setSelectedSourceId(e.target.value);
    setResults(null);
    setError(null);
  };

  const toggleBackend = (name: string) => {
    setSelectedBackends(prev => {
      const next = new Set(prev);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      return next;
    });
    setResults(null);
    setError(null);
  };

  const handleCompare = () => {
    if (selectedBackends.size === 0) {
      setError('Select at least one backend to compare.');
      return;
    }
    setError(null);
    compareMutation.mutate();
  };

  const handleSort = (field: SortField) => {
    setSort(prev => ({
      field,
      direction: prev.field === field && prev.direction === 'asc' ? 'desc' : 'asc',
    }));
  };

  const handleMark = useCallback((sentenceId: string, label: boolean) => {
    setUserLabels(prev => ({
      ...prev,
      [sentenceId]: prev[sentenceId] === label ? null : label,
    }));
  }, []);

  // ---- Render: No source files ----
  const noFiles = !filesLoading && files && files.length === 0;

  if (noFiles) {
    return (
      <div className="space-y-6">
        <div>
          <h2 className="text-2xl font-bold text-gray-900">Compare Backends</h2>
          <p className="mt-1 text-sm text-gray-500">
            Compare scoring backends side-by-side on the same sentences.
          </p>
        </div>

        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 text-center">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-amber-50 flex items-center justify-center">
            <svg className="w-8 h-8 text-amber-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L4.082 16.5c-.77.833.192 2.5 1.732 2.5z" />
            </svg>
          </div>
          <h3 className="text-lg font-semibold text-gray-900 mb-2">No Source Files Available</h3>
          <p className="text-sm text-gray-500 max-w-md mx-auto">
            Upload subtitle files first to compare backend scoring performance.
          </p>
        </div>
      </div>
    );
  }

  // ---- Render: Results view ----
  const showResults = sortedResults && sortedResults.length > 0 && !compareMutation.isPending;

  return (
    <div className="space-y-6">
      {/* Page header */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Compare Backends</h2>
        <p className="mt-1 text-sm text-gray-500">
          Compare scoring backends side-by-side on the same batch of sentences.
        </p>
      </div>

      {/* Error banner */}
      {error && (
        <div className="rounded-lg bg-red-50 border border-red-200 p-4 flex items-start gap-3">
          <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd" />
          </svg>
          <div>
            <p className="text-sm font-medium text-red-800">Error</p>
            <p className="text-sm text-red-600 mt-0.5">{error}</p>
          </div>
          <button onClick={() => setError(null)} className="ml-auto text-red-400 hover:text-red-600">
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd"
                d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                clipRule="evenodd" />
            </svg>
          </button>
        </div>
      )}

      {/* Setup card */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-5">Configure Comparison</h3>

        <div className="space-y-5">
          {/* Source file selector */}
          <div>
            <label htmlFor="source-file" className="block text-sm font-medium text-gray-700 mb-1.5">
              Source File
            </label>
            {filesLoading ? (
              <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                <Spinner className="w-4 h-4" />
                Loading files...
              </div>
            ) : filesError ? (
              <p className="text-sm text-red-500 py-2.5">Failed to load source files.</p>
            ) : (
              <select
                id="source-file"
                value={selectedSourceId}
                onChange={handleSourceChange}
                className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                           bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                           outline-none transition-shadow"
              >
                <option value="">All source files</option>
                {files?.map(f => (
                  <option key={f.id} value={f.id}>
                    {f.title ?? f.filename} ({f.sentence_count} sentences)
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Backend multi-select checkboxes */}
          <div>
            <span className="block text-sm font-medium text-gray-700 mb-2">
              Backends to Compare
              {selectedBackends.size > 0 && (
                <span className="ml-2 text-xs text-blue-600 font-normal">
                  ({selectedBackends.size} selected)
                </span>
              )}
            </span>

            {backendsLoading ? (
              <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                <Spinner className="w-4 h-4" />
                Loading backends...
              </div>
            ) : backends.length === 0 ? (
              <p className="text-sm text-gray-400 py-2.5">No backends available.</p>
            ) : (
              <div className="space-y-2">
                {backends.map(b => (
                  <label
                    key={b.name}
                    className={`flex items-center gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                      selectedBackends.has(b.name)
                        ? 'border-blue-300 bg-blue-50'
                        : 'border-gray-200 hover:border-gray-300 bg-white'
                    } ${!b.is_ready ? 'opacity-75' : ''}`}
                  >
                    <input
                      type="checkbox"
                      checked={selectedBackends.has(b.name)}
                      onChange={() => toggleBackend(b.name)}
                      disabled={!b.is_ready}
                      className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500
                                 disabled:opacity-40 disabled:cursor-not-allowed"
                    />
                    <div>
                      <p className="text-sm font-medium text-gray-900 capitalize">{b.name}</p>
                      <p className="text-xs text-gray-500 mt-0.5">{b.description}</p>
                    </div>
                    {b.is_ready ? (
                      <span className="ml-auto inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-green-50 text-green-700">
                        Ready
                      </span>
                    ) : (
                      <span className="ml-auto inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-gray-100 text-gray-500">
                        Not Ready
                      </span>
                    )}
                  </label>
                ))}
              </div>
            )}
          </div>

          {/* Batch size */}
          <div>
            <label htmlFor="batch-size" className="block text-sm font-medium text-gray-700 mb-1.5">
              Batch Size
            </label>
            <select
              id="batch-size"
              value={batchSize}
              onChange={e => setBatchSize(Number(e.target.value))}
              className="w-full sm:w-48 rounded-lg border border-gray-300 px-3 py-2.5 text-sm
                         bg-white focus:ring-2 focus:ring-blue-500 focus:border-blue-500
                         outline-none transition-shadow"
            >
              <option value={10}>10 sentences</option>
              <option value={20}>20 sentences</option>
              <option value={30}>30 sentences</option>
              <option value={50}>50 sentences</option>
            </select>
          </div>

          {/* Compare button */}
          <div className="pt-2">
            <button
              onClick={handleCompare}
              disabled={compareMutation.isPending || selectedBackends.size === 0}
              className="px-6 py-3 text-sm font-semibold text-white bg-blue-600 rounded-lg
                         hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed
                         transition-colors flex items-center gap-2"
            >
              {compareMutation.isPending ? (
                <>
                  <Spinner className="w-4 h-4" />
                  Comparing...
                </>
              ) : (
                <>
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M3 6l3 1m0 0l-3 9a5.002 5.002 0 006.001 0M6 7l3 9M6 7l6-2m6 2l3-1m-3 1l-3 9a5.002 5.002 0 006.001 0M18 7l3 9m-3-9l-6-2m0-2v2m0 16V5m0 16H9m3 0h3" />
                  </svg>
                  Compare
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Loading state */}
      {compareMutation.isPending && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 flex flex-col items-center justify-center gap-4">
          <Spinner className="w-8 h-8 text-blue-600" />
          <p className="text-sm text-gray-600 font-medium">Running comparison...</p>
          <p className="text-xs text-gray-400">
            Scoring sentences with {selectedBackends.size} backend{selectedBackends.size !== 1 ? 's' : ''}.
          </p>
        </div>
      )}

      {/* No data state (ran compare but got empty) */}
      {!compareMutation.isPending && results && results.length === 0 && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 text-center">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-gray-50 flex items-center justify-center">
            <svg className="w-8 h-8 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M20 13V6a2 2 0 00-2-2H6a2 2 0 00-2 2v7m16 0v5a2 2 0 01-2 2H6a2 2 0 01-2-2v-5m16 0h-2.586a1 1 0 00-.707.293l-2.414 2.414a1 1 0 01-.707.293h-3.172a1 1 0 01-.707-.293l-2.414-2.414A1 1 0 006.586 13H4" />
            </svg>
          </div>
          <h3 className="text-lg font-semibold text-gray-900 mb-2">No Results</h3>
          <p className="text-sm text-gray-500 max-w-md mx-auto">
            The comparison returned no sentences. Try selecting a different source file or
            adjusting the batch size.
          </p>
        </div>
      )}

      {/* Results table */}
      {showResults && (
        <>
          {/* Summary section */}
          {summary && (
            <div className="space-y-5">
              {/* Per-backend precision */}
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
                <h3 className="text-base font-semibold text-gray-900 mb-4">Precision Metrics</h3>
                <p className="text-xs text-gray-500 mb-4">
                  Precision computed from user labels (both live and previously stored).
                  Only sentences with both a score and a label are counted.
                </p>
                <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${Math.min(backendNames.length, 4)}, minmax(0, 1fr))` }}>
                  {backendNames.map(name => {
                    const p = summary.perBackend[name];
                    return (
                      <div key={name} className="bg-gray-50 rounded-lg border border-gray-100 p-4 text-center">
                        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2 capitalize">
                          {name}
                        </p>
                        <p className={`text-2xl font-bold ${p.precision >= 0.7 ? 'text-green-600' : p.precision >= 0.4 ? 'text-amber-600' : 'text-red-600'}`}>
                          {(p.precision * 100).toFixed(1)}%
                        </p>
                        <p className="text-xs text-gray-400 mt-1">
                          {p.positive}/{p.total} labeled
                        </p>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Agreement matrix */}
              {backendNames.length >= 2 && (
                <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
                  <h3 className="text-base font-semibold text-gray-900 mb-4">Agreement Matrix</h3>
                  <p className="text-xs text-gray-500 mb-4">
                    Agreement = both backends score on the same side of 0.5 (both &ge; 0.5 or both &lt; 0.5).
                    Disagreement = one scores &ge; 0.5 and the other &lt; 0.5.
                  </p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr>
                          <th className="px-3 py-2 text-left text-xs font-medium text-gray-400 uppercase tracking-wider"></th>
                          {backendNames.map(name => (
                            <th key={name} className="px-3 py-2 text-center text-xs font-medium text-gray-500 uppercase tracking-wider capitalize">
                              {name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {backendNames.map(rowName => (
                          <tr key={rowName} className="border-t border-gray-100">
                            <td className="px-3 py-2.5 text-xs font-medium text-gray-700 capitalize text-left">
                              {rowName}
                            </td>
                            {backendNames.map(colName => {
                              if (rowName === colName) {
                                return (
                                  <td key={colName} className="px-3 py-2.5 text-center">
                                    <span className="text-xs text-gray-300">-</span>
                                  </td>
                                );
                              }
                              const cell = summary.matrix[rowName]?.[colName];
                              if (!cell || cell.total === 0) {
                                return (
                                  <td key={colName} className="px-3 py-2.5 text-center">
                                    <span className="text-xs text-gray-300">N/A</span>
                                  </td>
                                );
                              }
                              const agreePct = ((cell.agree / cell.total) * 100).toFixed(0);
                              return (
                                <td key={colName} className="px-3 py-2.5 text-center">
                                  <span className={`text-xs font-medium ${Number(agreePct) >= 80 ? 'text-green-600' : Number(agreePct) >= 60 ? 'text-amber-600' : 'text-red-600'}`}>
                                    {agreePct}%
                                  </span>
                                  <span className="text-xs text-gray-400 ml-1">
                                    ({cell.agree}/{cell.total})
                                  </span>
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Top disagreements */}
              {summary.maxDisagree.length > 0 && (
                <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
                  <h3 className="text-base font-semibold text-gray-900 mb-4">
                    Sentences with Most Disagreement
                  </h3>
                  <p className="text-xs text-gray-500 mb-4">
                    Sentences where backends disagree most (highest score variance).
                  </p>
                  <div className="space-y-3">
                    {summary.maxDisagree.map((r) => (
                      <div key={r.sentence_id} className="bg-gray-50 rounded-lg border border-gray-100 p-4">
                        <p className="text-sm text-gray-900 font-medium mb-2">{r.text}</p>
                        <div className="flex flex-wrap gap-3">
                          {backendNames.map(name => {
                            const s = r.scores[name];
                            return (
                              <span
                                key={name}
                                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium ${scoreBg(s)}`}
                              >
                                <span className="text-gray-500 capitalize">{name}:</span>
                                <span className={scoreColor(s)}>{formatScore(s)}</span>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Comparison table */}
          <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
            <div className="flex items-center justify-between px-6 py-4 border-b border-gray-100">
              <h3 className="text-base font-semibold text-gray-900">
                Sentence Scores
              </h3>
              <span className="text-xs text-gray-400">
                {sortedResults.length} sentences
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-gray-100 bg-gray-50">
                    {/* Sentence text column */}
                    <th
                      className="text-left px-4 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider cursor-pointer select-none hover:text-gray-700 transition-colors min-w-[240px]"
                      onClick={() => handleSort('text')}
                    >
                      <div className="flex items-center gap-1">
                        Sentence
                        {sort.field === 'text' && (
                          sort.direction === 'asc' ? <SortAscIcon /> : <SortDescIcon />
                        )}
                      </div>
                    </th>

                    {/* Backend score columns */}
                    {backendNames.map(name => (
                      <th
                        key={name}
                        className="text-center px-4 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider cursor-pointer select-none hover:text-gray-700 transition-colors min-w-[100px]"
                        onClick={() => handleSort(name)}
                      >
                        <div className="flex items-center justify-center gap-1">
                          <span className="capitalize">{name}</span>
                          {sort.field === name && (
                            sort.direction === 'asc' ? <SortAscIcon /> : <SortDescIcon />
                          )}
                        </div>
                      </th>
                    ))}

                    {/* User label column */}
                    <th
                      className="text-center px-4 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider cursor-pointer select-none hover:text-gray-700 transition-colors min-w-[110px]"
                      onClick={() => handleSort('user_label')}
                    >
                      <div className="flex items-center justify-center gap-1">
                        Your Label
                        {sort.field === 'user_label' && (
                          sort.direction === 'asc' ? <SortAscIcon /> : <SortDescIcon />
                        )}
                      </div>
                    </th>
                  </tr>
                </thead>

                <tbody className="divide-y divide-gray-50">
                  {sortedResults.map(r => (
                    <tr key={r.sentence_id} className="hover:bg-gray-50/50 transition-colors">
                      {/* Sentence text */}
                      <td className="px-4 py-3">
                        <span className="text-gray-900 text-sm leading-relaxed">
                          {r.text}
                        </span>
                      </td>

                      {/* Backend scores */}
                      {backendNames.map(name => {
                        const score = r.scores[name];
                        return (
                          <td key={name} className={`px-4 py-3 text-center ${scoreBg(score)}`}>
                            <span className={`text-xs font-mono font-semibold ${scoreColor(score)}`}>
                              {formatScore(score)}
                            </span>
                          </td>
                        );
                      })}

                      {/* User label / Mark buttons */}
                      <td className="px-4 py-3">
                        <div className="flex items-center justify-center gap-1.5">
                          <button
                            onClick={() => handleMark(r.sentence_id, true)}
                            title="Mark as useful"
                            className={`p-1.5 rounded-md transition-colors ${
                              userLabels[r.sentence_id] === true
                                ? 'text-green-600 bg-green-100 ring-1 ring-green-300'
                                : 'text-gray-300 hover:text-green-500 hover:bg-green-50'
                            }`}
                          >
                            <ThumbsUpIcon className="w-4 h-4" />
                          </button>
                          <button
                            onClick={() => handleMark(r.sentence_id, false)}
                            title="Mark as not useful"
                            className={`p-1.5 rounded-md transition-colors ${
                              userLabels[r.sentence_id] === false
                                ? 'text-red-500 bg-red-100 ring-1 ring-red-300'
                                : 'text-gray-300 hover:text-red-400 hover:bg-red-50'
                            }`}
                          >
                            <ThumbsDownIcon className="w-4 h-4" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Legend */}
          <div className="flex items-center gap-5 text-xs text-gray-500 bg-white rounded-lg border border-gray-200 px-4 py-2.5">
            <span className="font-medium text-gray-700">Score key:</span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-green-500" />
              High (&ge; 0.7)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-amber-500" />
              Medium (&ge; 0.4)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-red-500" />
              Low (&lt; 0.4)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full bg-gray-300" />
              No score
            </span>
          </div>
        </>
      )}
    </div>
  );
}
