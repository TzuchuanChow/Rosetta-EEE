import { useState, useMemo, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { pipelineApi, uploadApi } from '../api/client';
import type { PipelineConfig, MatrixResult, PipelineResult, SourceFile } from '../types';

// ---- Inline icons ----
const Spinner = ({ className = 'w-5 h-5' }: { className?: string }) => (
  <svg className={`animate-spin ${className}`} fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
  </svg>
);

const ArrowRightIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 5l7 7-7 7M5 5l7 7-7 7" />
  </svg>
);

const CheckIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
  </svg>
);

const TrashIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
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

const StarIcon = ({ className = 'w-4 h-4' }: { className?: string }) => (
  <svg className={className} fill="currentColor" viewBox="0 0 24 24">
    <path d="M11.049 2.927c.3-.921 1.603-.921 1.902 0l1.519 4.674a1 1 0 00.95.69h4.915c.969 0 1.371 1.24.588 1.81l-3.976 2.888a1 1 0 00-.363 1.118l1.518 4.674c.3.922-.755 1.688-1.538 1.118l-3.976-2.888a1 1 0 00-1.176 0l-3.976 2.888c-.783.57-1.838-.197-1.538-1.118l1.518-4.674a1 1 0 00-.363-1.118l-3.976-2.888c-.784-.57-.38-1.81.588-1.81h4.914a1 1 0 00.951-.69l1.519-4.674z" />
  </svg>
);

// ---- Constants ----
const RECALL_OPTIONS = ['None', 'Embedding', 'SetFit'] as const;
const RANK_OPTIONS = ['Claude Few-Shot', 'LoRA LLM', 'SetFit'] as const;
const EXPLAIN_OPTIONS = ['None', 'Claude', 'LoRA LLM'] as const;

type SortField = 'pipeline_name' | 'precision_at_5' | 'precision_at_10' | 'precision_at_20' | 'ndcg' | 'avg_latency_ms' | 'api_cost_usd';

interface SortConfig {
  field: SortField;
  direction: 'asc' | 'desc';
}

// ---- Helpers ----
function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
  return `${ms.toFixed(0)}ms`;
}

function formatCost(usd: number): string {
  if (usd === 0) return '$0.00';
  if (usd < 0.01) return '<$0.01';
  return `$${usd.toFixed(2)}`;
}

function formatPrecision(p: number | undefined | null): string {
  if (p == null) return '-';
  return (p * 100).toFixed(1) + '%';
}

function autoPipelineName(recall: string, rank: string, explain: string, k: number): string {
  const parts: string[] = [];
  if (recall !== 'None') parts.push(recall);
  parts.push(rank);
  if (explain !== 'None') parts.push(`+${explain}`);
  parts.push(`K${k}`);
  return parts.join(' ');
}

// ---- Section component for visual flow diagram ----
function PipelineFlowDiagram({ config }: { config: PipelineConfig }) {
  const stages: { label: string; value: string; isActive: boolean; color: string }[] = [
    {
      label: 'Recall',
      value: config.recall_backend ?? 'None',
      isActive: config.recall_backend != null,
      color: config.recall_backend ? 'border-blue-400 bg-blue-50 text-blue-700' : 'border-gray-200 bg-gray-50 text-gray-400',
    },
    {
      label: 'Rank',
      value: config.rank_backend,
      isActive: true,
      color: 'border-purple-400 bg-purple-50 text-purple-700',
    },
    {
      label: 'Explain',
      value: config.explain_backend ?? 'None',
      isActive: config.explain_backend != null,
      color: config.explain_backend ? 'border-green-400 bg-green-50 text-green-700' : 'border-gray-200 bg-gray-50 text-gray-400',
    },
  ];

  return (
    <div className="flex items-center flex-wrap gap-2">
      <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider mr-2">
        K={config.recall_k}
      </div>
      {stages.map((stage, i) => (
        <div key={stage.label} className="flex items-center gap-2">
          {i > 0 && <ArrowRightIcon className="w-4 h-4 text-gray-300 flex-shrink-0" />}
          <div className={`flex flex-col items-center px-4 py-2 rounded-lg border ${stage.color} min-w-[90px]`}>
            <span className="text-[10px] font-semibold uppercase tracking-wider opacity-70">{stage.label}</span>
            <span className="text-sm font-medium mt-0.5">{stage.value}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// ---- Main Component ----
export default function PipelinePage() {
  const queryClient = useQueryClient();

  // ---- Pipeline builder state ----
  const [recallStage, setRecallStage] = useState<string>('None');
  const [rankStage, setRankStage] = useState<string>('SetFit');
  const [explainStage, setExplainStage] = useState<string>('None');
  const [recallK, setRecallK] = useState<number>(100);
  const [pipelineName, setPipelineName] = useState<string>('');
  const [useCustomName, setUseCustomName] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  // ---- Matrix state ----
  const [matrixSourceId, setMatrixSourceId] = useState<string>('');
  const [matrixCount, setMatrixCount] = useState<number>(50);
  const [matrixResults, setMatrixResults] = useState<MatrixResult[] | null>(null);
  const [matrixError, setMatrixError] = useState<string | null>(null);
  const [sort, setSort] = useState<SortConfig>({ field: 'precision_at_5', direction: 'desc' });

  // ---- Pipeline detail state ----
  const [selectedPipeline, setSelectedPipeline] = useState<string | null>(null);
  const [detailSourceId, setDetailSourceId] = useState<string>('');
  const [detailCount, setDetailCount] = useState<number>(30);

  // ---- Queries ----
  const {
    data: pipelinesData,
    isLoading: pipelinesLoading,
    isError: pipelinesError,
  } = useQuery<{ pipelines: PipelineConfig[] }>({
    queryKey: ['pipelines'],
    queryFn: () => pipelineApi.list(),
  });

  const {
    data: files,
    isLoading: filesLoading,
  } = useQuery<SourceFile[]>({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  const pipelines = pipelinesData?.pipelines ?? [];

  // ---- Pipeline detail query ----
  const {
    data: pipelineRunData,
    isLoading: pipelineRunLoading,
    refetch: refetchPipelineRun,
  } = useQuery<PipelineResult>({
    queryKey: ['pipeline-run', selectedPipeline, detailSourceId, detailCount],
    queryFn: () => pipelineApi.run(selectedPipeline!, []),
    enabled: false, // manual trigger
  });

  // ---- Mutations ----
  const saveMutation = useMutation({
    mutationFn: (config: PipelineConfig) => pipelineApi.create(config),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['pipelines'] });
      setSaveError(null);
    },
    onError: (err: Error) => {
      setSaveError(err.message);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (name: string) => pipelineApi.delete(name),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['pipelines'] });
      if (selectedPipeline && pipelines.find(p => p.name === selectedPipeline) === undefined) {
        setSelectedPipeline(null);
      }
    },
  });

  const matrixMutation = useMutation({
    mutationFn: () => pipelineApi.matrix([]),
    onSuccess: (data: { results: MatrixResult[] }) => {
      setMatrixResults(data.results);
      setMatrixError(null);
    },
    onError: (err: Error) => {
      setMatrixError(err.message);
      setMatrixResults(null);
    },
  });

  // ---- Auto-generate name ----
  const autoName = useMemo(
    () => autoPipelineName(recallStage, rankStage, explainStage, recallK),
    [recallStage, rankStage, explainStage, recallK]
  );

  useEffect(() => {
    if (!useCustomName) {
      setPipelineName(autoName);
    }
  }, [autoName, useCustomName]);

  // ---- Sorted matrix results ----
  const sortedMatrix = useMemo(() => {
    if (!matrixResults) return null;
    const sorted = [...matrixResults];
    sorted.sort((a, b) => {
      const aVal = a[sort.field] ?? -Infinity;
      const bVal = b[sort.field] ?? -Infinity;
      const cmp = aVal > bVal ? 1 : aVal < bVal ? -1 : 0;
      return sort.direction === 'asc' ? cmp : -cmp;
    });
    return sorted;
  }, [matrixResults, sort]);

  // ---- Best values in matrix ----
  const matrixBests = useMemo(() => {
    if (!matrixResults || matrixResults.length === 0) return null;
    const fields: (keyof MatrixResult)[] = [
      'precision_at_5', 'precision_at_10', 'precision_at_20', 'ndcg',
    ];
    const bests: Record<string, number> = {};
    for (const field of fields) {
      const vals = matrixResults.map(r => r[field] as number);
      bests[field] = Math.max(...vals);
    }
    const latencyVals = matrixResults.map(r => r.avg_latency_ms);
    bests['avg_latency_ms'] = Math.min(...latencyVals);
    const costVals = matrixResults.map(r => r.api_cost_usd);
    bests['api_cost_usd'] = Math.min(...costVals);
    return bests;
  }, [matrixResults]);

  // ---- Heatmap agreement data ----
  const agreementMatrix = useMemo(() => {
    if (!matrixResults || matrixResults.length < 2) return null;
    const names = matrixResults.map(r => r.pipeline_name);
    const n = names.length;
    const matrix: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) {
          matrix[i][j] = 1;
          continue;
        }
        // Agreement on precision@10 as a simple proxy: ratio of the lower to the higher
        const pi = matrixResults[i].precision_at_10;
        const pj = matrixResults[j].precision_at_10;
        if (pi === 0 && pj === 0) {
          matrix[i][j] = 1;
        } else {
          matrix[i][j] = Math.min(pi, pj) / Math.max(pi, pj);
        }
      }
    }
    return { names, matrix };
  }, [matrixResults]);

  function heatmapColor(ratio: number): string {
    if (ratio >= 0.95) return 'bg-green-500';
    if (ratio >= 0.85) return 'bg-green-400';
    if (ratio >= 0.7) return 'bg-yellow-400';
    if (ratio >= 0.5) return 'bg-orange-400';
    return 'bg-red-500';
  }

  // ---- Handlers ----
  const handleSave = () => {
    const name = pipelineName.trim();
    if (!name) {
      setSaveError('Pipeline name is required.');
      return;
    }
    if (!rankStage) {
      setSaveError('Rank stage is required.');
      return;
    }
    setSaveError(null);
    saveMutation.mutate({
      name,
      recall_backend: recallStage === 'None' ? null : recallStage,
      rank_backend: rankStage,
      explain_backend: explainStage === 'None' ? null : explainStage,
      recall_k: recallK,
    });
  };

  const handleDelete = (name: string) => {
    deleteMutation.mutate(name);
  };

  const handleRunMatrix = () => {
    setMatrixError(null);
    matrixMutation.mutate();
  };

  const handleSort = (field: SortField) => {
    setSort(prev => ({
      field,
      direction: prev.field === field && prev.direction === 'asc' ? 'desc' : 'asc',
    }));
  };

  const isBestValue = (field: SortField, value: number): boolean => {
    if (!matrixBests) return false;
    return value === matrixBests[field];
  };

  const selectedConfig = useMemo(
    () => pipelines.find(p => p.name === selectedPipeline) ?? null,
    [pipelines, selectedPipeline]
  );

  // ---- No files state ----
  const noFiles = !filesLoading && files && files.length === 0;

  return (
    <div className="space-y-8">
      {/* Page header */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Pipelines</h2>
        <p className="mt-1 text-sm text-gray-500">
          Configure and compare retrieval pipelines combining recall, rank, and explain stages.
        </p>
      </div>

      {/* ================================================================ */}
      {/* Section 1: Pipeline Builder */}
      {/* ================================================================ */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-5">Pipeline Builder</h3>

        {saveError && (
          <div className="rounded-lg bg-red-50 border border-red-200 p-4 mb-5 flex items-start gap-3">
            <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd"
                d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
                clipRule="evenodd" />
            </svg>
            <div className="flex-1">
              <p className="text-sm font-medium text-red-800">Save Failed</p>
              <p className="text-sm text-red-600 mt-0.5">{saveError}</p>
            </div>
            <button onClick={() => setSaveError(null)} className="text-red-400 hover:text-red-600">
              <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd"
                  d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z"
                  clipRule="evenodd" />
              </svg>
            </button>
          </div>
        )}

        {/* Horizontal flow builder */}
        <div className="flex items-end flex-wrap gap-3 mb-6">
          {/* Recall stage */}
          <div className="flex flex-col gap-1.5">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Recall
            </label>
            <select
              value={recallStage}
              onChange={e => setRecallStage(e.target.value)}
              className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                         focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none
                         transition-shadow min-w-[130px]"
            >
              {RECALL_OPTIONS.map(opt => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>

          <div className="flex items-center pb-1">
            <ArrowRightIcon className="w-5 h-5 text-gray-400" />
          </div>

          {/* Rank stage */}
          <div className="flex flex-col gap-1.5">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Rank <span className="text-red-400">*</span>
            </label>
            <select
              value={rankStage}
              onChange={e => setRankStage(e.target.value)}
              className="rounded-lg border border-purple-300 px-3 py-2.5 text-sm bg-purple-50
                         focus:ring-2 focus:ring-purple-500 focus:border-purple-500 outline-none
                         transition-shadow min-w-[160px]"
            >
              {RANK_OPTIONS.map(opt => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>

          <div className="flex items-center pb-1">
            <ArrowRightIcon className="w-5 h-5 text-gray-400" />
          </div>

          {/* Explain stage */}
          <div className="flex flex-col gap-1.5">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Explain
            </label>
            <select
              value={explainStage}
              onChange={e => setExplainStage(e.target.value)}
              className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                         focus:ring-2 focus:ring-green-500 focus:border-green-500 outline-none
                         transition-shadow min-w-[130px]"
            >
              {EXPLAIN_OPTIONS.map(opt => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>

          {/* Recall K slider */}
          <div className="flex flex-col gap-1.5 ml-2">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Recall K: <span className="text-blue-600">{recallK}</span>
            </label>
            <input
              type="range"
              min={50}
              max={500}
              step={10}
              value={recallK}
              onChange={e => setRecallK(Number(e.target.value))}
              className="w-36 h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer
                         accent-blue-600"
            />
          </div>
        </div>

        {/* Pipeline name */}
        <div className="flex items-end gap-3 mb-5">
          <div className="flex flex-col gap-1.5 flex-1 max-w-sm">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Pipeline Name
            </label>
            <input
              type="text"
              value={pipelineName}
              onChange={e => {
                setPipelineName(e.target.value);
                setUseCustomName(true);
              }}
              placeholder={autoName}
              className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                         focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none
                         transition-shadow"
            />
          </div>
          <button
            onClick={() => {
              setUseCustomName(false);
              setPipelineName(autoName);
            }}
            className="px-3 py-2.5 text-xs font-medium text-gray-500 bg-gray-100 rounded-lg
                       hover:bg-gray-200 transition-colors"
            title="Reset to auto-generated name"
          >
            Auto
          </button>

          {/* Save button */}
          <button
            onClick={handleSave}
            disabled={saveMutation.isPending}
            className="px-5 py-2.5 text-sm font-semibold text-white bg-blue-600 rounded-lg
                       hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed
                       transition-colors flex items-center gap-2"
          >
            {saveMutation.isPending ? (
              <>
                <Spinner className="w-4 h-4" />
                Saving...
              </>
            ) : (
              <>
                <CheckIcon className="w-4 h-4" />
                Save Pipeline
              </>
            )}
          </button>
        </div>

        {/* Saved pipelines list */}
        <div className="border-t border-gray-100 pt-5">
          <h4 className="text-sm font-semibold text-gray-700 mb-3">
            Saved Pipelines
            {pipelines.length > 0 && (
              <span className="ml-2 text-xs text-gray-400 font-normal">
                ({pipelines.length})
              </span>
            )}
          </h4>

          {pipelinesLoading && (
            <div className="flex items-center gap-2 text-sm text-gray-400 py-3">
              <Spinner className="w-4 h-4" />
              Loading pipelines...
            </div>
          )}

          {pipelinesError && (
            <p className="text-sm text-red-500 py-3">Failed to load pipelines.</p>
          )}

          {!pipelinesLoading && !pipelinesError && pipelines.length === 0 && (
            <p className="text-sm text-gray-400 py-3">
              No saved pipelines. Configure stages above and save your first pipeline.
            </p>
          )}

          {pipelines.length > 0 && (
            <div className="space-y-2">
              {pipelines.map(p => (
                <div
                  key={p.name}
                  className={`flex items-center justify-between p-3 rounded-lg border transition-colors cursor-pointer ${
                    selectedPipeline === p.name
                      ? 'border-blue-300 bg-blue-50 ring-1 ring-blue-200'
                      : 'border-gray-200 hover:border-gray-300 bg-white'
                  }`}
                  onClick={() => setSelectedPipeline(selectedPipeline === p.name ? null : p.name)}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <span className="text-sm font-medium text-gray-900 truncate">{p.name}</span>
                    <span className="hidden sm:inline-flex">
                      <PipelineFlowDiagram config={p} />
                    </span>
                  </div>

                  <div className="flex items-center gap-2 flex-shrink-0 ml-3">
                    {selectedPipeline === p.name && (
                      <span className="text-xs text-blue-600 font-medium">Selected</span>
                    )}
                    <button
                      onClick={e => {
                        e.stopPropagation();
                        handleDelete(p.name);
                      }}
                      disabled={deleteMutation.isPending}
                      className="p-1.5 rounded-md text-gray-300 hover:text-red-500 hover:bg-red-50
                                 transition-colors disabled:opacity-50"
                      title={`Delete "${p.name}"`}
                    >
                      <TrashIcon className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* ================================================================ */}
      {/* Section 2: Matrix Comparison */}
      {/* ================================================================ */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-5">Matrix Comparison</h3>
        <p className="text-sm text-gray-500 mb-5">
          Run all saved pipelines against the same batch and compare precision, NDCG, latency, and cost.
        </p>

        {/* Controls */}
        <div className="flex flex-wrap items-end gap-4 mb-5">
          <div className="flex flex-col gap-1.5">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Source File
            </label>
            {filesLoading ? (
              <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                <Spinner className="w-4 h-4" /> Loading...
              </div>
            ) : (
              <select
                value={matrixSourceId}
                onChange={e => setMatrixSourceId(e.target.value)}
                className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                           focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none
                           transition-shadow min-w-[200px]"
              >
                <option value="">All source files</option>
                {files?.map(f => (
                  <option key={f.id} value={f.id}>
                    {f.title ?? f.filename}
                  </option>
                ))}
              </select>
            )}
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
              Batch Size
            </label>
            <select
              value={matrixCount}
              onChange={e => setMatrixCount(Number(e.target.value))}
              className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                         focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none
                         transition-shadow"
            >
              <option value={20}>20</option>
              <option value={50}>50</option>
              <option value={100}>100</option>
              <option value={200}>200</option>
            </select>
          </div>

          <button
            onClick={handleRunMatrix}
            disabled={matrixMutation.isPending || pipelines.length === 0}
            className="px-5 py-2.5 text-sm font-semibold text-white bg-indigo-600 rounded-lg
                       hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed
                       transition-colors flex items-center gap-2"
          >
            {matrixMutation.isPending ? (
              <>
                <Spinner className="w-4 h-4" />
                Running Matrix...
              </>
            ) : (
              <>
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M4 5a1 1 0 011-1h4a1 1 0 010 2H5a1 1 0 01-1-1zm0 6a1 1 0 011-1h4a1 1 0 010 2H5a1 1 0 01-1-1zm0 6a1 1 0 011-1h4a1 1 0 010 2H5a1 1 0 01-1-1zm12-6a1 1 0 011-1h4a1 1 0 010 2h-4a1 1 0 01-1-1zm0 6a1 1 0 011-1h4a1 1 0 010 2h-4a1 1 0 01-1-1zm-3-12a1 1 0 011-1h4a1 1 0 110 2h-4a1 1 0 01-1-1z" />
                </svg>
                Run Matrix
              </>
            )}
          </button>
        </div>

        {/* Matrix error */}
        {matrixError && (
          <div className="rounded-lg bg-red-50 border border-red-200 p-4 mb-5 flex items-start gap-3">
            <svg className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd"
                d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
                clipRule="evenodd" />
            </svg>
            <div>
              <p className="text-sm font-medium text-red-800">Matrix Run Failed</p>
              <p className="text-sm text-red-600 mt-0.5">{matrixError}</p>
            </div>
          </div>
        )}

        {/* Matrix loading */}
        {matrixMutation.isPending && (
          <div className="flex flex-col items-center justify-center py-12 gap-4">
            <Spinner className="w-8 h-8 text-indigo-600" />
            <p className="text-sm text-gray-600 font-medium">
              Running {pipelines.length} pipeline{pipelines.length !== 1 ? 's' : ''} on the matrix...
            </p>
          </div>
        )}

        {/* Empty matrix: no pipelines */}
        {!matrixMutation.isPending && pipelines.length === 0 && !matrixResults && (
          <div className="text-center py-12">
            <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-gray-50 flex items-center justify-center">
              <svg className="w-8 h-8 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M4 5a1 1 0 011-1h4a1 1 0 010 2H5a1 1 0 01-1-1zm0 6a1 1 0 011-1h4a1 1 0 010 2H5a1 1 0 01-1-1zm0 6a1 1 0 011-1h4a1 1 0 010 2H5a1 1 0 01-1-1zm12-6a1 1 0 011-1h4a1 1 0 010 2h-4a1 1 0 01-1-1zm0 6a1 1 0 011-1h4a1 1 0 010 2h-4a1 1 0 01-1-1zm-3-12a1 1 0 011-1h4a1 1 0 110 2h-4a1 1 0 01-1-1z" />
              </svg>
            </div>
            <h4 className="text-base font-semibold text-gray-900 mb-1">No Pipelines</h4>
            <p className="text-sm text-gray-500 max-w-sm mx-auto">
              Save at least one pipeline in the builder above to run a matrix comparison.
            </p>
          </div>
        )}

        {/* Empty matrix: no results yet */}
        {!matrixMutation.isPending && pipelines.length > 0 && !matrixResults && (
          <div className="text-center py-12">
            <p className="text-sm text-gray-400">
              Click "Run Matrix" to compare all pipelines head-to-head.
            </p>
          </div>
        )}

        {/* Matrix results */}
        {sortedMatrix && sortedMatrix.length > 0 && (
          <>
            {/* Results table */}
            <div className="overflow-x-auto mb-6">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-gray-200 bg-gray-50">
                    {([
                      ['pipeline_name', 'Pipeline Name', 'text-left', 'min-w-[160px]'],
                      ['precision_at_5', 'Precision@5', 'text-center', 'min-w-[100px]'],
                      ['precision_at_10', 'Precision@10', 'text-center', 'min-w-[100px]'],
                      ['precision_at_20', 'Precision@20', 'text-center', 'min-w-[100px]'],
                      ['ndcg', 'NDCG', 'text-center', 'min-w-[90px]'],
                      ['avg_latency_ms', 'Latency', 'text-center', 'min-w-[90px]'],
                      ['api_cost_usd', 'Cost', 'text-center', 'min-w-[80px]'],
                    ] as [SortField, string, string, string][]).map(([field, label, align, style]) => (
                      <th
                        key={field}
                        className={`${align} px-4 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider cursor-pointer select-none hover:text-gray-700 transition-colors ${style}`}
                        onClick={() => handleSort(field)}
                      >
                        <div className={`flex items-center gap-1 ${align === 'text-center' ? 'justify-center' : ''}`}>
                          {label}
                          {sort.field === field && (
                            sort.direction === 'asc' ? <SortAscIcon /> : <SortDescIcon />
                          )}
                        </div>
                      </th>
                    ))}
                    <th className="text-center px-4 py-3 font-medium text-gray-500 text-xs uppercase tracking-wider min-w-[120px]">
                      Actions
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                  {sortedMatrix.map(r => (
                    <tr key={r.pipeline_name} className="hover:bg-gray-50/50 transition-colors">
                      <td className="px-4 py-3">
                        <span className="text-sm font-medium text-gray-900">{r.pipeline_name}</span>
                      </td>
                      {(['precision_at_5', 'precision_at_10', 'precision_at_20', 'ndcg'] as const).map(field => (
                        <td
                          key={field}
                          className={`px-4 py-3 text-center ${
                            isBestValue(field, r[field])
                              ? 'bg-green-50 font-semibold text-green-700'
                              : 'text-gray-700'
                          }`}
                        >
                          <span className="text-sm font-mono">
                            {formatPrecision(r[field])}
                          </span>
                        </td>
                      ))}
                      <td
                        className={`px-4 py-3 text-center ${
                          isBestValue('avg_latency_ms', r.avg_latency_ms)
                            ? 'bg-green-50 font-semibold text-green-700'
                            : 'text-gray-700'
                        }`}
                      >
                        <span className="text-sm font-mono">{formatMs(r.avg_latency_ms)}</span>
                      </td>
                      <td
                        className={`px-4 py-3 text-center ${
                          isBestValue('api_cost_usd', r.api_cost_usd)
                            ? 'bg-green-50 font-semibold text-green-700'
                            : 'text-gray-700'
                        }`}
                      >
                        <span className="text-sm font-mono">{formatCost(r.api_cost_usd)}</span>
                      </td>
                      <td className="px-4 py-3 text-center">
                        <button
                          onClick={() => setSelectedPipeline(r.pipeline_name)}
                          className="px-3 py-1.5 text-xs font-medium text-indigo-600 bg-indigo-50
                                     rounded-lg hover:bg-indigo-100 transition-colors
                                     flex items-center gap-1 mx-auto"
                        >
                          <StarIcon className="w-3 h-3" />
                          Set as Default
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Heatmap: inter-pipeline agreement */}
            {agreementMatrix && agreementMatrix.names.length >= 2 && (
              <div className="border-t border-gray-100 pt-6">
                <h4 className="text-base font-semibold text-gray-900 mb-3">Pipeline Agreement Heatmap</h4>
                <p className="text-xs text-gray-500 mb-4">
                  Ratio of lower to higher Precision@10 between each pipeline pair.
                  Darker green = higher agreement (more similar results).
                </p>

                <div className="overflow-x-auto">
                  <table className="text-xs">
                    <thead>
                      <tr>
                        <th className="px-2 py-1 text-left font-medium text-gray-500 uppercase"></th>
                        {agreementMatrix.names.map(name => (
                          <th
                            key={name}
                            className="px-2 py-1 text-center font-medium text-gray-500 uppercase max-w-[80px]"
                          >
                            <span className="truncate block max-w-[80px]" title={name}>
                              {name.length > 10 ? name.slice(0, 10) + '…' : name}
                            </span>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {agreementMatrix.names.map((rowName, i) => (
                        <tr key={rowName}>
                          <td className="px-2 py-1 text-left font-medium text-gray-700 max-w-[80px]">
                            <span className="truncate block max-w-[80px]" title={rowName}>
                              {rowName.length > 10 ? rowName.slice(0, 10) + '…' : rowName}
                            </span>
                          </td>
                          {agreementMatrix.names.map((colName, j) => {
                            const ratio = agreementMatrix.matrix[i][j];
                            return (
                              <td key={colName} className="px-2 py-1">
                                <div className="flex items-center justify-center">
                                  <div
                                    className={`w-10 h-7 rounded flex items-center justify-center ${
                                      i === j ? 'bg-gray-200' : heatmapColor(ratio)
                                    }`}
                                    title={`${rowName} vs ${colName}: ${(ratio * 100).toFixed(0)}% agreement`}
                                  >
                                    <span className={`text-[10px] font-bold ${
                                      ratio >= 0.85 && i !== j ? 'text-white' : ratio >= 0.7 ? 'text-gray-800' : 'text-white'
                                    }`}>
                                      {i === j ? '-' : `${(ratio * 100).toFixed(0)}`}
                                    </span>
                                  </div>
                                </div>
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Heatmap legend */}
                <div className="flex items-center gap-3 mt-4 text-xs text-gray-500">
                  <span className="font-medium text-gray-700">Agreement:</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-green-500" /> High</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-green-400" /> Good</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-yellow-400" /> Medium</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-orange-400" /> Low</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-red-500" /> Poor</span>
                </div>
              </div>
            )}
          </>
        )}

        {/* Empty matrix results */}
        {sortedMatrix && sortedMatrix.length === 0 && (
          <div className="text-center py-12">
            <h4 className="text-base font-semibold text-gray-900 mb-1">No Results</h4>
            <p className="text-sm text-gray-500">The matrix run returned no results.</p>
          </div>
        )}
      </div>

      {/* ================================================================ */}
      {/* Section 3: Pipeline Detail */}
      {/* ================================================================ */}
      {selectedConfig && (
        <div className="bg-white rounded-xl border border-blue-200 shadow-sm p-6 ring-1 ring-blue-100">
          <div className="flex items-center justify-between mb-5">
            <h3 className="text-lg font-semibold text-gray-900">
              Pipeline Detail: <span className="text-blue-600">{selectedConfig.name}</span>
            </h3>
            <button
              onClick={() => setSelectedPipeline(null)}
              className="text-sm text-gray-400 hover:text-gray-600 transition-colors"
            >
              Close
            </button>
          </div>

          {/* Stage flow diagram */}
          <div className="mb-6">
            <h4 className="text-sm font-semibold text-gray-700 mb-3">Pipeline Stages</h4>
            <PipelineFlowDiagram config={selectedConfig} />
          </div>

          {/* Run controls */}
          <div className="flex flex-wrap items-end gap-4 mb-5 pb-5 border-b border-gray-100">
            <div className="flex flex-col gap-1.5">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
                Source File
              </label>
              {filesLoading ? (
                <div className="flex items-center gap-2 text-sm text-gray-400 py-2.5">
                  <Spinner className="w-4 h-4" /> Loading...
                </div>
              ) : (
                <select
                  value={detailSourceId}
                  onChange={e => setDetailSourceId(e.target.value)}
                  className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                             focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none
                             transition-shadow min-w-[200px]"
                >
                  <option value="">All source files</option>
                  {files?.map(f => (
                    <option key={f.id} value={f.id}>
                      {f.title ?? f.filename}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="flex flex-col gap-1.5">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
                Batch Size
              </label>
              <select
                value={detailCount}
                onChange={e => setDetailCount(Number(e.target.value))}
                className="rounded-lg border border-gray-300 px-3 py-2.5 text-sm bg-white
                           focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none
                           transition-shadow"
              >
                <option value={10}>10</option>
                <option value={30}>30</option>
                <option value={50}>50</option>
                <option value={100}>100</option>
              </select>
            </div>

            <button
              onClick={() => refetchPipelineRun()}
              className="px-5 py-2.5 text-sm font-semibold text-white bg-blue-600 rounded-lg
                         hover:bg-blue-700 transition-colors flex items-center gap-2"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              Run Pipeline
            </button>
          </div>

          {/* Pipeline run results */}
          {pipelineRunLoading && (
            <div className="flex flex-col items-center justify-center py-8 gap-4">
              <Spinner className="w-6 h-6 text-blue-600" />
              <p className="text-sm text-gray-500">Running pipeline...</p>
            </div>
          )}

          {pipelineRunData && (
            <div className="space-y-5">
              {/* Run metadata */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div className="bg-gray-50 rounded-lg p-4 text-center">
                  <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Latency</p>
                  <p className="text-xl font-bold text-gray-900 mt-1">{formatMs(pipelineRunData.metadata.latency_ms)}</p>
                </div>
                <div className="bg-gray-50 rounded-lg p-4 text-center">
                  <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Cost</p>
                  <p className="text-xl font-bold text-gray-900 mt-1">{formatCost(pipelineRunData.metadata.api_cost_usd)}</p>
                </div>
                <div className="bg-gray-50 rounded-lg p-4 text-center">
                  <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Recall Count</p>
                  <p className="text-xl font-bold text-gray-900 mt-1">{pipelineRunData.metadata.recall_count}</p>
                </div>
                <div className="bg-gray-50 rounded-lg p-4 text-center">
                  <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Results</p>
                  <p className="text-xl font-bold text-gray-900 mt-1">{pipelineRunData.sentences.length}</p>
                </div>
              </div>

              {/* Per-stage latency breakdown */}
              <div>
                <h4 className="text-sm font-semibold text-gray-700 mb-3">Per-Stage Latency Breakdown</h4>
                <div className="space-y-2">
                  {pipelineRunData.metadata.stages_used.map((stage, i) => (
                    <div key={stage} className="flex items-center gap-3">
                      <div className="w-28 text-sm font-medium text-gray-700 capitalize">{stage}</div>
                      <div className="flex-1 h-6 bg-gray-100 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all ${
                            i === 0 ? 'bg-blue-400' : i === 1 ? 'bg-purple-400' : 'bg-green-400'
                          }`}
                          style={{
                            width: `${Math.min(
                              (pipelineRunData.metadata.latency_ms /
                                pipelineRunData.metadata.stages_used.length /
                                pipelineRunData.metadata.latency_ms) * 100,
                              100
                            )}%`,
                          }}
                        />
                      </div>
                      <span className="text-xs font-mono text-gray-500 w-20 text-right">
                        ~{formatMs(Math.round(pipelineRunData.metadata.latency_ms / pipelineRunData.metadata.stages_used.length))}
                      </span>
                    </div>
                  ))}
                  <div className="flex items-center gap-3 pt-1 border-t border-gray-100">
                    <div className="w-28 text-sm font-semibold text-gray-800">Total</div>
                    <div className="flex-1 h-6 bg-blue-600 rounded-full" style={{ width: '100%' }} />
                    <span className="text-xs font-mono font-semibold text-gray-700 w-20 text-right">
                      {formatMs(pipelineRunData.metadata.latency_ms)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Scored sentences */}
              {pipelineRunData.sentences.length > 0 && (
                <div>
                  <h4 className="text-sm font-semibold text-gray-700 mb-3">
                    Recent Run: Top Results
                  </h4>
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="border-b border-gray-100 bg-gray-50">
                          <th className="text-left px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">Sentence</th>
                          <th className="text-center px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider w-24">Score</th>
                          <th className="text-left px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">Explanation</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-50">
                        {pipelineRunData.sentences.slice(0, 20).map(s => (
                          <tr key={s.sentence_id} className="hover:bg-gray-50/50">
                            <td className="px-4 py-2.5 text-gray-900">{s.text}</td>
                            <td className="px-4 py-2.5 text-center">
                              <span className={`text-xs font-mono font-semibold ${
                                s.score >= 0.7 ? 'text-green-600' : s.score >= 0.4 ? 'text-amber-600' : 'text-red-600'
                              }`}>
                                {s.score.toFixed(4)}
                              </span>
                            </td>
                            <td className="px-4 py-2.5 text-gray-500 text-xs max-w-xs truncate">
                              {s.explanation ?? '-'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {pipelineRunData.sentences.length === 0 && (
                <p className="text-sm text-gray-400 text-center py-6">
                  No sentences were returned by this pipeline run.
                </p>
              )}
            </div>
          )}

          {/* No run yet */}
          {!pipelineRunLoading && !pipelineRunData && (
            <p className="text-sm text-gray-400 text-center py-6">
              Click "Run Pipeline" to see results and per-stage latency breakdown.
            </p>
          )}
        </div>
      )}

      {/* No files state */}
      {noFiles && (
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 text-center">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-amber-50 flex items-center justify-center">
            <svg className="w-8 h-8 text-amber-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L4.082 16.5c-.77.833.192 2.5 1.732 2.5z" />
            </svg>
          </div>
          <h3 className="text-lg font-semibold text-gray-900 mb-2">No Source Files Available</h3>
          <p className="text-sm text-gray-500 max-w-md mx-auto">
            Upload subtitle files first to run pipelines and compare results.
          </p>
        </div>
      )}
    </div>
  );
}
