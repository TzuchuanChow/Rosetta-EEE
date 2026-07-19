import { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { evaluationApi } from '../api/client';
import type { MetricsEntry } from '../types';

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric',
    hour: '2-digit', minute: '2-digit',
  });
}

export default function EvaluationPage() {
  const [runResultRaw, setRunResult] = useState<Record<string, unknown> | null>(null);
  const runResult = runResultRaw as { backend_name: string; version: number; train_size: number; test_size: number; metrics: Record<string, number>; batch_id: string } | null;

  const { data: metricsData, isLoading, refetch } = useQuery<{ items: MetricsEntry[]; total: number }>({
    queryKey: ['evaluation-metrics'],
    queryFn: () => evaluationApi.metrics(50),
  });

  const runMutation = useMutation({
    mutationFn: () => evaluationApi.run('fewshot_llm'),
    onSuccess: (data) => {
      setRunResult(data as unknown as Record<string, unknown>);
      refetch();
    },
  });

  const metrics = metricsData?.items ?? [];

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Evaluation</h2>
        <p className="mt-1 text-sm text-gray-500">
          Measure backend scoring accuracy against held-out annotations.
        </p>
      </div>

      {/* Run Evaluation */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Run Evaluation</h3>
        <p className="text-sm text-gray-500 mb-4">
          Performs stratified 80/20 train/test split on all annotations, trains Backend A,
          scores the test set, and computes accuracy, precision, recall, and F1.
        </p>
        <button
          type="button"
          onClick={() => runMutation.mutate()}
          disabled={runMutation.isPending}
          className="inline-flex items-center gap-2 rounded-lg px-5 py-2.5 text-sm font-medium
                     bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50
                     focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2
                     transition-colors"
        >
          {runMutation.isPending ? (
            <span className="inline-block w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
          ) : null}
          {runMutation.isPending ? 'Running...' : 'Run Evaluation'}
        </button>

        {runResult && (
          <div className="mt-4 p-4 bg-blue-50 rounded-lg border border-blue-200">
            <p className="text-sm font-medium text-blue-800 mb-2">Evaluation Complete</p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              {Object.entries(runResult.metrics).map(([key, value]) => (
                <div key={key} className="text-center">
                  <p className="text-2xl font-bold text-blue-700">{(value as number * 100).toFixed(1)}%</p>
                  <p className="text-xs text-blue-500 uppercase tracking-wider">{key}</p>
                </div>
              ))}
            </div>
            <p className="text-xs text-blue-400 mt-2">
              Version {runResult.version} · Train: {runResult.train_size} · Test: {runResult.test_size}
            </p>
          </div>
        )}
      </div>

      {/* Metrics History */}
      <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Metrics History</h3>

        {isLoading ? (
          <div className="flex items-center justify-center py-8">
            <span className="inline-block w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
          </div>
        ) : metrics.length === 0 ? (
          <p className="text-sm text-gray-400 text-center py-8">
            No evaluation data yet. Run an evaluation to see metrics.
          </p>
        ) : (
          <>
            {/* F1 Score Bar */}
            {metrics[0] && (
              <div className="mb-6 p-4 bg-purple-50 rounded-lg border border-purple-200">
                <p className="text-xs text-purple-500 uppercase tracking-wider mb-1">Latest F1 Score</p>
                {metrics[0].f1_score !== null ? (
                  <div className="flex items-center gap-3">
                    <span className="text-3xl font-bold text-purple-700">
                      {(metrics[0].f1_score * 100).toFixed(1)}%
                    </span>
                    <div className="flex-1 h-3 bg-purple-200 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-purple-500 rounded-full transition-all"
                        style={{ width: `${metrics[0].f1_score * 100}%` }}
                      />
                    </div>
                  </div>
                ) : (
                  <span className="text-gray-400">N/A</span>
                )}
              </div>
            )}

            {/* Metrics Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-gray-200">
                    <th className="text-left px-3 py-2 font-medium text-gray-500">Date</th>
                    <th className="text-center px-3 py-2 font-medium text-gray-500">Ver</th>
                    <th className="text-center px-3 py-2 font-medium text-gray-500">Acc</th>
                    <th className="text-center px-3 py-2 font-medium text-gray-500">Prec</th>
                    <th className="text-center px-3 py-2 font-medium text-gray-500">Recall</th>
                    <th className="text-center px-3 py-2 font-medium text-gray-500">F1</th>
                    <th className="text-center px-3 py-2 font-medium text-gray-500">#Ann</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.map((m) => (
                    <tr key={`${m.backend_name}-${m.version}`} className="border-b border-gray-100 hover:bg-gray-50">
                      <td className="px-3 py-2 text-gray-500 text-xs">{formatDate(m.created_at)}</td>
                      <td className="px-3 py-2 text-center font-mono text-xs">{m.version}</td>
                      {(['accuracy', 'precision', 'recall', 'f1_score'] as const).map((field) => {
                        const val = m[field] as number | null;
                        const isGood = val !== null && val !== undefined && val >= 0.7;
                        const isMid = val !== null && val !== undefined && val >= 0.4;
                        return (
                          <td key={field} className="px-3 py-2 text-center">
                            <span className={`inline-flex items-center gap-1.5 text-xs font-mono ${isGood ? 'text-green-600' : isMid ? 'text-amber-600' : 'text-red-600'}`}>
                              <span className={`inline-block w-1.5 h-1.5 rounded-full ${isGood ? 'bg-green-500' : isMid ? 'bg-amber-500' : 'bg-red-500'}`} />
                              {val !== null ? (val * 100).toFixed(1) : '-'}
                            </span>
                          </td>
                        );
                      })}
                      <td className="px-3 py-2 text-center text-xs text-gray-500">{m.annotation_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}