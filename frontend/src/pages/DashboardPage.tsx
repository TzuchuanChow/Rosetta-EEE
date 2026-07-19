import { useQuery } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import { annotationApi, backendApi, uploadApi } from '../api/client';
import type { AnnotationStats, BackendInfo, SourceFile } from '../types';

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export default function DashboardPage() {
  const navigate = useNavigate();

  // Fetch stats
  const { data: stats, isLoading: statsLoading } = useQuery<AnnotationStats>({
    queryKey: ['annotation-stats'],
    queryFn: () => annotationApi.stats(),
  });

  // Fetch backends
  const { data: backendsData, isLoading: backendsLoading } = useQuery<{
    backends: BackendInfo[];
  }>({
    queryKey: ['backends'],
    queryFn: () => backendApi.list(),
  });

  // Fetch source files
  const { data: files, isLoading: filesLoading } = useQuery<SourceFile[]>({
    queryKey: ['source-files'],
    queryFn: () => uploadApi.list(),
  });

  // Derived values
  const backends = backendsData?.backends ?? [];
  const backendsReady = backends.filter((b) => b.is_ready).length;
  const totalSentences = files?.reduce((sum, f) => sum + f.sentence_count, 0) ?? 0;
  const positivePercent =
    stats && stats.total_annotated > 0
      ? ((stats.total_positive / stats.total_annotated) * 100).toFixed(1)
      : '0.0';

  const quickActions = [
    { label: 'Upload Subtitles', to: '/upload', color: 'blue' },
    { label: 'Start Annotating', to: '/annotate', color: 'green' },
    { label: 'Compare Backends', to: '/compare', color: 'purple' },
    { label: 'Export Collection', to: '/export', color: 'amber' },
  ] as const;

  const colorMap: Record<string, { bg: string; text: string; ring: string }> = {
    blue: { bg: 'bg-blue-50', text: 'text-blue-700', ring: 'ring-blue-500/20' },
    green: {
      bg: 'bg-green-50',
      text: 'text-green-700',
      ring: 'ring-green-500/20',
    },
    purple: {
      bg: 'bg-purple-50',
      text: 'text-purple-700',
      ring: 'ring-purple-500/20',
    },
    amber: {
      bg: 'bg-amber-50',
      text: 'text-amber-700',
      ring: 'ring-amber-500/20',
    },
  };

  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Dashboard</h2>
        <p className="mt-1 text-sm text-gray-500">
          Overview of your language learning data and system status.
        </p>
      </div>

      {/* Stat Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Total Sentences */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-5">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-blue-100 flex items-center justify-center flex-shrink-0">
              <svg
                className="w-5 h-5 text-blue-600"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                />
              </svg>
            </div>
            <div className="min-w-0">
              <p className="text-2xl font-bold text-gray-900">
                {filesLoading ? (
                  <span className="inline-block w-12 h-7 bg-gray-200 rounded animate-pulse" />
                ) : (
                  totalSentences.toLocaleString()
                )}
              </p>
              <p className="text-xs text-gray-500 truncate">Sentences Uploaded</p>
            </div>
          </div>
        </div>

        {/* Total Annotations */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-5">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-green-100 flex items-center justify-center flex-shrink-0">
              <svg
                className="w-5 h-5 text-green-600"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4"
                />
              </svg>
            </div>
            <div className="min-w-0">
              <p className="text-2xl font-bold text-gray-900">
                {statsLoading ? (
                  <span className="inline-block w-12 h-7 bg-gray-200 rounded animate-pulse" />
                ) : (
                  (stats?.total_annotated ?? 0).toLocaleString()
                )}
              </p>
              <p className="text-xs text-gray-500 truncate">Annotations Made</p>
            </div>
          </div>
        </div>

        {/* Positive % */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-5">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-emerald-100 flex items-center justify-center flex-shrink-0">
              <svg
                className="w-5 h-5 text-emerald-600"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M13 7h8m0 0v8m0-8l-8 8-4-4-6 6"
                />
              </svg>
            </div>
            <div className="min-w-0">
              <p className="text-2xl font-bold text-gray-900">
                {statsLoading ? (
                  <span className="inline-block w-14 h-7 bg-gray-200 rounded animate-pulse" />
                ) : (
                  `${positivePercent}%`
                )}
              </p>
              <p className="text-xs text-gray-500 truncate">Positive Annotations</p>
            </div>
          </div>
        </div>

        {/* Backends Ready */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-5">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-purple-100 flex items-center justify-center flex-shrink-0">
              <svg
                className="w-5 h-5 text-purple-600"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z"
                />
              </svg>
            </div>
            <div className="min-w-0">
              <p className="text-2xl font-bold text-gray-900">
                {backendsLoading ? (
                  <span className="inline-block w-12 h-7 bg-gray-200 rounded animate-pulse" />
                ) : (
                  `${backendsReady} / ${backends.length}`
                )}
              </p>
              <p className="text-xs text-gray-500 truncate">Backends Ready</p>
            </div>
          </div>
        </div>
      </div>

      {/* Two-column layout */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left column: Recent Activity + Source Files */}
        <div className="space-y-6">
          {/* Quick Actions */}
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-3">
              Quick Actions
            </h3>
            <div className="grid grid-cols-2 gap-3">
              {quickActions.map((action) => {
                const c = colorMap[action.color];
                return (
                  <button
                    key={action.to}
                    onClick={() => navigate(action.to)}
                    className={`flex items-center gap-3 px-4 py-3.5 rounded-xl border border-gray-200
                                bg-white shadow-sm hover:shadow-md hover:ring-2 ${c.ring}
                                transition-all text-left`}
                  >
                    <div
                      className={`w-9 h-9 rounded-lg ${c.bg} flex items-center justify-center flex-shrink-0`}
                    >
                      <svg
                        className={`w-4.5 h-4.5 ${c.text}`}
                        fill="none"
                        stroke="currentColor"
                        viewBox="0 0 24 24"
                      >
                        {action.to === '/upload' && (
                          <path
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            strokeWidth={2}
                            d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
                          />
                        )}
                        {action.to === '/annotate' && (
                          <path
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            strokeWidth={2}
                            d="M15.232 5.232l3.536 3.536m-2.036-5.036a2.5 2.5 0 113.536 3.536L6.5 21.036H3v-3.572L16.732 3.732z"
                          />
                        )}
                        {action.to === '/compare' && (
                          <path
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            strokeWidth={2}
                            d="M3 6l3 1m0 0l-3 9a5.002 5.002 0 006.001 0M6 7l3 9M6 7l6-2m6 2l3-1m-3 1l-3 9a5.002 5.002 0 006.001 0M18 7l3 9m-3-9l-6-2m0-2v2m0 16V5m0 16H9m3 0h3"
                          />
                        )}
                        {action.to === '/export' && (
                          <path
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            strokeWidth={2}
                            d="M12 10v6m0 0l-3-3m3 3l3-3m2 8H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                          />
                        )}
                      </svg>
                    </div>
                    <span className="text-sm font-medium text-gray-700">
                      {action.label}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Recent Activity */}
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-3">
              Recent Activity
            </h3>
            <div className="bg-white rounded-xl border border-gray-200 shadow-sm divide-y divide-gray-100">
              {statsLoading && (
                <div className="p-12 flex items-center justify-center">
                  <svg
                    className="animate-spin w-6 h-6 text-blue-600"
                    fill="none"
                    viewBox="0 0 24 24"
                  >
                    <circle
                      className="opacity-25"
                      cx="12"
                      cy="12"
                      r="10"
                      stroke="currentColor"
                      strokeWidth="4"
                    />
                    <path
                      className="opacity-75"
                      fill="currentColor"
                      d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                    />
                  </svg>
                </div>
              )}

              {!statsLoading && (
                <>
                  {/* Recent Uploads */}
                  {files && files.length > 0 && (
                    <div className="px-5 py-3">
                      <p className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
                        Recently Uploaded Files
                      </p>
                      <ul className="space-y-1.5">
                        {files.slice(0, 3).map((file) => (
                          <li
                            key={file.id}
                            className="flex items-center justify-between text-sm"
                          >
                            <div className="flex items-center gap-2 min-w-0">
                              <svg
                                className="w-4 h-4 text-blue-500 flex-shrink-0"
                                fill="none"
                                stroke="currentColor"
                                viewBox="0 0 24 24"
                              >
                                <path
                                  strokeLinecap="round"
                                  strokeLinejoin="round"
                                  strokeWidth={2}
                                  d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                                />
                              </svg>
                              <span className="text-gray-700 truncate">
                                {file.title ?? file.filename}
                              </span>
                            </div>
                            <span className="text-xs text-gray-400 flex-shrink-0 ml-3">
                              {formatDate(file.uploaded_at)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Recent Annotation Batches */}
                  {stats && stats.recent_batches.length > 0 && (
                    <div className="px-5 py-3">
                      <p className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
                        Recent Annotation Batches
                      </p>
                      <ul className="space-y-1.5">
                        {stats.recent_batches.slice(0, 3).map((batch) => (
                          <li
                            key={batch.batch_id}
                            className="flex items-center justify-between text-sm"
                          >
                            <div className="flex items-center gap-2 min-w-0">
                              <svg
                                className="w-4 h-4 text-green-500 flex-shrink-0"
                                fill="none"
                                stroke="currentColor"
                                viewBox="0 0 24 24"
                              >
                                <path
                                  strokeLinecap="round"
                                  strokeLinejoin="round"
                                  strokeWidth={2}
                                  d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2"
                                />
                              </svg>
                              <span className="text-gray-700 truncate">
                                {batch.backend_name}
                              </span>
                              <span className="inline-flex items-center px-1.5 py-0.5 rounded-full text-xs font-medium bg-gray-100 text-gray-600">
                                {batch.annotation_count} annotations
                              </span>
                            </div>
                            <span className="text-xs text-gray-400 flex-shrink-0 ml-3">
                              {formatDate(batch.created_at)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Recent Exports (placeholder) */}
                  <div className="px-5 py-3">
                    <p className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
                      Recent Exports
                    </p>
                    <p className="text-sm text-gray-400">
                      No exports yet. Export your annotated sentences to Anki or CSV.
                    </p>
                  </div>

                  {/* Completely empty state */}
                  {(!files || files.length === 0) &&
                    (!stats || stats.recent_batches.length === 0) && (
                      <div className="p-12 text-center">
                        <p className="text-gray-400 text-sm">No activity yet.</p>
                        <p className="text-gray-400 text-xs mt-1">
                          Upload a subtitle file to get started.
                        </p>
                      </div>
                    )}
                </>
              )}
            </div>
          </div>
        </div>

        {/* Right column: Per-Backend Status */}
        <div className="space-y-6">
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-3">
              Backend Status
            </h3>

            {backendsLoading && (
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 flex items-center justify-center">
                <svg
                  className="animate-spin w-6 h-6 text-blue-600"
                  fill="none"
                  viewBox="0 0 24 24"
                >
                  <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                  />
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                  />
                </svg>
              </div>
            )}

            {!backendsLoading && backends.length === 0 && (
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-8 text-center">
                <svg
                  className="w-12 h-12 text-gray-300 mx-auto mb-3"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={1.5}
                    d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z"
                  />
                </svg>
                <p className="text-gray-400 text-sm">No backends configured.</p>
              </div>
            )}

            {!backendsLoading && backends.length > 0 && (
              <div className="space-y-3">
                {backends.map((backend) => (
                  <div
                    key={backend.name}
                    className="bg-white rounded-xl border border-gray-200 shadow-sm p-5"
                  >
                    <div className="flex items-start justify-between">
                      <div className="flex items-center gap-3 min-w-0">
                        {/* Status indicator */}
                        <div
                          className={`w-3 h-3 rounded-full flex-shrink-0 mt-1 ${
                            backend.is_ready
                              ? 'bg-green-500'
                              : 'bg-gray-300'
                          }`}
                        />

                        <div className="min-w-0">
                          <h4 className="text-sm font-semibold text-gray-900 truncate capitalize">
                            {backend.name.replace(/_/g, ' ')}
                          </h4>
                          <p className="text-xs text-gray-500 mt-0.5 line-clamp-2">
                            {backend.description}
                          </p>
                        </div>
                      </div>

                      {!backend.is_ready && (
                        <button
                          onClick={() => {
                            backendApi.initialize(backend.name);
                          }}
                          className="flex-shrink-0 ml-3 px-3 py-1.5 text-xs font-medium text-white
                                     bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors"
                        >
                          Initialize
                        </button>
                      )}
                    </div>

                    {/* Footer details */}
                    <div className="mt-3 flex items-center gap-4 text-xs text-gray-500">
                      <span className="flex items-center gap-1">
                        <span
                          className={`inline-block w-2 h-2 rounded-full ${
                            backend.is_ready ? 'bg-green-400' : 'bg-gray-300'
                          }`}
                        />
                        {backend.is_ready ? 'Ready' : 'Not ready'}
                      </span>
                      {backend.is_ready && (
                        <span className="flex items-center gap-1">
                          <svg
                            className="w-3.5 h-3.5"
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              strokeWidth={2}
                              d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"
                            />
                          </svg>
                          Needs retraining
                        </span>
                      )}
                      <span>
                        Min annotations: {backend.min_annotations}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Source Files Summary */}
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-3">
              Source Files Summary
            </h3>

            {filesLoading && (
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-12 flex items-center justify-center">
                <svg
                  className="animate-spin w-6 h-6 text-blue-600"
                  fill="none"
                  viewBox="0 0 24 24"
                >
                  <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                  />
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                  />
                </svg>
              </div>
            )}

            {!filesLoading && (!files || files.length === 0) && (
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-8 text-center">
                <p className="text-gray-400 text-sm">No source files uploaded yet.</p>
              </div>
            )}

            {!filesLoading && files && files.length > 0 && (
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-100 bg-gray-50">
                      <th className="text-left px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Filename
                      </th>
                      <th className="text-left px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Type
                      </th>
                      <th className="text-center px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Sentences
                      </th>
                      <th className="text-center px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        Annotated
                      </th>
                      <th className="text-center px-4 py-2.5 font-medium text-gray-500 text-xs uppercase tracking-wider">
                        %
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-50">
                    {files.map((file) => {
                      const bySource = stats?.by_source?.[file.id];
                      const annotated = bySource?.total ?? 0;
                      const pct =
                        file.sentence_count > 0
                          ? ((annotated / file.sentence_count) * 100).toFixed(1)
                          : '0.0';

                      return (
                        <tr
                          key={file.id}
                          className="hover:bg-gray-50/50 transition-colors"
                        >
                          <td className="px-4 py-2.5">
                            <span className="font-medium text-gray-900 text-xs truncate block max-w-[180px]">
                              {file.filename}
                            </span>
                          </td>
                          <td className="px-4 py-2.5">
                            <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700">
                              {file.media_type}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 text-center">
                            <span className="text-gray-700 font-medium">
                              {file.sentence_count.toLocaleString()}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 text-center">
                            <span className="text-gray-700 font-medium">
                              {annotated.toLocaleString()}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 text-center">
                            {/* Progress bar */}
                            <div className="flex items-center gap-2">
                              <div className="flex-1 h-1.5 bg-gray-100 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-green-500 rounded-full transition-all"
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                              <span className="text-xs text-gray-500 w-10 text-right">
                                {pct}%
                              </span>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
