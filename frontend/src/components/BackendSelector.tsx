import { type FC, type KeyboardEvent } from 'react';
import type { BackendInfo } from '../types';

interface BackendSelectorProps {
  backends: BackendInfo[];
  selected: string | null;
  onSelect: (name: string) => void;
  mode: 'single' | 'multi';
  selectedList?: string[];
  onToggle?: (name: string) => void;
}

function formatBackendName(raw: string): string {
  const mapping: Record<string, string> = {
    fewshot_llm: 'Few-Shot LLM',
    embedding_rerank: 'Embedding + Rerank',
    setfit_classifier: 'SetFit Classifier',
  };
  if (mapping[raw]) return mapping[raw];
  return raw
    .split('_')
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

function statusBadge(backend: BackendInfo) {
  if (backend.is_ready) {
    return { label: 'Ready', className: 'bg-green-100 text-green-800 border-green-300' };
  }
  return { label: 'Needs Init', className: 'bg-yellow-100 text-yellow-800 border-yellow-300' };
}

const BackendSelector: FC<BackendSelectorProps> = ({
  backends,
  selected,
  onSelect,
  mode,
  selectedList = [],
  onToggle,
}) => {
  const handleKeyDown = (cb: () => void) => (e: KeyboardEvent<HTMLLabelElement>) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      cb();
    }
  };

  if (backends.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-gray-300 bg-gray-50 p-8 text-center">
        <p className="text-sm text-gray-500">No backends available.</p>
      </div>
    );
  }

  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3" role="group" aria-label="Backend selection">
      {backends.map((backend) => {
        const displayName = formatBackendName(backend.name);
        const badge = statusBadge(backend);

        const isSelected = mode === 'single'
          ? selected === backend.name
          : selectedList.includes(backend.name);

        const inputId = `backend-${backend.name}`;

        return (
          <label
            key={backend.name}
            htmlFor={inputId}
            onKeyDown={handleKeyDown(() => {
              if (mode === 'single') {
                onSelect(backend.name);
              } else {
                onToggle?.(backend.name);
              }
            })}
            className={`relative flex cursor-pointer flex-col gap-3 rounded-xl border-2 p-5 transition-all
              hover:shadow-md focus-within:ring-2 focus-within:ring-blue-400 focus-within:ring-offset-2
              ${
                isSelected
                  ? 'border-blue-500 bg-blue-50 shadow-sm'
                  : 'border-gray-200 bg-white'
              }`}
            tabIndex={0}
            role={mode === 'single' ? 'radio' : 'checkbox'}
            aria-checked={isSelected}
          >
            {/* Hidden native input for accessibility and form semantics */}
            <input
              id={inputId}
              type={mode === 'single' ? 'radio' : 'checkbox'}
              name="backend-selector"
              checked={isSelected}
              onChange={() => {
                if (mode === 'single') {
                  onSelect(backend.name);
                } else {
                  onToggle?.(backend.name);
                }
              }}
              className="sr-only"
            />

            {/* Status badge + selection indicator */}
            <div className="flex items-center justify-between">
              <span
                className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${badge.className}`}
                aria-label={`Status: ${badge.label}`}
              >
                {badge.label}
              </span>

              {mode === 'single' ? (
                <span
                  className={`flex h-5 w-5 items-center justify-center rounded-full border-2 transition-colors ${
                    isSelected
                      ? 'border-blue-500 bg-blue-500'
                      : 'border-gray-300 bg-white'
                  }`}
                  aria-hidden="true"
                >
                  {isSelected && (
                    <span className="h-2 w-2 rounded-full bg-white" />
                  )}
                </span>
              ) : (
                <span
                  className={`flex h-5 w-5 items-center justify-center rounded border-2 transition-colors ${
                    isSelected
                      ? 'border-blue-500 bg-blue-500'
                      : 'border-gray-300 bg-white'
                  }`}
                  aria-hidden="true"
                >
                  {isSelected && (
                    <svg className="h-3 w-3 text-white" fill="none" stroke="currentColor" strokeWidth={3} viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                    </svg>
                  )}
                </span>
              )}
            </div>

            {/* Backend name */}
            <h3 className="text-base font-semibold text-gray-900">{displayName}</h3>

            {/* Description */}
            <p className="text-sm text-gray-500 leading-relaxed flex-1">
              {backend.description}
            </p>

            {/* Min annotations */}
            <p className="text-xs text-gray-400">
              Min annotations: <span className="font-medium text-gray-600">{backend.min_annotations}</span>
            </p>
          </label>
        );
      })}
    </div>
  );
};

export default BackendSelector;
