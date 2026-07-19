import { type FC, useState, useCallback, useEffect } from 'react';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ScreenshotGroup {
  sentence_id: string;
  /** One or more image paths (URLs). Index 0 = start, 1 = mid, 2 = end. */
  paths: string[];
  /** Human-readable labels for each path, e.g. ["start", "mid", "end"]. */
  labels?: string[];
  /** Optional sentence text displayed as an overlay on the card. */
  sentenceText?: string;
  /** Timestamp (in seconds) displayed on the card. */
  timestamp?: string;
}

export interface ScreenshotViewerProps {
  screenshots: ScreenshotGroup[];
  compact?: boolean;
  onSelect?: (sentenceId: string) => void;
  selectedId?: string | null;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Use the midpoint frame as the primary thumbnail, falling back to the first frame. */
function getPrimaryIndex(paths: string[], labels?: string[]): number {
  if (paths.length === 0) return 0;
  if (labels) {
    const mid = labels.findIndex((l) => l === 'mid' || l === 'midpoint');
    if (mid !== -1) return mid;
  }
  // Default: second frame is usually midpoint; if only one, use 0.
  return paths.length >= 2 ? 1 : 0;
}

/** Format milliseconds into M:SS or H:MM:SS depending on duration. */
function formatTimestamp(ms: number): string {
  const seconds = Math.floor(ms / 1000);
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }
  return `${m}:${String(s).padStart(2, '0')}`;
}

// ---------------------------------------------------------------------------
// Enlargement modal sub-component
// ---------------------------------------------------------------------------

interface LightboxProps {
  group: ScreenshotGroup;
  /** Current frame index within the group. */
  frameIndex: number;
  onClose: () => void;
  onPrev: () => void;
  onNext: () => void;
}

const Lightbox: FC<LightboxProps> = ({ group, frameIndex, onClose, onPrev, onNext }) => {
  // Close on Escape
  useEffect(() => {
    const handler = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      if (e.key === 'ArrowLeft') onPrev();
      if (e.key === 'ArrowRight') onNext();
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [onClose, onPrev, onNext]);

  const hasMultiple = group.paths.length > 1;
  const currentPath = group.paths[frameIndex] ?? group.paths[0];
  const label = group.labels?.[frameIndex] ?? `Frame ${frameIndex + 1}`;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Enlarged screenshot view"
    >
      {/* Close button — fixed position, always visible */}
      <button
        type="button"
        onClick={onClose}
        className="absolute top-4 right-4 z-10 rounded-full bg-white/10 p-2 text-white
                   hover:bg-white/25 transition-colors focus:outline-none focus:ring-2
                   focus:ring-white/60"
        aria-label="Close enlarged view"
      >
        <svg aria-hidden="true" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth={2} viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>

      {/* Frame counter */}
      {hasMultiple && (
        <span className="absolute top-4 left-4 z-10 rounded-lg bg-white/10 px-3 py-1 text-sm text-white">
          {frameIndex + 1} / {group.paths.length}
          <span className="ml-2 text-white/60 capitalize">{label}</span>
        </span>
      )}

      {/* Prev arrow */}
      {hasMultiple && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onPrev();
          }}
          className="absolute left-4 top-1/2 z-10 -translate-y-1/2 rounded-full bg-white/10 p-3
                     text-white hover:bg-white/25 transition-colors focus:outline-none
                     focus:ring-2 focus:ring-white/60"
          aria-label="Previous frame"
        >
          <svg aria-hidden="true" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth={2} viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" d="M15 19l-7-7 7-7" />
          </svg>
        </button>
      )}

      {/* The image — stop click propagation so we don't close on image click */}
      <img
        src={currentPath}
        alt={`Screenshot — ${label}`}
        className="max-h-[90vh] max-w-[90vw] rounded-lg object-contain shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      />

      {/* Next arrow */}
      {hasMultiple && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onNext();
          }}
          className="absolute right-4 top-1/2 z-10 -translate-y-1/2 rounded-full bg-white/10 p-3
                     text-white hover:bg-white/25 transition-colors focus:outline-none
                     focus:ring-2 focus:ring-white/60"
          aria-label="Next frame"
        >
          <svg aria-hidden="true" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth={2} viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7" />
          </svg>
        </button>
      )}
    </div>
  );
};

// ---------------------------------------------------------------------------
// Screenshot card sub-component
// ---------------------------------------------------------------------------

interface ScreenshotCardProps {
  group: ScreenshotGroup;
  compact: boolean;
  isSelected: boolean;
  onClick: (sentenceId: string) => void;
  onEnlarge: (group: ScreenshotGroup) => void;
}

const ScreenshotCard: FC<ScreenshotCardProps> = ({
  group,
  compact,
  isSelected,
  onClick,
  onEnlarge,
}) => {
  const primaryIdx = getPrimaryIndex(group.paths, group.labels);
  const primaryPath = group.paths[primaryIdx] ?? '';
  const hasMultiple = group.paths.length > 1;

  return (
    <div
      onClick={() => onClick(group.sentence_id)}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onClick(group.sentence_id);
        }
      }}
      role="button"
      tabIndex={0}
      aria-label={`Screenshot for sentence ${group.sentenceText ?? group.sentence_id}${isSelected ? ' — selected' : ''}`}
      className={`
        group relative overflow-hidden rounded-xl border-2 transition-all duration-200
        cursor-pointer bg-gray-100
        ${isSelected
          ? 'border-blue-500 shadow-[0_0_12px_rgba(59,130,246,0.5)] ring-2 ring-blue-400/40'
          : 'border-gray-200 shadow-sm hover:shadow-md hover:border-gray-300'
        }
        ${compact ? 'aspect-video' : 'aspect-video'}
      `}
    >
      {/* Thumbnail image */}
      <img
        src={primaryPath}
        alt={group.sentenceText ?? 'Screenshot thumbnail'}
        loading="lazy"
        className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
      />

      {/* Frame indicator dots (when multiple frames available) */}
      {hasMultiple && !compact && (
        <div className="absolute bottom-10 left-1/2 flex -translate-x-1/2 gap-1.5">
          {group.paths.map((_, idx) => (
            <span
              key={idx}
              className={`block h-2 w-2 rounded-full transition-colors ${
                idx === primaryIdx
                  ? 'bg-white shadow'
                  : 'bg-white/50 hover:bg-white/80'
              }`}
            />
          ))}
        </div>
      )}

      {/* Sentence text overlay */}
      {!compact && group.sentenceText && (
        <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/70 via-black/40 to-transparent p-3 pt-6">
          <p
            className="text-sm font-medium leading-snug text-white line-clamp-2"
            title={group.sentenceText}
          >
            {group.sentenceText}
          </p>
          {group.timestamp && (
            <span className="mt-0.5 block text-xs text-white/60">{group.timestamp}</span>
          )}
        </div>
      )}

      {/* Enlarge button */}
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          onEnlarge(group);
        }}
        className={`
          absolute top-2 right-2 rounded-lg bg-black/50 p-1.5 text-white
          opacity-0 transition-opacity hover:bg-black/70
          focus:outline-none focus:ring-2 focus:ring-white/60
          group-hover:opacity-100
          ${compact ? 'opacity-100 bg-black/40 top-1 right-1 p-1' : ''}
        `}
        aria-label="Enlarge screenshot"
      >
        <svg aria-hidden="true" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth={2} viewBox="0 0 24 24">
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4"
          />
        </svg>
      </button>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Main ScreenshotViewer component
// ---------------------------------------------------------------------------

const ScreenshotViewer: FC<ScreenshotViewerProps> = ({
  screenshots,
  compact = false,
  onSelect,
  selectedId = null,
}) => {
  const [lightbox, setLightbox] = useState<{ group: ScreenshotGroup; frameIndex: number } | null>(null);

  const openLightbox = useCallback((group: ScreenshotGroup) => {
    const idx = getPrimaryIndex(group.paths, group.labels);
    setLightbox({ group, frameIndex: idx });
  }, []);

  const closeLightbox = useCallback(() => {
    setLightbox(null);
  }, []);

  const prevFrame = useCallback(() => {
    setLightbox((prev) => {
      if (!prev) return null;
      const total = prev.group.paths.length;
      return { ...prev, frameIndex: (prev.frameIndex - 1 + total) % total };
    });
  }, []);

  const nextFrame = useCallback(() => {
    setLightbox((prev) => {
      if (!prev) return null;
      const total = prev.group.paths.length;
      return { ...prev, frameIndex: (prev.frameIndex + 1) % total };
    });
  }, []);

  if (screenshots.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-gray-300 py-16 px-4 text-gray-400">
        <svg aria-hidden="true" className="mb-3 h-10 w-10" fill="none" stroke="currentColor" strokeWidth={1.5} viewBox="0 0 24 24">
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d="M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.41a2.25 2.25 0 013.182 0l2.909 2.91m-18 3.75h16.5a1.5 1.5 0 001.5-1.5V6a1.5 1.5 0 00-1.5-1.5H3.75A1.5 1.5 0 002.25 6v12a1.5 1.5 0 001.5 1.5zm10.5-11.25h.008v.008h-.008V8.25zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0z"
          />
        </svg>
        <p className="text-sm font-medium">No screenshots available</p>
        <p className="mt-1 text-xs">Extract frames from a video to see them here.</p>
      </div>
    );
  }

  return (
    <>
      <div
        className={
          compact
            ? 'grid grid-cols-4 gap-2 sm:grid-cols-6 md:grid-cols-8 lg:grid-cols-10'
            : 'grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4'
        }
      >
        {screenshots.map((group) => (
          <ScreenshotCard
            key={group.sentence_id}
            group={group}
            compact={compact}
            isSelected={selectedId === group.sentence_id}
            onClick={(id) => onSelect?.(id)}
            onEnlarge={openLightbox}
          />
        ))}
      </div>

      {/* Lightbox / enlarged view */}
      {lightbox && (
        <Lightbox
          group={lightbox.group}
          frameIndex={lightbox.frameIndex}
          onClose={closeLightbox}
          onPrev={prevFrame}
          onNext={nextFrame}
        />
      )}
    </>
  );
};

// Re-export the formatTimestamp helper for consumers who want to format raw ms values.
export { formatTimestamp };
export default ScreenshotViewer;
