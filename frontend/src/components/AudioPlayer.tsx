import { type FC, useRef, useState, useEffect, useCallback } from 'react';

interface AudioPlayerProps {
  src: string;
  label?: string;
  compact?: boolean;
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

const AudioPlayer: FC<AudioPlayerProps> = ({ src, label, compact = false }) => {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [buffered, setBuffered] = useState(0);

  // Sync playing state with audio element
  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;

    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    const onEnded = () => setPlaying(false);
    const onTimeUpdate = () => setCurrentTime(el.currentTime);
    const onLoadedMetadata = () => setDuration(el.duration);
    const onProgress = () => {
      if (el.buffered.length > 0) {
        setBuffered(el.buffered.end(el.buffered.length - 1));
      }
    };

    el.addEventListener('play', onPlay);
    el.addEventListener('pause', onPause);
    el.addEventListener('ended', onEnded);
    el.addEventListener('timeupdate', onTimeUpdate);
    el.addEventListener('loadedmetadata', onLoadedMetadata);
    el.addEventListener('progress', onProgress);

    return () => {
      el.removeEventListener('play', onPlay);
      el.removeEventListener('pause', onPause);
      el.removeEventListener('ended', onEnded);
      el.removeEventListener('timeupdate', onTimeUpdate);
      el.removeEventListener('loadedmetadata', onLoadedMetadata);
      el.removeEventListener('progress', onProgress);
    };
  }, [src]);

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {
        // Autoplay blocked or source unavailable
      });
    } else {
      el.pause();
    }
  }, []);

  const handleSeek = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const el = audioRef.current;
      if (!el) return;
      const t = Number(e.target.value);
      el.currentTime = t;
      setCurrentTime(t);
    },
    [],
  );

  const progressPercent = duration > 0 ? (currentTime / duration) * 100 : 0;
  const bufferedPercent = duration > 0 ? (buffered / duration) * 100 : 0;

  // Compact mode: single play/pause button + optional label
  if (compact) {
    return (
      <div
        className="inline-flex items-center gap-2 rounded-lg bg-gray-100 px-3 py-2"
        aria-label={label ? `Audio player: ${label}` : 'Audio player'}
      >
        <audio ref={audioRef} src={src} preload="metadata" />

        <button
          type="button"
          onClick={togglePlay}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full
                     bg-blue-600 text-white hover:bg-blue-700
                     focus:outline-none focus:ring-2 focus:ring-blue-400 focus:ring-offset-2
                     transition-colors"
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? (
            <svg aria-hidden="true" className="h-4 w-4" viewBox="0 0 24 24" fill="currentColor">
              <rect x="6" y="4" width="4" height="16" rx="1" />
              <rect x="14" y="4" width="4" height="16" rx="1" />
            </svg>
          ) : (
            <svg aria-hidden="true" className="h-4 w-4" viewBox="0 0 24 24" fill="currentColor">
              <path d="M8 5.14v14.72a1 1 0 0 0 1.5.86l11-7.36a1 1 0 0 0 0-1.72l-11-7.36A1 1 0 0 0 8 5.14z" />
            </svg>
          )}
        </button>

        {label && (
          <span className="text-sm text-gray-600 truncate max-w-[120px]" title={label}>
            {label}
          </span>
        )}
      </div>
    );
  }

  // Full mode: player bar with progress, time, and label
  return (
    <div
      className="flex flex-col gap-2 rounded-lg bg-gray-100 p-4"
      aria-label={label ? `Audio player: ${label}` : 'Audio player'}
    >
      <audio ref={audioRef} src={src} preload="metadata" />

      {/* Top row: label + time */}
      <div className="flex items-center justify-between">
        {label ? (
          <span className="text-sm font-medium text-gray-700 truncate" title={label}>
            {label}
          </span>
        ) : (
          <span />
        )}
        <span className="text-xs tabular-nums text-gray-500">
          {formatTime(currentTime)} / {formatTime(duration)}
        </span>
      </div>

      {/* Controls row: play button + progress bar */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={togglePlay}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full
                     bg-blue-600 text-white hover:bg-blue-700
                     focus:outline-none focus:ring-2 focus:ring-blue-400 focus:ring-offset-2
                     transition-colors"
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? (
            <svg aria-hidden="true" className="h-4 w-4" viewBox="0 0 24 24" fill="currentColor">
              <rect x="6" y="4" width="4" height="16" rx="1" />
              <rect x="14" y="4" width="4" height="16" rx="1" />
            </svg>
          ) : (
            <svg aria-hidden="true" className="h-4 w-4" viewBox="0 0 24 24" fill="currentColor">
              <path d="M8 5.14v14.72a1 1 0 0 0 1.5.86l11-7.36a1 1 0 0 0 0-1.72l-11-7.36A1 1 0 0 0 8 5.14z" />
            </svg>
          )}
        </button>

        {/* Progress track */}
        <div className="relative flex-1">
          <input
            type="range"
            min={0}
            max={duration || 0}
            step={0.1}
            value={currentTime}
            onChange={handleSeek}
            className="audio-range w-full cursor-pointer appearance-none bg-transparent
                       [&::-webkit-slider-runnable-track]:h-2
                       [&::-webkit-slider-runnable-track]:rounded-full
                       [&::-webkit-slider-runnable-track]:bg-gray-300
                       [&::-webkit-slider-thumb]:-mt-1
                       [&::-webkit-slider-thumb]:h-4
                       [&::-webkit-slider-thumb]:w-4
                       [&::-webkit-slider-thumb]:appearance-none
                       [&::-webkit-slider-thumb]:rounded-full
                       [&::-webkit-slider-thumb]:bg-blue-600
                       [&::-webkit-slider-thumb]:shadow
                       [&::-moz-range-track]:h-2
                       [&::-moz-range-track]:rounded-full
                       [&::-moz-range-track]:bg-gray-300
                       [&::-moz-range-thumb]:h-4
                       [&::-moz-range-thumb]:w-4
                       [&::-moz-range-thumb]:rounded-full
                       [&::-moz-range-thumb]:border-0
                       [&::-moz-range-thumb]:bg-blue-600"
            aria-label="Seek"
            style={{
              background: `linear-gradient(to right, #2563eb ${progressPercent}%, #d1d5db ${progressPercent}%)`,
            }}
          />
          {/* Buffered overlay (thin line behind thumb) */}
          {bufferedPercent > progressPercent && (
            <div
              className="pointer-events-none absolute top-1/2 -translate-y-1/2 h-2 rounded-full bg-gray-400 opacity-40"
              style={{
                left: `${progressPercent}%`,
                width: `${bufferedPercent - progressPercent}%`,
              }}
            />
          )}
        </div>
      </div>
    </div>
  );
};

export default AudioPlayer;
