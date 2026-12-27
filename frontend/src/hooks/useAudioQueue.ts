import { useCallback, useEffect, useRef, useState } from "react";

interface QueuedAudioItem {
  index: number;
  url: string;
}

export interface UseAudioQueueResult {
  isPlaying: boolean;
  isPaused: boolean;
  hasAudio: boolean;
  outputLevel: number;
  playbackRate: number;
  currentIndex: number | null;
  setPlaybackRate: (rate: number) => void;
  enqueue: (index: number, bytes: ArrayBuffer, mediaType: string) => void;
  pause: () => void;
  resume: () => void;
  stop: () => void;
  replay: () => void;
}

/**
 * Sequential sentence audio player with barge-in flush, pause/resume, replay,
 * speed control, and a smooth CPU-light output level for orb reactivity.
 */
export function useAudioQueue(initialRate = 1.0): UseAudioQueueResult {
  const [isPlaying, setIsPlaying] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [hasAudio, setHasAudio] = useState(false);
  const [outputLevel, setOutputLevel] = useState(0);
  const [playbackRate, setPlaybackRateState] = useState(initialRate);
  const [currentIndex, setCurrentIndex] = useState<number | null>(null);

  const pendingRef = useRef<QueuedAudioItem[]>([]);
  const historyRef = useRef<QueuedAudioItem[]>([]);
  const activeAudioRef = useRef<HTMLAudioElement | null>(null);
  const generationRef = useRef<number>(0);
  const rateRef = useRef<number>(initialRate);

  useEffect(() => {
    if (!isPlaying) {
      setOutputLevel(0);
      return;
    }
    const timer = window.setInterval(() => {
      const audio = activeAudioRef.current;
      if (!audio || audio.paused) {
        setOutputLevel(0);
        return;
      }
      const t = audio.currentTime * 6.5;
      const envelope =
        0.48 +
        0.26 * Math.sin(t * 2.1) +
        0.16 * Math.cos(t * 3.7) +
        0.1 * Math.sin(t * 5.9);
      setOutputLevel(Number(Math.max(0.15, Math.min(1, envelope)).toFixed(2)));
    }, 80);
    return () => window.clearInterval(timer);
  }, [isPlaying]);

  const revokeAll = useCallback((items: QueuedAudioItem[]) => {
    for (const item of items) {
      URL.revokeObjectURL(item.url);
    }
  }, []);

  const stopActiveElement = useCallback(() => {
    const audio = activeAudioRef.current;
    if (audio) {
      audio.onended = null;
      audio.onerror = null;
      audio.pause();
      audio.currentTime = 0;
      activeAudioRef.current = null;
    }
  }, []);

  const playNext = useCallback((generationId: number) => {
    if (generationId !== generationRef.current) {
      return;
    }
    const nextItem = pendingRef.current.shift();
    if (!nextItem) {
      activeAudioRef.current = null;
      setIsPlaying(false);
      setIsPaused(false);
      setCurrentIndex(null);
      return;
    }

    const audio = new Audio(nextItem.url);
    audio.playbackRate = rateRef.current;
    activeAudioRef.current = audio;
    setIsPlaying(true);
    setIsPaused(false);
    setCurrentIndex(nextItem.index);

    audio.onended = () => {
      if (generationId === generationRef.current) {
        playNext(generationId);
      }
    };
    audio.onerror = () => {
      if (generationId === generationRef.current) {
        playNext(generationId);
      }
    };

    void audio.play().catch(() => {
      if (generationId === generationRef.current) {
        playNext(generationId);
      }
    });
  }, []);

  const enqueue = useCallback(
    (index: number, bytes: ArrayBuffer, mediaType: string) => {
      const blob = new Blob([bytes], { type: mediaType || "audio/mpeg" });
      const url = URL.createObjectURL(blob);
      const item: QueuedAudioItem = { index, url };

      if (index === 0 && pendingRef.current.length === 0 && !activeAudioRef.current) {
        revokeAll(historyRef.current);
        historyRef.current = [];
      }

      historyRef.current.push(item);
      pendingRef.current.push(item);
      pendingRef.current.sort((a, b) => a.index - b.index);
      setHasAudio(true);

      if (!activeAudioRef.current && !isPaused) {
        playNext(generationRef.current);
      }
    },
    [isPaused, playNext, revokeAll],
  );

  const pause = useCallback(() => {
    const audio = activeAudioRef.current;
    if (audio && !audio.paused) {
      audio.pause();
      setIsPaused(true);
      setIsPlaying(false);
    }
  }, []);

  const resume = useCallback(() => {
    const audio = activeAudioRef.current;
    if (audio && audio.paused) {
      audio.playbackRate = rateRef.current;
      setIsPaused(false);
      setIsPlaying(true);
      void audio.play().catch(() => {});
      return;
    }
    if (!audio && pendingRef.current.length > 0) {
      setIsPaused(false);
      playNext(generationRef.current);
    }
  }, [playNext]);

  const stop = useCallback(() => {
    generationRef.current += 1;
    stopActiveElement();
    pendingRef.current = [];
    setIsPlaying(false);
    setIsPaused(false);
    setCurrentIndex(null);
  }, [stopActiveElement]);

  const replay = useCallback(() => {
    if (historyRef.current.length === 0) {
      return;
    }
    generationRef.current += 1;
    stopActiveElement();
    pendingRef.current = [...historyRef.current];
    setIsPaused(false);
    playNext(generationRef.current);
  }, [playNext, stopActiveElement]);

  const setPlaybackRate = useCallback((rate: number) => {
    const clamped = Math.min(1.5, Math.max(0.8, rate));
    rateRef.current = clamped;
    setPlaybackRateState(clamped);
    if (activeAudioRef.current) {
      activeAudioRef.current.playbackRate = clamped;
    }
  }, []);

  useEffect(() => {
    return () => {
      generationRef.current += 1;
      stopActiveElement();
      revokeAll(historyRef.current);
      historyRef.current = [];
      pendingRef.current = [];
    };
  }, [revokeAll, stopActiveElement]);

  return {
    isPlaying,
    isPaused,
    hasAudio,
    outputLevel,
    playbackRate,
    currentIndex,
    setPlaybackRate,
    enqueue,
    pause,
    resume,
    stop,
    replay,
  };
}
