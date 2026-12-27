import { useCallback, useEffect, useRef, useState } from "react";

export type RecorderStatus = "idle" | "requesting" | "recording" | "paused" | "error";

export interface UseRecorderResult {
  status: RecorderStatus;
  error: string | null;
  waveform: number[];
  level: number;
  durationMs: number;
  startRecording: () => Promise<void>;
  pauseRecording: () => void;
  resumeRecording: () => void;
  stopRecording: () => Promise<Blob | null>;
  cancelRecording: () => void;
  clearError: () => void;
}

const WAVEFORM_BARS = 28;

function pickSupportedMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") {
    return undefined;
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  return candidates.find((mime) => MediaRecorder.isTypeSupported(mime));
}

function mapMicError(err: unknown): string {
  if (err instanceof DOMException) {
    switch (err.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Microphone permission denied. Allow mic access in your browser site settings and try again.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No microphone device found. Connect a microphone and try again.";
      case "NotReadableError":
      case "TrackStartError":
        return "Microphone is busy in another app. Close the other app and try again.";
      default:
        return `Microphone error: ${err.message || err.name}`;
    }
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "Unable to access microphone.";
}

/**
 * Browser microphone recording hook with pause/resume, permission recovery messages,
 * and live Web Audio AnalyserNode levels for both waveform bars and the orb ring.
 */
export function useRecorder(): UseRecorderResult {
  const [status, setStatus] = useState<RecorderStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [waveform, setWaveform] = useState<number[]>(() => Array(WAVEFORM_BARS).fill(0));
  const [level, setLevel] = useState(0);
  const [durationMs, setDurationMs] = useState(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const activeStartRef = useRef<number>(0);
  const elapsedBeforePauseRef = useRef<number>(0);
  const isPausedRef = useRef<boolean>(false);
  const stopResolverRef = useRef<((blob: Blob | null) => void) | null>(null);

  const cleanupMedia = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    mediaRecorderRef.current = null;
    isPausedRef.current = false;
    setWaveform(Array(WAVEFORM_BARS).fill(0));
    setLevel(0);
  }, []);

  useEffect(() => {
    return () => {
      cleanupMedia();
    };
  }, [cleanupMedia]);

  const startSamplerLoop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
    }
    const sample = () => {
      const analyser = analyserRef.current;
      if (analyser && !isPausedRef.current) {
        const bins = new Uint8Array(analyser.frequencyBinCount);
        analyser.getByteFrequencyData(bins);
        const bars: number[] = [];
        const step = Math.max(1, Math.floor(bins.length / WAVEFORM_BARS));
        let sum = 0;
        for (let i = 0; i < WAVEFORM_BARS; i += 1) {
          const val = bins[Math.min(i * step, bins.length - 1)] ?? 0;
          const norm = val / 255;
          sum += norm;
          bars.push(Number(norm.toFixed(3)));
        }
        setWaveform(bars);
        setLevel(Number(Math.min(1, (sum / WAVEFORM_BARS) * 1.8).toFixed(3)));
      }
      if (!isPausedRef.current) {
        setDurationMs(elapsedBeforePauseRef.current + (Date.now() - activeStartRef.current));
      }
      rafRef.current = requestAnimationFrame(sample);
    };
    rafRef.current = requestAnimationFrame(sample);
  }, []);

  const startRecording = useCallback(async () => {
    if (status === "recording" || status === "requesting" || status === "paused") {
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setStatus("error");
      setError("Audio recording is not supported in this browser. Type your question below instead.");
      return;
    }

    setError(null);
    setStatus("requesting");
    setDurationMs(0);
    elapsedBeforePauseRef.current = 0;
    isPausedRef.current = false;
    chunksRef.current = [];

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mimeType = pickSupportedMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const blobType = recorder.mimeType || mimeType || "audio/webm";
        const recorded = new Blob(chunksRef.current, { type: blobType });
        chunksRef.current = [];
        cleanupMedia();
        setStatus("idle");
        if (stopResolverRef.current) {
          const resolve = stopResolverRef.current;
          stopResolverRef.current = null;
          resolve(recorded.size > 0 ? recorded : null);
        }
      };

      recorder.onerror = () => {
        cleanupMedia();
        setStatus("error");
        setError("Recording failed unexpectedly. Check your microphone and retry.");
        if (stopResolverRef.current) {
          const resolve = stopResolverRef.current;
          stopResolverRef.current = null;
          resolve(null);
        }
      };

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AudioCtx) {
        const ctx = new AudioCtx();
        audioCtxRef.current = ctx;
        const source = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 64;
        source.connect(analyser);
        analyserRef.current = analyser;
      }

      activeStartRef.current = Date.now();
      startSamplerLoop();
      recorder.start(100);
      setStatus("recording");
    } catch (err) {
      cleanupMedia();
      setStatus("error");
      setError(mapMicError(err));
    }
  }, [cleanupMedia, startSamplerLoop, status]);

  const pauseRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state !== "recording") {
      return;
    }
    if (typeof recorder.pause === "function") {
      recorder.pause();
    }
    elapsedBeforePauseRef.current += Date.now() - activeStartRef.current;
    isPausedRef.current = true;
    setLevel(0);
    setWaveform(Array(WAVEFORM_BARS).fill(0.08));
    setStatus("paused");
  }, []);

  const resumeRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state !== "paused") {
      return;
    }
    if (typeof recorder.resume === "function") {
      recorder.resume();
    }
    activeStartRef.current = Date.now();
    isPausedRef.current = false;
    setStatus("recording");
  }, []);

  const stopRecording = useCallback(async (): Promise<Blob | null> => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state === "inactive") {
      return null;
    }
    return new Promise<Blob | null>((resolve) => {
      stopResolverRef.current = resolve;
      recorder.stop();
    });
  }, []);

  const cancelRecording = useCallback(() => {
    const recorder = mediaRecorderRef.current;
    stopResolverRef.current = null;
    chunksRef.current = [];
    if (recorder && recorder.state !== "inactive") {
      recorder.onstop = null;
      recorder.stop();
    }
    cleanupMedia();
    setStatus("idle");
    setDurationMs(0);
  }, [cleanupMedia]);

  const clearError = useCallback(() => {
    setError(null);
    if (status === "error") {
      setStatus("idle");
    }
  }, [status]);

  return {
    status,
    error,
    waveform,
    level,
    durationMs,
    startRecording,
    pauseRecording,
    resumeRecording,
    stopRecording,
    cancelRecording,
    clearError,
  };
}
