import { useCallback, useEffect, useRef, useState } from "react";
import type { LatencyBreakdown, SourceChunk, WSServerMessage } from "@/lib/types";

export type SocketConnectionState = "connected" | "reconnecting" | "offline";
export type AssistantTurnState = "idle" | "transcribing" | "thinking" | "speaking";

export interface UseChatSocketOptions {
  onTranscript?: (text: string, language: string, duration: number, latencyMs: number) => void;
  onSources?: (sessionId: string, sources: SourceChunk[]) => void;
  onToken?: (token: string) => void;
  onAudioChunk?: (index: number, bytes: ArrayBuffer, mediaType: string) => void;
  onDone?: (payload: {
    sessionId: string;
    messageId: string;
    answer: string;
    cancelled: boolean;
    latencyMs: LatencyBreakdown;
  }) => void;
  onError?: (detail: string) => void;
}

const HANDSHAKE_TIMEOUT_MS = 6000;
const MAX_AUTO_RECONNECT_ATTEMPTS = 3;

function resolveWsUrl(): string {
  const configuredWs = (import.meta.env.VITE_WS_URL ?? "").trim();
  const configuredApi = (import.meta.env.VITE_API_URL ?? "").trim();
  const accessKey = (import.meta.env.VITE_ACCESS_KEY ?? "").trim();

  let baseWs: string;
  if (configuredWs) {
    baseWs = configuredWs
      .replace(/^https:\/\//i, "wss://")
      .replace(/^http:\/\//i, "ws://")
      .replace(/\/$/, "");
  } else if (configuredApi) {
    const parsed = new URL(configuredApi, window.location.origin);
    const wsProto = parsed.protocol === "https:" ? "wss:" : "ws:";
    const basePath = parsed.pathname.replace(/\/$/, "");
    baseWs = `${wsProto}//${parsed.host}${basePath}`;
  } else {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    baseWs = `${proto}//${window.location.host}`;
  }

  const endpoint = `${baseWs}/ws/chat`;
  return accessKey ? `${endpoint}?key=${encodeURIComponent(accessKey)}` : endpoint;
}

/**
 * Resilient WebSocket client for /ws/chat with StrictMode-safe socket lifecycle,
 * handshake timeout (so "Connecting" never gets stuck), online/offline awareness,
 * and manual Retry support.
 */
export function useChatSocket(options: UseChatSocketOptions = {}) {
  const [connectionState, setConnectionState] = useState<SocketConnectionState>(() =>
    typeof navigator !== "undefined" && !navigator.onLine ? "offline" : "reconnecting",
  );
  const [turnState, setTurnState] = useState<AssistantTurnState>("idle");

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectAttemptRef = useRef(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const handshakeTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);
  const pendingAudioMetaRef = useRef<{ index: number; media_type: string } | null>(null);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const clearTimers = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (handshakeTimerRef.current !== null) {
      window.clearTimeout(handshakeTimerRef.current);
      handshakeTimerRef.current = null;
    }
  }, []);

  const detachAndClose = useCallback((socket: WebSocket | null) => {
    if (!socket) {
      return;
    }
    socket.onopen = null;
    socket.onmessage = null;
    socket.onclose = null;
    socket.onerror = null;
    if (
      socket.readyState === WebSocket.OPEN ||
      socket.readyState === WebSocket.CONNECTING
    ) {
      try {
        socket.close();
      } catch {
        // Ignore close errors during teardown.
      }
    }
  }, []);

  const openSocket = useCallback(
    (isManualRetry = false) => {
      if (unmountedRef.current) {
        return;
      }

      if (typeof navigator !== "undefined" && !navigator.onLine) {
        clearTimers();
        detachAndClose(wsRef.current);
        wsRef.current = null;
        setConnectionState("offline");
        return;
      }

      const existing = wsRef.current;
      if (!isManualRetry && existing && existing.readyState === WebSocket.OPEN) {
        return;
      }
      if (!isManualRetry && existing && existing.readyState === WebSocket.CONNECTING) {
        return;
      }

      clearTimers();
      if (isManualRetry) {
        reconnectAttemptRef.current = 0;
        detachAndClose(existing);
        wsRef.current = null;
      }

      setConnectionState("reconnecting");

      let socket: WebSocket;
      try {
        socket = new WebSocket(resolveWsUrl());
      } catch {
        setConnectionState("offline");
        return;
      }

      socket.binaryType = "arraybuffer";
      wsRef.current = socket;

      handshakeTimerRef.current = window.setTimeout(() => {
        if (wsRef.current !== socket) {
          return;
        }
        if (socket.readyState === WebSocket.CONNECTING) {
          try {
            socket.close();
          } catch {
            // Ignore timeout close error.
          }
        }
      }, HANDSHAKE_TIMEOUT_MS);

      socket.onopen = () => {
        if (wsRef.current !== socket || unmountedRef.current) {
          detachAndClose(socket);
          return;
        }
        clearTimers();
        reconnectAttemptRef.current = 0;
        setConnectionState("connected");
      };

      socket.onmessage = (event: MessageEvent) => {
        if (wsRef.current !== socket) {
          return;
        }
        if (event.data instanceof ArrayBuffer) {
          const meta = pendingAudioMetaRef.current;
          pendingAudioMetaRef.current = null;
          if (meta) {
            setTurnState("speaking");
            optionsRef.current.onAudioChunk?.(meta.index, event.data, meta.media_type);
          }
          return;
        }

        if (typeof event.data !== "string") {
          return;
        }

        try {
          const msg = JSON.parse(event.data) as WSServerMessage;
          switch (msg.type) {
            case "transcript":
              setTurnState("thinking");
              optionsRef.current.onTranscript?.(
                msg.text,
                msg.language,
                msg.duration,
                msg.latency_ms,
              );
              break;
            case "sources":
              optionsRef.current.onSources?.(msg.session_id, msg.sources);
              break;
            case "token":
              optionsRef.current.onToken?.(msg.token);
              break;
            case "audio_chunk":
              pendingAudioMetaRef.current = { index: msg.index, media_type: msg.media_type };
              break;
            case "done":
              setTurnState("idle");
              pendingAudioMetaRef.current = null;
              optionsRef.current.onDone?.({
                sessionId: msg.session_id,
                messageId: msg.message_id,
                answer: msg.answer,
                cancelled: msg.cancelled,
                latencyMs: msg.latency_ms,
              });
              break;
            case "error":
              setTurnState("idle");
              pendingAudioMetaRef.current = null;
              optionsRef.current.onError?.(msg.detail);
              break;
          }
        } catch {
          // Ignore malformed server payloads.
        }
      };

      socket.onclose = () => {
        if (wsRef.current !== socket) {
          return;
        }
        clearTimers();
        wsRef.current = null;
        setTurnState("idle");
        pendingAudioMetaRef.current = null;

        if (unmountedRef.current) {
          return;
        }

        const attempt = reconnectAttemptRef.current;
        if (
          (typeof navigator !== "undefined" && !navigator.onLine) ||
          attempt >= MAX_AUTO_RECONNECT_ATTEMPTS
        ) {
          setConnectionState("offline");
          return;
        }

        setConnectionState("reconnecting");
        const delayMs = Math.min(6000, 750 * 2 ** attempt);
        reconnectAttemptRef.current = attempt + 1;
        reconnectTimerRef.current = window.setTimeout(() => openSocket(false), delayMs);
      };

      socket.onerror = () => {
        if (wsRef.current !== socket) {
          return;
        }
        try {
          socket.close();
        } catch {
          // Ignore error-triggered close failure.
        }
      };
    },
    [clearTimers, detachAndClose],
  );

  useEffect(() => {
    unmountedRef.current = false;
    openSocket(false);

    const handleOnline = () => openSocket(true);
    const handleOffline = () => {
      clearTimers();
      detachAndClose(wsRef.current);
      wsRef.current = null;
      setConnectionState("offline");
      setTurnState("idle");
    };

    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);

    return () => {
      unmountedRef.current = true;
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
      clearTimers();
      const socket = wsRef.current;
      wsRef.current = null;
      detachAndClose(socket);
    };
  }, [clearTimers, detachAndClose, openSocket]);

  const reconnect = useCallback(() => {
    openSocket(true);
  }, [openSocket]);

  const sendText = useCallback(
    (payload: {
      text: string;
      sessionId?: string;
      voice?: string;
      rate?: string;
      ttsEnabled?: boolean;
    }) => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        optionsRef.current.onError?.("Voice socket is offline. Click Retry to reconnect.");
        return false;
      }
      setTurnState("thinking");
      ws.send(
        JSON.stringify({
          type: "text",
          text: payload.text,
          session_id: payload.sessionId ?? null,
          voice: payload.voice ?? null,
          rate: payload.rate ?? null,
          tts_enabled: payload.ttsEnabled ?? true,
        }),
      );
      return true;
    },
    [],
  );

  const sendAudio = useCallback(
    async (
      blob: Blob,
      opts: {
        language?: string;
        sessionId?: string;
        voice?: string;
        rate?: string;
        ttsEnabled?: boolean;
      } = {},
    ) => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        optionsRef.current.onError?.("Voice socket is offline. Click Retry to reconnect.");
        return false;
      }
      const ext = blob.type.includes("ogg") ? "ogg" : blob.type.includes("wav") ? "wav" : "webm";
      setTurnState("transcribing");
      ws.send(
        JSON.stringify({
          type: "audio",
          filename: `recording.${ext}`,
          language: opts.language ?? null,
          session_id: opts.sessionId ?? null,
          voice: opts.voice ?? null,
          rate: opts.rate ?? null,
          tts_enabled: opts.ttsEnabled ?? true,
        }),
      );
      const buffer = await blob.arrayBuffer();
      ws.send(buffer);
      return true;
    },
    [],
  );

  const stopGeneration = useCallback(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "stop" }));
    }
    setTurnState("idle");
  }, []);

  return {
    connectionState,
    turnState,
    sendText,
    sendAudio,
    stopGeneration,
    reconnect,
  };
}
