import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  AudioLines,
  ChevronDown,
  Files,
  Menu,
  RefreshCw,
  Wifi,
  WifiOff,
} from "lucide-react";
import { ChatMessage } from "@/components/ChatMessage";
import { Composer } from "@/components/Composer";
import { MobileVoiceView } from "@/components/MobileVoiceView";
import { SourceDrawer } from "@/components/SourceDrawer";
import { VoiceOrb, type OrbState } from "@/components/VoiceOrb";
import { Button } from "@/components/ui/button";
import { useToast } from "@/components/ui/toast";
import { useAudioQueue } from "@/hooks/useAudioQueue";
import { useChatSocket } from "@/hooks/useChatSocket";
import { useRecorder } from "@/hooks/useRecorder";
import {
  fetchDocuments,
  fetchSessionDetail,
  transcribeAudio,
  uploadDocumentWithProgress,
} from "@/lib/api";
import type { GroupedSource } from "@/lib/citations";
import type { ChatMessageItem } from "@/lib/types";
import { cn } from "@/lib/utils";
import { formatEdgeRate, useAppStore } from "@/store/useAppStore";

const EXAMPLE_QUESTIONS = [
  "What are the core collaboration hours and hardware stipend?",
  "How many days of PTO and parental leave do employees receive?",
  "How do I resolve ERR-4012 on the ingress gateway?",
];

const ALLOWED_ATTACH_EXTENSIONS = [".pdf", ".docx", ".txt"];

interface ChatPageProps {
  resetCounter: number;
  onNewChat: () => void;
}

/**
 * Primary Voice-Enabled RAG conversation screen over the continuous Deep Space backdrop:
 * - Transparent header transitioning to bg-header on scroll.
 * - Centered 760px chat column.
 * - Docked composer with no background band behind it.
 */
export function ChatPage({ resetCounter, onNewChat }: ChatPageProps) {
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const activeSessionId = useAppStore((s) => s.activeSessionId);
  const settings = useAppStore((s) => s.settings);
  const sessionTitles = useAppStore((s) => s.sessionTitles);
  const mobileVoiceOpen = useAppStore((s) => s.mobileVoiceOpen);
  const setActivePage = useAppStore((s) => s.setActivePage);
  const setActiveSessionId = useAppStore((s) => s.setActiveSessionId);
  const setSidebarOpen = useAppStore((s) => s.setSidebarOpen);
  const setMobileVoiceOpen = useAppStore((s) => s.setMobileVoiceOpen);
  const setOrbGlowActive = useAppStore((s) => s.setOrbGlowActive);
  const setSessionTitle = useAppStore((s) => s.setSessionTitle);
  const updateSettings = useAppStore((s) => s.updateSettings);

  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [textInput, setTextInput] = useState("");
  const [pendingTranscribe, setPendingTranscribe] = useState(false);
  const [attachingDoc, setAttachingDoc] = useState(false);
  const [isScrolled, setIsScrolled] = useState(false);
  const [showScrollToLatest, setShowScrollToLatest] = useState(false);
  const [selectedSource, setSelectedSource] = useState<{
    group: GroupedSource;
    queryHint?: string;
  } | null>(null);
  const [liveAnnouncement, setLiveAnnouncement] = useState("");

  const mainRef = useRef<HTMLElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const streamingMsgIdRef = useRef<string | null>(null);
  const lastQueryRef = useRef<string>("");

  const audioQueue = useAudioQueue(settings.speechRate);
  const recorder = useRecorder();

  const { data: docsData } = useQuery({
    queryKey: ["documents"],
    queryFn: fetchDocuments,
  });
  const readyDocCount =
    docsData?.documents.filter((doc) => doc.status === "ready").length ?? 0;

  const { data: loadedSession, isLoading: loadingSession } = useQuery({
    queryKey: ["session", activeSessionId],
    queryFn: () => fetchSessionDetail(activeSessionId!),
    enabled: Boolean(activeSessionId) && streamingMsgIdRef.current === null,
  });

  useEffect(() => {
    setMessages([]);
    streamingMsgIdRef.current = null;
    lastQueryRef.current = "";
    audioQueue.stop();
  }, [resetCounter]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!activeSessionId) {
      return;
    }
    if (loadedSession && loadedSession.id === activeSessionId && !streamingMsgIdRef.current) {
      const firstUser = loadedSession.messages.find((m) => m.role === "user");
      if (firstUser?.text) {
        setSessionTitle(activeSessionId, firstUser.text);
      }
      setMessages(
        loadedSession.messages.map((m, idx, all) => ({
          id: m.id,
          role: m.role === "user" ? "user" : "assistant",
          text: m.text,
          sources: m.sources,
          latencyBreakdown: m.latency_breakdown,
          createdAt: m.created_at,
          queryHint: idx > 0 && all[idx - 1]?.role === "user" ? all[idx - 1].text : undefined,
        })),
      );
    }
  }, [activeSessionId, loadedSession, setSessionTitle]);

  useEffect(() => {
    audioQueue.setPlaybackRate(settings.speechRate);
  }, [settings.speechRate]); // eslint-disable-line react-hooks/exhaustive-deps

  const ensureStreamingAssistantBubble = useCallback(() => {
    if (streamingMsgIdRef.current) {
      return streamingMsgIdRef.current;
    }
    const id = `temp-assistant-${Date.now()}`;
    streamingMsgIdRef.current = id;
    setMessages((prev) => [
      ...prev,
      {
        id,
        role: "assistant",
        text: "",
        sources: [],
        createdAt: new Date().toISOString(),
        isStreaming: true,
        queryHint: lastQueryRef.current,
      },
    ]);
    return id;
  }, []);

  const socket = useChatSocket({
    onTranscript: (text) => {
      lastQueryRef.current = text;
      setMessages((prev) => [
        ...prev,
        {
          id: `temp-user-${Date.now()}`,
          role: "user",
          text,
          sources: [],
          createdAt: new Date().toISOString(),
        },
      ]);
      ensureStreamingAssistantBubble();
    },
    onSources: (sessionId, sources) => {
      if (sessionId) {
        if (lastQueryRef.current) {
          setSessionTitle(sessionId, lastQueryRef.current);
        }
        if (sessionId !== activeSessionId) {
          setActiveSessionId(sessionId);
        }
      }
      const targetId = ensureStreamingAssistantBubble();
      setMessages((prev) =>
        prev.map((m) => (m.id === targetId ? { ...m, sources } : m)),
      );
    },
    onToken: (token) => {
      const targetId = ensureStreamingAssistantBubble();
      setMessages((prev) =>
        prev.map((m) => (m.id === targetId ? { ...m, text: m.text + token } : m)),
      );
    },
    onAudioChunk: (index, bytes, mediaType) => {
      if (settings.voiceEnabled) {
        audioQueue.enqueue(index, bytes, mediaType);
      }
    },
    onDone: ({ sessionId, messageId, answer, cancelled, latencyMs }) => {
      const targetId = streamingMsgIdRef.current;
      streamingMsgIdRef.current = null;
      if (sessionId) {
        if (lastQueryRef.current) {
          setSessionTitle(sessionId, lastQueryRef.current);
        }
        setActiveSessionId(sessionId);
      }
      if (targetId) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetId
              ? {
                  ...m,
                  id: messageId || m.id,
                  text: answer || m.text,
                  isStreaming: false,
                  latencyBreakdown: latencyMs,
                }
              : m,
          ),
        );
      }
      if (!cancelled && answer) {
        setLiveAnnouncement(answer);
      }
      void queryClient.invalidateQueries({ queryKey: ["sessions"] });
    },
    onError: (detail) => {
      const targetId = streamingMsgIdRef.current;
      streamingMsgIdRef.current = null;
      if (targetId) {
        setMessages((prev) => prev.filter((m) => m.id !== targetId));
      }
      toast({ variant: "error", title: "Assistant error", description: detail });
    },
  });

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, messages[messages.length - 1]?.text]);

  useEffect(() => {
    if (messages.length === 0) {
      setShowScrollToLatest(false);
    }
  }, [messages.length]);

  const scrollToLatest = useCallback(() => {
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    messagesEndRef.current?.scrollIntoView({ behavior: reduced ? "auto" : "smooth" });
  }, []);

  const sendTextQuestion = useCallback(
    (rawQuestion: string) => {
      const question = rawQuestion.trim();
      if (!question) {
        return;
      }
      audioQueue.stop();
      lastQueryRef.current = question;
      setTextInput("");
      setMessages((prev) => [
        ...prev,
        {
          id: `temp-user-${Date.now()}`,
          role: "user",
          text: question,
          sources: [],
          createdAt: new Date().toISOString(),
        },
      ]);
      ensureStreamingAssistantBubble();
      const sent = socket.sendText({
        text: question,
        sessionId: activeSessionId ?? undefined,
        voice: settings.ttsVoice,
        rate: formatEdgeRate(settings.speechRate),
        ttsEnabled: settings.voiceEnabled,
      });
      if (!sent) {
        const targetId = streamingMsgIdRef.current;
        streamingMsgIdRef.current = null;
        if (targetId) {
          setMessages((prev) => prev.filter((m) => m.id !== targetId));
        }
      }
    },
    [activeSessionId, audioQueue, ensureStreamingAssistantBubble, settings, socket],
  );

  const handleStopAndSendRecording = useCallback(async () => {
    const blob = await recorder.stopRecording();
    if (!blob) {
      toast({
        variant: "info",
        title: "No audio captured",
        description: "Hold or speak a bit longer before sending.",
      });
      return;
    }

    if (settings.editTranscriptBeforeSend) {
      setPendingTranscribe(true);
      try {
        const result = await transcribeAudio(blob, settings.language);
        if (!result.text.trim()) {
          toast({ variant: "info", title: "No speech detected in recording." });
          return;
        }
        setTextInput(result.text.trim());
        setMobileVoiceOpen(false);
        inputRef.current?.focus();
      } catch (err) {
        toast({
          variant: "error",
          title: "Transcription failed",
          description: err instanceof Error ? err.message : undefined,
        });
      } finally {
        setPendingTranscribe(false);
      }
      return;
    }

    audioQueue.stop();
    await socket.sendAudio(blob, {
      language: settings.language,
      sessionId: activeSessionId ?? undefined,
      voice: settings.ttsVoice,
      rate: formatEdgeRate(settings.speechRate),
      ttsEnabled: settings.voiceEnabled,
    });
  }, [activeSessionId, audioQueue, recorder, setMobileVoiceOpen, settings, socket, toast]);

  const handleStopAssistant = useCallback(() => {
    audioQueue.stop();
    socket.stopGeneration();
  }, [audioQueue, socket]);

  const handleAttachFile = useCallback(
    async (file: File) => {
      const lower = file.name.toLowerCase();
      if (!ALLOWED_ATTACH_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
        toast({
          variant: "error",
          title: `Unsupported file: ${file.name}`,
          description: "Upload PDF, DOCX, or TXT documents only.",
        });
        return;
      }
      if (file.size === 0 || file.size > 20 * 1024 * 1024) {
        toast({
          variant: "error",
          title: `Invalid size: ${file.name}`,
          description: "Files must be between 1 byte and 20 MB.",
        });
        return;
      }

      setAttachingDoc(true);
      try {
        await uploadDocumentWithProgress(file, () => {});
        await queryClient.invalidateQueries({ queryKey: ["documents"] });
        toast({
          variant: "success",
          title: `Uploaded ${file.name}`,
          description: "Indexing started. It will be ready shortly.",
        });
      } catch (err) {
        toast({
          variant: "error",
          title: `Upload failed: ${file.name}`,
          description: err instanceof Error ? err.message : undefined,
        });
      } finally {
        setAttachingDoc(false);
      }
    },
    [queryClient, toast],
  );

  // Derive Orb visual state and background glow intensity
  let orbState: OrbState = "idle";
  let orbLevel = 0;
  let orbErrorHint: string | null = null;

  if (recorder.error) {
    orbState = "error";
    orbErrorHint = recorder.error;
  } else if (socket.connectionState === "offline") {
    orbState = "error";
    orbErrorHint = "Voice socket is offline. Verify the backend server is running and click Retry.";
  } else if (recorder.status === "recording" || recorder.status === "requesting") {
    orbState = "listening";
    orbLevel = recorder.level;
  } else if (recorder.status === "paused") {
    orbState = "idle";
  } else if (pendingTranscribe || socket.turnState === "transcribing") {
    orbState = "transcribing";
  } else if (audioQueue.isPlaying) {
    orbState = "speaking";
    orbLevel = audioQueue.outputLevel;
  } else if (socket.turnState === "thinking" || socket.turnState === "speaking") {
    orbState = socket.turnState;
    orbLevel = socket.turnState === "speaking" ? audioQueue.outputLevel : 0;
  }

  useEffect(() => {
    setOrbGlowActive(orbState === "listening" || orbState === "speaking");
    return () => setOrbGlowActive(false);
  }, [orbState, setOrbGlowActive]);

  const orbStatusLabel =
    recorder.status === "paused"
      ? "Recording paused"
      : orbState === "idle"
        ? socket.connectionState === "reconnecting"
          ? "Reconnecting voice link..."
          : "Tap the orb or press Space to speak"
        : orbState === "listening"
          ? "Listening..."
          : orbState === "transcribing"
            ? "Transcribing speech..."
            : orbState === "thinking"
              ? "Searching documents & thinking..."
              : orbState === "speaking"
                ? "Speaking..."
                : "Microphone or connection issue";

  const lastAssistantId = [...messages].reverse().find((m) => m.role === "assistant")?.id;
  const activeTitle = activeSessionId
    ? sessionTitles[activeSessionId] ?? "Conversation"
    : "New chat";
  const latestCaption =
    messages.length > 0 ? messages[messages.length - 1]?.text ?? "" : "";

  const handleHeroOrbClick = () => {
    if (socket.connectionState !== "connected") {
      socket.reconnect();
      return;
    }
    if (recorder.status === "error") {
      recorder.clearError();
      void recorder.startRecording();
      return;
    }
    if (recorder.status === "recording" || recorder.status === "paused") {
      void handleStopAndSendRecording();
    } else if (
      orbState === "thinking" ||
      orbState === "speaking" ||
      orbState === "transcribing"
    ) {
      handleStopAssistant();
    } else {
      void recorder.startRecording();
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col bg-transparent">
      {/* Transparent header that gains solid bg-header backdrop only when content scrolls */}
      <header
        className={cn(
          "flex shrink-0 items-center justify-between gap-2 px-4 py-3 transition-colors duration-200 sm:px-6",
          isScrolled
            ? "border-b border-border bg-header backdrop-blur-md"
            : "border-b border-transparent bg-transparent",
        )}
      >
        <div className="flex min-w-0 items-center gap-3">
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open navigation menu"
            className="md:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </Button>
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold tracking-tight text-foreground">
              {activeTitle}
            </h1>
            {messages.length === 0 && (
              <p className="hidden text-xs text-muted-foreground sm:block">
                Voice-Enabled RAG Assistant
              </p>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={() => setMobileVoiceOpen(true)}
            aria-label="Open full-screen voice mode"
            className="inline-flex h-8 items-center gap-1 rounded-full border border-border bg-panel px-2.5 text-xs font-medium text-foreground hover:border-border-strong md:hidden"
          >
            <AudioLines className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
            <span>Voice</span>
          </button>

          <button
            type="button"
            onClick={() => setActivePage("documents")}
            className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border bg-panel px-3 text-xs font-medium text-foreground transition-colors hover:border-border-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <Files
              className={cn(
                "h-3.5 w-3.5",
                readyDocCount > 0 ? "text-success" : "text-muted-foreground",
              )}
              aria-hidden="true"
            />
            <span className="tabular-nums">{readyDocCount}</span>
            <span className="hidden sm:inline">
              {readyDocCount === 1 ? "doc ready" : "docs ready"}
            </span>
          </button>

          <div
            className={cn(
              "inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-xs font-medium",
              socket.connectionState === "connected"
                ? "border-border bg-panel text-foreground"
                : socket.connectionState === "reconnecting"
                  ? "border-warning bg-warning-bg text-warning"
                  : "border-danger bg-danger-bg text-danger",
            )}
          >
            {socket.connectionState === "connected" ? (
              <Wifi className="h-3.5 w-3.5 text-success" aria-hidden="true" />
            ) : (
              <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span className="hidden sm:inline">
              {socket.connectionState === "connected"
                ? "Connected"
                : socket.connectionState === "reconnecting"
                  ? "Reconnecting"
                  : "Offline"}
            </span>
            {socket.connectionState !== "connected" && (
              <button
                type="button"
                onClick={socket.reconnect}
                aria-label="Retry connection"
                className="inline-flex items-center gap-1 rounded-full bg-raised px-2 py-0.5 text-[11px] font-semibold text-foreground hover:bg-selected focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <RefreshCw className="h-3 w-3" aria-hidden="true" />
                <span>Retry</span>
              </button>
            )}
          </div>
        </div>
      </header>

      <div aria-live="polite" className="sr-only">
        {liveAnnouncement}
      </div>

      {/* Scrollable 760px centered conversation or hero orb with bottom fade mask */}
      <main
        ref={mainRef}
        onScroll={(e) => {
          const el = e.currentTarget;
          setIsScrolled(el.scrollTop > 12);
          const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
          setShowScrollToLatest(messages.length > 0 && distanceFromBottom > 200);
        }}
        className="min-h-0 flex-1 overflow-y-auto px-4 pb-8 pt-6 sm:px-6"
        style={{
          maskImage: "linear-gradient(to bottom, black calc(100% - 32px), transparent)",
          WebkitMaskImage:
            "linear-gradient(to bottom, black calc(100% - 32px), transparent)",
        }}
      >
        <div className="mx-auto flex min-h-full max-w-[760px] flex-col">
          {loadingSession && messages.length === 0 ? (
            <div className="space-y-4 py-4" aria-label="Loading conversation">
              <div className="ml-auto h-12 w-2/3 animate-pulse rounded-panel bg-raised" />
              <div className="h-28 w-4/5 animate-pulse rounded-panel border border-border bg-panel backdrop-blur-md" />
            </div>
          ) : messages.length === 0 ? (
            <div className="my-auto flex flex-col items-center justify-center py-4 pb-6 text-center">
              <VoiceOrb
                size="hero"
                state={orbState}
                level={orbLevel}
                label={orbStatusLabel}
                errorHint={orbErrorHint}
                onClick={handleHeroOrbClick}
                onRetry={() => {
                  recorder.clearError();
                  socket.reconnect();
                }}
              />

              <h2 className="mt-6 text-xl font-semibold tracking-tight text-foreground sm:text-2xl [@media(max-height:820px)]:mt-3">
                Ask your documents anything
              </h2>
              <p className="mt-2 max-w-md text-base leading-[1.6] text-muted-foreground [@media(max-height:820px)]:hidden">
                Speak naturally or type below for grounded answers with clickable page citations.
              </p>

              {readyDocCount === 0 && (
                <div className="mt-5 flex items-center gap-3 rounded-control border border-warning bg-warning-bg px-4 py-2.5 text-left text-xs text-foreground">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
                  <span>
                    No indexed documents yet.{" "}
                    <button
                      type="button"
                      onClick={() => setActivePage("documents")}
                      className="font-semibold text-accent underline hover:opacity-80"
                    >
                      Upload PDF, DOCX, or TXT files
                    </button>{" "}
                    first for grounded answers.
                  </span>
                </div>
              )}

              <div className="mt-6 grid w-full gap-3 sm:grid-cols-3 [@media(max-height:820px)]:mt-3">
                {EXAMPLE_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={socket.connectionState !== "connected"}
                    onClick={() => sendTextQuestion(q)}
                    className="rounded-control border border-border bg-panel p-3.5 text-left text-xs leading-relaxed text-muted-foreground backdrop-blur-md transition-colors hover:border-border-strong hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
                  >
                    &ldquo;{q}&rdquo;
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex flex-col pb-4">
              {messages.map((msg, idx) => {
                const spacingClass =
                  idx === 0
                    ? "mt-0"
                    : msg.role === "assistant" && messages[idx - 1]?.role === "user"
                      ? "mt-3"
                      : "mt-6";

                return (
                  <div key={msg.id} className={spacingClass}>
                    <ChatMessage
                      message={msg}
                      showSourcesByDefault={settings.showSourcesByDefault}
                      developerMode={settings.developerMode}
                      ttsVoice={settings.ttsVoice}
                      speechRate={settings.speechRate}
                      isActiveAudioOwner={msg.id === lastAssistantId}
                      avatarOrbState={orbState}
                      avatarOrbLevel={orbLevel}
                      audioState={{
                        isPlaying: audioQueue.isPlaying,
                        isPaused: audioQueue.isPaused,
                        hasAudio: audioQueue.hasAudio,
                        playbackRate: audioQueue.playbackRate,
                        onPause: audioQueue.pause,
                        onResume: audioQueue.resume,
                        onStop: audioQueue.stop,
                        onReplay: audioQueue.replay,
                        onRateChange: (rate) => {
                          audioQueue.setPlaybackRate(rate);
                          updateSettings({ speechRate: rate });
                        },
                      }}
                      onSelectSourceGroup={(group, queryHint) =>
                        setSelectedSource({ group, queryHint })
                      }
                    />
                  </div>
                );
              })}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>
      </main>

      {/* Transparent footer — no separate white/opaque band behind the glowing composer */}
      <footer className="relative shrink-0 bg-transparent px-4 pb-[max(1rem,env(safe-area-inset-bottom))] pt-2 sm:px-6">
        {messages.length > 0 && showScrollToLatest && (
          <div className="pointer-events-none absolute -top-11 left-0 right-0 flex justify-center">
            <button
              type="button"
              onClick={scrollToLatest}
              aria-label="Scroll to latest message"
              className="pointer-events-auto flex h-9 w-9 items-center justify-center rounded-full border border-border bg-panel text-foreground shadow-composer backdrop-blur-xl transition-colors hover:border-selected-border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <ChevronDown className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}
        <Composer
          textInput={textInput}
          onTextChange={setTextInput}
          onSendText={sendTextQuestion}
          onAttachFile={(file) => void handleAttachFile(file)}
          attaching={attachingDoc}
          recorderStatus={recorder.status}
          recorderWaveform={recorder.waveform}
          recorderDurationMs={recorder.durationMs}
          recorderError={recorder.error}
          micMode={settings.micMode}
          turnState={socket.turnState}
          connectionState={socket.connectionState}
          editTranscriptBeforeSend={settings.editTranscriptBeforeSend}
          pendingTranscribe={pendingTranscribe}
          inputRef={inputRef}
          onStartRecording={() => void recorder.startRecording()}
          onPauseRecording={recorder.pauseRecording}
          onResumeRecording={recorder.resumeRecording}
          onStopAndSendRecording={() => void handleStopAndSendRecording()}
          onCancelRecording={recorder.cancelRecording}
          onClearRecorderError={recorder.clearError}
          onStopAssistant={handleStopAssistant}
        />
      </footer>

      <SourceDrawer
        group={selectedSource?.group ?? null}
        queryHint={selectedSource?.queryHint}
        onClose={() => setSelectedSource(null)}
      />

      <MobileVoiceView
        open={mobileVoiceOpen}
        orbState={orbState}
        orbLevel={orbLevel}
        statusLabel={orbStatusLabel}
        captionText={latestCaption}
        recorderStatus={recorder.status}
        recorderDurationMs={recorder.durationMs}
        errorHint={orbErrorHint}
        disabled={socket.connectionState !== "connected"}
        onClose={() => setMobileVoiceOpen(false)}
        onNewChat={onNewChat}
        onStartRecording={() => void recorder.startRecording()}
        onPauseRecording={recorder.pauseRecording}
        onResumeRecording={recorder.resumeRecording}
        onStopAndSendRecording={() => void handleStopAndSendRecording()}
        onCancelRecording={recorder.cancelRecording}
        onStopAssistant={handleStopAssistant}
        onRetryConnection={() => {
          recorder.clearError();
          socket.reconnect();
        }}
      />
    </div>
  );
}
