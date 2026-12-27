import { Fragment, useMemo, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Square,
  ThumbsDown,
  ThumbsUp,
  Volume2,
} from "lucide-react";
import { CitationChip } from "@/components/CitationChip";
import { VoiceOrb, type OrbState } from "@/components/VoiceOrb";
import { useToast } from "@/components/ui/toast";
import { submitFeedback, synthesizeTTS } from "@/lib/api";
import {
  groupSourcesByFileAndPage,
  parseInlineCitations,
  type GroupedSource,
  type TextSegment,
} from "@/lib/citations";
import type { ChatMessageItem } from "@/lib/types";
import { cn } from "@/lib/utils";
import { formatEdgeRate } from "@/store/useAppStore";

interface ChatMessageProps {
  message: ChatMessageItem;
  showSourcesByDefault: boolean;
  developerMode: boolean;
  ttsVoice: string;
  speechRate: number;
  isActiveAudioOwner: boolean;
  avatarOrbState?: OrbState;
  avatarOrbLevel?: number;
  audioState: {
    isPlaying: boolean;
    isPaused: boolean;
    hasAudio: boolean;
    playbackRate: number;
    onPause: () => void;
    onResume: () => void;
    onStop: () => void;
    onReplay: () => void;
    onRateChange: (rate: number) => void;
  };
  onSelectSourceGroup: (group: GroupedSource, queryHint?: string) => void;
}

const SPEED_OPTIONS = [0.8, 1.0, 1.25, 1.5];

/** Split citation-parsed segments across paragraph breaks (`\n\n`) so paragraphs space evenly. */
function splitSegmentsIntoParagraphs(segments: TextSegment[]): TextSegment[][] {
  const paragraphs: TextSegment[][] = [[]];
  for (const seg of segments) {
    if (seg.kind === "citation") {
      paragraphs[paragraphs.length - 1].push(seg);
      continue;
    }
    const parts = seg.value.split(/\n{2,}/);
    parts.forEach((part: string, idx: number) => {
      if (idx > 0) {
        paragraphs.push([]);
      }
      if (part.length > 0) {
        paragraphs[paragraphs.length - 1].push({ kind: "text", value: part });
      }
    });
  }
  const nonEmpty = paragraphs.filter((p) => p.length > 0);
  return nonEmpty.length > 0 ? nonEmpty : [[]];
}

/**
 * Polished message bubble:
 * - User: blue gradient pill with 6px bottom-right tail, 78% max width, 15px text.
 * - Assistant: 28px orb avatar inside top-left, token-based glass card,
 *   15.5px/1.7 editorial copy, inline citation circles, scrollable source row, and adaptive action row.
 */
export function ChatMessage({
  message,
  showSourcesByDefault,
  developerMode,
  ttsVoice,
  speechRate,
  isActiveAudioOwner,
  avatarOrbState = "idle",
  avatarOrbLevel = 0,
  audioState,
  onSelectSourceGroup,
}: ChatMessageProps) {
  const { toast } = useToast();
  const [copied, setCopied] = useState(false);
  const [rating, setRating] = useState<1 | -1 | null>(null);
  const [manualSourcesExpanded, setManualSourcesExpanded] = useState<boolean | null>(null);
  const [hoveredSourceKey, setHoveredSourceKey] = useState<string | null>(null);
  const [loadingReplay, setLoadingReplay] = useState(false);

  const isUser = message.role === "user";

  const groupedSources = useMemo(
    () => groupSourcesByFileAndPage(message.sources),
    [message.sources],
  );

  const sourcesExpanded =
    manualSourcesExpanded !== null
      ? manualSourcesExpanded
      : groupedSources.length > 3
        ? false
        : showSourcesByDefault;

  const paragraphs = useMemo(() => {
    const segments = parseInlineCitations(message.text, groupedSources);
    return splitSegmentsIntoParagraphs(segments);
  }, [groupedSources, message.text]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      toast({ variant: "error", title: "Could not copy text to clipboard." });
    }
  };

  const handleFeedback = async (value: 1 | -1) => {
    if (!message.id || message.id.startsWith("temp-")) {
      return;
    }
    try {
      await submitFeedback(message.id, value);
      setRating(value);
      toast({ variant: "success", title: "Feedback recorded" });
    } catch (err) {
      toast({
        variant: "error",
        title: "Failed to save feedback",
        description: err instanceof Error ? err.message : undefined,
      });
    }
  };

  const handlePlayFallbackTTS = async () => {
    setLoadingReplay(true);
    try {
      const buf = await synthesizeTTS(message.text, ttsVoice, formatEdgeRate(speechRate));
      const blob = new Blob([buf], { type: "audio/mpeg" });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.playbackRate = speechRate;
      audio.onended = () => URL.revokeObjectURL(url);
      await audio.play();
    } catch (err) {
      toast({
        variant: "error",
        title: "Audio playback unavailable",
        description: err instanceof Error ? err.message : undefined,
      });
    } finally {
      setLoadingReplay(false);
    }
  };

  if (isUser) {
    return (
      <div className="animate-message-enter flex justify-end">
        <div
          className="max-w-[78%] rounded-[22px] rounded-br-[6px] bg-gradient-to-br from-user-bubble-from to-user-bubble-to px-4 py-3 text-[15px] leading-[1.6] text-user-bubble-foreground"
          style={{ boxShadow: "var(--user-bubble-shadow)" }}
        >
          <p className="whitespace-pre-wrap">{message.text}</p>
        </div>
      </div>
    );
  }

  const firstAudioMs = message.latencyBreakdown?.first_audio_ms;
  const firstTokenMs = message.latencyBreakdown?.first_token_ms;
  const totalMs = message.latencyBreakdown?.total_ms;

  const activeAvatarState: OrbState = isActiveAudioOwner
    ? audioState.isPlaying
      ? "speaking"
      : message.isStreaming
        ? avatarOrbState
        : "idle"
    : "idle";

  const showLatencyBadge =
    developerMode &&
    (firstAudioMs !== undefined ||
      firstTokenMs !== undefined ||
      totalMs !== undefined);

  const hasText = message.text.trim().length > 0;
  const actionRowActive =
    isActiveAudioOwner && (audioState.isPlaying || audioState.isPaused);

  return (
    <article
      className="group/card animate-message-enter rounded-[20px] border border-border bg-panel p-4 backdrop-blur-xl sm:p-5"
      style={{ boxShadow: "var(--assistant-card-shadow)" }}
    >
      <div className="flex items-start gap-3">
        <div className="mt-0.5 shrink-0">
          <VoiceOrb
            size="avatar"
            state={activeAvatarState}
            level={isActiveAudioOwner ? avatarOrbLevel : 0}
            className="!h-7 !w-7 [&>canvas]:!h-7 [&>canvas]:!w-7"
          />
        </div>

        <div className="min-w-0 flex-1 space-y-3">
          {!hasText && message.isStreaming ? (
            <div
              className="flex h-[26px] items-center gap-1.5"
              aria-label="Assistant is thinking"
            >
              <span
                className="animate-typing-dot h-2 w-2 rounded-full bg-accent"
                style={{ animationDelay: "0ms" }}
              />
              <span
                className="animate-typing-dot h-2 w-2 rounded-full bg-accent"
                style={{ animationDelay: "150ms" }}
              />
              <span
                className="animate-typing-dot h-2 w-2 rounded-full bg-accent"
                style={{ animationDelay: "300ms" }}
              />
            </div>
          ) : (
            <div className="max-w-[68ch] space-y-3 text-[15.5px] leading-[1.7] text-foreground">
              {paragraphs.map((para, pIdx) => {
                const isLastPara = pIdx === paragraphs.length - 1;
                return (
                  <p key={pIdx} className="whitespace-pre-wrap">
                    {para.map((seg, idx) =>
                      seg.kind === "text" ? (
                        <Fragment key={idx}>{seg.value}</Fragment>
                      ) : (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => onSelectSourceGroup(seg.group, message.queryHint)}
                          onMouseEnter={() => setHoveredSourceKey(seg.group.key)}
                          onMouseLeave={() => setHoveredSourceKey(null)}
                          title={`${seg.group.fileName}, p. ${seg.group.page}`}
                          aria-label={`Open citation ${seg.index}: ${seg.group.fileName}, page ${seg.group.page}`}
                          className={cn(
                            "mx-0.5 inline-flex h-[18px] w-[18px] items-center justify-center rounded-full bg-selected align-middle text-[11px] font-semibold leading-none text-accent transition-transform duration-150 hover:scale-[1.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                            hoveredSourceKey === seg.group.key &&
                              "scale-[1.08] ring-1 ring-selected-border",
                          )}
                        >
                          {seg.index}
                        </button>
                      ),
                    )}
                    {isLastPara && message.isStreaming && (
                      <span
                        aria-hidden="true"
                        className="animate-caret-blink ml-1 inline-block h-[1.1em] w-[2px] translate-y-[2px] rounded-full bg-accent align-baseline"
                      />
                    )}
                  </p>
                );
              })}
            </div>
          )}

          {groupedSources.length > 0 && (
            <div className="space-y-2 border-t border-border pt-3">
              <button
                type="button"
                onClick={() => setManualSourcesExpanded(!sourcesExpanded)}
                aria-expanded={sourcesExpanded}
                className="inline-flex items-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {sourcesExpanded ? (
                  <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>Sources</span>
                <span className="rounded-full bg-raised px-1.5 py-0.5 text-[11px] tabular-nums text-muted-foreground">
                  {groupedSources.length}
                </span>
              </button>

              {sourcesExpanded && (
                <div className="flex flex-nowrap items-center gap-2 overflow-x-auto pb-1">
                  {groupedSources.map((group) => (
                    <CitationChip
                      key={group.key}
                      group={group}
                      highlighted={hoveredSourceKey === group.key}
                      onHoverChange={setHoveredSourceKey}
                      onSelect={(selected) =>
                        onSelectSourceGroup(selected, message.queryHint)
                      }
                    />
                  ))}
                </div>
              )}
            </div>
          )}

          {!message.isStreaming && hasText && (
            <div
              className={cn(
                "flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2.5 transition-opacity duration-150 group-hover/card:opacity-100 group-focus-within/card:opacity-100 [@media(hover:none)]:opacity-100",
                actionRowActive ? "opacity-100" : "opacity-60",
              )}
            >
              <div className="flex flex-wrap items-center gap-1">
                {isActiveAudioOwner && audioState.hasAudio ? (
                  <>
                    {audioState.isPlaying ? (
                      <button
                        type="button"
                        onClick={audioState.onPause}
                        aria-label="Pause audio"
                        className="inline-flex h-8 w-8 items-center justify-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:w-auto sm:px-2.5"
                      >
                        <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                        <span className="hidden sm:inline">Pause</span>
                      </button>
                    ) : audioState.isPaused ? (
                      <button
                        type="button"
                        onClick={audioState.onResume}
                        aria-label="Resume audio"
                        className="inline-flex h-8 w-8 items-center justify-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:w-auto sm:px-2.5"
                      >
                        <Play className="h-3.5 w-3.5" aria-hidden="true" />
                        <span className="hidden sm:inline">Play</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={audioState.onReplay}
                        aria-label="Replay audio"
                        className="inline-flex h-8 w-8 items-center justify-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:w-auto sm:px-2.5"
                      >
                        <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                        <span className="hidden sm:inline">Replay</span>
                      </button>
                    )}

                    {(audioState.isPlaying || audioState.isPaused) && (
                      <button
                        type="button"
                        onClick={audioState.onStop}
                        aria-label="Stop audio"
                        className="inline-flex h-8 w-8 items-center justify-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:w-auto sm:px-2.5"
                      >
                        <Square className="h-3 w-3" aria-hidden="true" />
                        <span className="hidden sm:inline">Stop</span>
                      </button>
                    )}

                    <label className="sr-only" htmlFor={`speed-${message.id}`}>
                      Playback speed
                    </label>
                    <select
                      id={`speed-${message.id}`}
                      value={audioState.playbackRate}
                      onChange={(e) => audioState.onRateChange(Number(e.target.value))}
                      aria-label="Playback speed"
                      className="ml-1 h-8 rounded-control border border-border bg-input px-2 text-xs text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      {SPEED_OPTIONS.map((rate) => (
                        <option key={rate} value={rate}>
                          {rate}x
                        </option>
                      ))}
                    </select>

                    {audioState.isPlaying && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-selected px-2 py-0.5 text-[11px] font-medium text-accent">
                        <Volume2 className="h-3 w-3" aria-hidden="true" />
                        <span className="hidden sm:inline">Speaking</span>
                      </span>
                    )}
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => void handlePlayFallbackTTS()}
                    disabled={loadingReplay}
                    aria-label="Listen to answer"
                    className="inline-flex h-8 w-8 items-center justify-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50 sm:w-auto sm:px-2.5"
                  >
                    {loadingReplay ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span className="hidden sm:inline">Listen</span>
                  </button>
                )}
              </div>

              <div className="flex items-center gap-1">
                {showLatencyBadge && (
                  <span className="mr-1 rounded-full border border-border bg-raised px-2.5 py-0.5 text-[11px] font-medium tabular-nums text-muted-foreground">
                    {firstAudioMs !== undefined
                      ? `first audio ${(firstAudioMs / 1000).toFixed(2)}s`
                      : firstTokenMs !== undefined
                        ? `first token ${(firstTokenMs / 1000).toFixed(2)}s`
                        : `total ${((totalMs ?? 0) / 1000).toFixed(2)}s`}
                  </span>
                )}

                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  aria-label="Copy answer"
                  className="inline-flex h-8 w-8 items-center justify-center gap-1.5 rounded-control text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:w-auto sm:px-2.5"
                >
                  {copied ? (
                    <Check className="h-3.5 w-3.5 text-success" aria-hidden="true" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span className="hidden sm:inline">{copied ? "Copied" : "Copy"}</span>
                </button>

                <button
                  type="button"
                  onClick={() => void handleFeedback(1)}
                  aria-label="Thumbs up"
                  aria-pressed={rating === 1}
                  className={cn(
                    "inline-flex h-8 w-8 items-center justify-center rounded-control text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    rating === 1 && "bg-selected text-accent",
                  )}
                >
                  <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                </button>

                <button
                  type="button"
                  onClick={() => void handleFeedback(-1)}
                  aria-label="Thumbs down"
                  aria-pressed={rating === -1}
                  className={cn(
                    "inline-flex h-8 w-8 items-center justify-center rounded-control text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    rating === -1 && "bg-danger-bg text-danger",
                  )}
                >
                  <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </article>
  );
}
