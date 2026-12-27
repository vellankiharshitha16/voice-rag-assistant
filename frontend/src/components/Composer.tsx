import { useEffect, useRef, type FormEvent, type KeyboardEvent } from "react";
import { Loader2, Mic, Paperclip, Pause, Play, Send, Square, X } from "lucide-react";
import { Waveform, formatDurationClock } from "@/components/Waveform";
import type { AssistantTurnState, SocketConnectionState } from "@/hooks/useChatSocket";
import type { RecorderStatus } from "@/hooks/useRecorder";
import type { MicMode } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ComposerProps {
  textInput: string;
  onTextChange: (value: string) => void;
  onSendText: (question: string) => void;
  onAttachFile: (file: File) => void;
  attaching?: boolean;
  recorderStatus: RecorderStatus;
  recorderWaveform: number[];
  recorderDurationMs: number;
  recorderError: string | null;
  micMode: MicMode;
  turnState: AssistantTurnState;
  connectionState: SocketConnectionState;
  editTranscriptBeforeSend: boolean;
  pendingTranscribe: boolean;
  inputRef: React.RefObject<HTMLTextAreaElement>;
  onStartRecording: () => void;
  onPauseRecording: () => void;
  onResumeRecording: () => void;
  onStopAndSendRecording: () => void;
  onCancelRecording: () => void;
  onClearRecorderError: () => void;
  onStopAssistant: () => void;
}

/**
 * Glowing rounded composer bar docked over the continuous backdrop (no white/opaque band).
 * - Idle: text input, mic, PDF/DOCX/TXT attach, send/stop.
 * - Recording: live waveform bars, mm:ss timer, pause/resume, cancel, and send.
 */
export function Composer({
  textInput,
  onTextChange,
  onSendText,
  onAttachFile,
  attaching = false,
  recorderStatus,
  recorderWaveform,
  recorderDurationMs,
  recorderError,
  micMode,
  turnState,
  connectionState,
  editTranscriptBeforeSend,
  pendingTranscribe,
  inputRef,
  onStartRecording,
  onPauseRecording,
  onResumeRecording,
  onStopAndSendRecording,
  onCancelRecording,
  onClearRecorderError,
  onStopAssistant,
}: ComposerProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const spaceHoldingRef = useRef(false);
  const pointerHoldingRef = useRef(false);

  const isRecordingUI = recorderStatus === "recording" || recorderStatus === "paused";
  const isAssistantBusy = pendingTranscribe || turnState !== "idle";
  const isOffline = connectionState !== "connected";
  const canSend = Boolean(textInput.trim()) && !isOffline;

  // Auto-grow textarea cleanly from 1 up to 5 lines
  useEffect(() => {
    const el = inputRef.current;
    if (!el) {
      return;
    }
    el.style.height = "auto";
    const styles = window.getComputedStyle(el);
    const lineHeight = parseFloat(styles.lineHeight) || 24;
    const verticalPadding =
      (parseFloat(styles.paddingTop) || 0) + (parseFloat(styles.paddingBottom) || 0);
    const maxHeight = Math.ceil(lineHeight * 5 + verticalPadding);
    const nextHeight = Math.min(el.scrollHeight, maxHeight);
    el.style.height = `${nextHeight}px`;
    el.style.overflowY = el.scrollHeight > maxHeight ? "auto" : "hidden";
  }, [inputRef, isRecordingUI, textInput]);

  useEffect(() => {
    const isTypingTarget = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) {
        return false;
      }
      const tag = target.tagName;
      return (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        target.isContentEditable
      );
    };

    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.code === "Escape") {
        if (recorderStatus === "recording" || recorderStatus === "paused") {
          event.preventDefault();
          onCancelRecording();
        } else if (isAssistantBusy) {
          event.preventDefault();
          onStopAssistant();
        }
        return;
      }

      if (event.code === "Space" && !event.repeat && !isTypingTarget(event.target)) {
        if (isOffline || pendingTranscribe) {
          return;
        }
        event.preventDefault();
        if (recorderStatus === "idle" || recorderStatus === "error") {
          spaceHoldingRef.current = true;
          onStartRecording();
        } else if (recorderStatus === "recording" && micMode === "toggle") {
          onStopAndSendRecording();
        }
      }
    };

    const handleKeyUp = (event: globalThis.KeyboardEvent) => {
      if (event.code === "Space" && spaceHoldingRef.current) {
        event.preventDefault();
        spaceHoldingRef.current = false;
        if (recorderStatus === "recording") {
          onStopAndSendRecording();
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
    };
  }, [
    isAssistantBusy,
    isOffline,
    micMode,
    onCancelRecording,
    onStartRecording,
    onStopAndSendRecording,
    onStopAssistant,
    pendingTranscribe,
    recorderStatus,
  ]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!textInput.trim() || isOffline) {
      return;
    }
    onSendText(textInput);
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (textInput.trim() && !isOffline) {
        onSendText(textInput);
      }
    }
  };

  const handleMicPointerDown = () => {
    if (isOffline || micMode !== "push" || isRecordingUI) {
      return;
    }
    pointerHoldingRef.current = true;
    onStartRecording();
  };

  const handleMicPointerUp = () => {
    if (micMode === "push" && pointerHoldingRef.current) {
      pointerHoldingRef.current = false;
      if (recorderStatus === "recording") {
        onStopAndSendRecording();
      }
    }
  };

  return (
    <div className="mx-auto w-full max-w-[760px] space-y-2">
      {recorderError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 rounded-control border border-danger bg-danger-bg px-4 py-2 text-xs text-foreground backdrop-blur-md"
        >
          <span className="flex items-center gap-2 text-danger">
            <Mic className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{recorderError}</span>
          </span>
          <button
            type="button"
            onClick={onClearRecorderError}
            className="shrink-0 font-medium text-muted-foreground underline hover:text-foreground"
          >
            Dismiss
          </button>
        </div>
      )}

      {isRecordingUI ? (
        <div
          className="rounded-[26px] border border-selected-border bg-panel px-4 py-3 shadow-composer backdrop-blur-[16px]"
          aria-live="polite"
        >
          <div className="flex items-center gap-2.5 sm:gap-3">
            <button
              type="button"
              onClick={onCancelRecording}
              aria-label="Cancel and discard recording"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-border bg-raised text-muted-foreground transition-colors hover:border-danger hover:text-danger focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>

            <span
              className="w-11 shrink-0 text-xs font-semibold tabular-nums text-foreground"
              aria-label={`Recording duration ${formatDurationClock(recorderDurationMs)}`}
            >
              {formatDurationClock(recorderDurationMs)}
            </span>

            <Waveform
              levels={recorderWaveform}
              active={recorderStatus === "recording"}
            />

            <button
              type="button"
              onClick={
                recorderStatus === "paused" ? onResumeRecording : onPauseRecording
              }
              aria-label={
                recorderStatus === "paused" ? "Resume recording" : "Pause recording"
              }
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-border bg-raised text-foreground transition-colors hover:border-border-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {recorderStatus === "paused" ? (
                <Play className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Pause className="h-4 w-4" aria-hidden="true" />
              )}
            </button>

            <button
              type="button"
              onClick={onStopAndSendRecording}
              aria-label="Stop and send recording"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-selected-border bg-primary text-primary-foreground transition-colors hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              style={{ boxShadow: "var(--send-glow)" }}
            >
              <Send className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      ) : (
        <form
          onSubmit={handleSubmit}
          className="rounded-[26px] border border-border bg-panel px-4 py-3 shadow-composer backdrop-blur-[16px] transition-colors focus-within:border-selected-border"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                onAttachFile(file);
              }
              e.target.value = "";
            }}
          />

          <label htmlFor="chat-text-input" className="sr-only">
            Ask a question
          </label>
          <textarea
            ref={inputRef}
            id="chat-text-input"
            rows={1}
            value={textInput}
            onChange={(e) => onTextChange(e.target.value)}
            onKeyDown={handleTextareaKeyDown}
            disabled={isOffline}
            placeholder={
              isOffline
                ? "Voice socket offline — click Retry above..."
                : editTranscriptBeforeSend
                  ? "Speak or type to edit your question before sending..."
                  : "Ask a question about your documents..."
            }
            className="min-h-[28px] w-full resize-none bg-transparent px-1 py-1 text-base leading-[1.5] text-foreground placeholder:text-muted-foreground focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
          />

          <div className="mt-2 flex items-center justify-between gap-2 border-t border-border pt-2">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (micMode === "toggle") {
                    onStartRecording();
                  }
                }}
                onPointerDown={handleMicPointerDown}
                onPointerUp={handleMicPointerUp}
                onPointerLeave={handleMicPointerUp}
                disabled={isOffline || pendingTranscribe || recorderStatus === "requesting"}
                aria-label={micMode === "push" ? "Hold to talk" : "Record voice question"}
                title={
                  micMode === "push"
                    ? "Hold mic or Space to talk"
                    : "Tap mic or hold Space to speak"
                }
                className={cn(
                  "flex h-9 w-9 items-center justify-center rounded-full border border-border bg-raised text-accent transition-all hover:border-border-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50",
                  recorderStatus === "requesting" &&
                    "border-selected-border shadow-selected",
                )}
              >
                {pendingTranscribe || recorderStatus === "requesting" ? (
                  <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
                ) : (
                  <Mic className="h-4 w-4" aria-hidden="true" />
                )}
              </button>

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={attaching}
                aria-label="Attach PDF, DOCX, or TXT document"
                title="Upload PDF, DOCX, or TXT to knowledge base"
                className="flex h-9 w-9 items-center justify-center rounded-full border border-border bg-raised text-accent transition-colors hover:border-border-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
              >
                {attaching ? (
                  <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
                ) : (
                  <Paperclip className="h-4 w-4" aria-hidden="true" />
                )}
              </button>

              <span className="hidden pl-1 text-xs text-muted-foreground sm:inline">
                Space to speak · Esc to stop
              </span>
            </div>

            <div className="flex items-center gap-2">
              {isAssistantBusy && (
                <button
                  type="button"
                  onClick={onStopAssistant}
                  aria-label="Stop assistant"
                  className="inline-flex h-9 items-center gap-1.5 rounded-full border border-border bg-raised px-3 text-xs font-medium text-foreground hover:border-danger hover:text-danger focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                  <span>Stop</span>
                </button>
              )}

              <button
                type="submit"
                disabled={!canSend}
                aria-label="Send message"
                className={cn(
                  "flex h-9 w-9 items-center justify-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  canSend
                    ? "border-selected-border bg-primary text-primary-foreground hover:bg-primary-hover"
                    : "cursor-not-allowed border-border bg-raised text-muted-foreground hover:border-border",
                )}
                style={canSend ? { boxShadow: "var(--send-glow)" } : undefined}
              >
                <Send className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>
        </form>
      )}
    </div>
  );
}
