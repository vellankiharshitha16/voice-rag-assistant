import { ArrowLeft, MessageSquare, Mic, Pause, Play, Square, SquarePen, X } from "lucide-react";
import { DeepSpaceBackground } from "@/components/DeepSpaceBackground";
import { VoiceOrb, type OrbState } from "@/components/VoiceOrb";
import { formatDurationClock } from "@/components/Waveform";
import type { RecorderStatus } from "@/hooks/useRecorder";
import { cn } from "@/lib/utils";

interface MobileVoiceViewProps {
  open: boolean;
  orbState: OrbState;
  orbLevel: number;
  statusLabel: string;
  captionText: string;
  recorderStatus: RecorderStatus;
  recorderDurationMs: number;
  errorHint: string | null;
  disabled: boolean;
  onClose: () => void;
  onNewChat: () => void;
  onStartRecording: () => void;
  onPauseRecording: () => void;
  onResumeRecording: () => void;
  onStopAndSendRecording: () => void;
  onCancelRecording: () => void;
  onStopAssistant: () => void;
  onRetryConnection: () => void;
}

/**
 * Full-screen mobile voice conversation overlay over the Deep Space backdrop.
 */
export function MobileVoiceView({
  open,
  orbState,
  orbLevel,
  statusLabel,
  captionText,
  recorderStatus,
  recorderDurationMs,
  errorHint,
  disabled,
  onClose,
  onNewChat,
  onStartRecording,
  onPauseRecording,
  onResumeRecording,
  onStopAndSendRecording,
  onCancelRecording,
  onStopAssistant,
  onRetryConnection,
}: MobileVoiceViewProps) {
  if (!open) {
    return null;
  }

  const isRecording = recorderStatus === "recording" || recorderStatus === "paused";
  const isAssistantBusy =
    orbState === "transcribing" || orbState === "thinking" || orbState === "speaking";

  const handlePrimaryOrbOrMicClick = () => {
    if (disabled) {
      onRetryConnection();
      return;
    }
    if (isRecording) {
      onStopAndSendRecording();
    } else if (isAssistantBusy) {
      onStopAssistant();
    } else {
      onStartRecording();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col justify-between overflow-hidden px-5 pb-[max(1.5rem,env(safe-area-inset-bottom))] pt-[max(1rem,env(safe-area-inset-top))] text-foreground md:hidden"
      role="dialog"
      aria-modal="true"
      aria-label="Full-screen voice conversation"
    >
      <DeepSpaceBackground orbActive={orbState === "listening" || orbState === "speaking"} />

      <div className="relative z-10 flex items-center justify-between">
        <button
          type="button"
          onClick={onClose}
          aria-label="Back to chat messages"
          className="flex h-10 w-10 items-center justify-center rounded-full border border-border bg-panel text-foreground backdrop-blur-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
        </button>

        <span className="text-xs font-semibold uppercase tracking-widest text-muted-foreground">
          Voice Mode
        </span>

        <button
          type="button"
          onClick={onNewChat}
          aria-label="Start new chat"
          className="flex h-10 w-10 items-center justify-center rounded-full border border-border bg-panel text-foreground backdrop-blur-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <SquarePen className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="relative z-10 flex flex-1 flex-col items-center justify-center gap-6 px-2 text-center">
        <VoiceOrb
          size="hero"
          state={orbState}
          level={orbLevel}
          label={
            isRecording
              ? `${recorderStatus === "paused" ? "Paused" : "Listening..."} ${formatDurationClock(recorderDurationMs)}`
              : statusLabel
          }
          errorHint={errorHint}
          onClick={handlePrimaryOrbOrMicClick}
          onRetry={orbState === "error" ? onRetryConnection : undefined}
        />

        {captionText && (
          <p className="max-h-40 max-w-xs overflow-y-auto text-base font-medium leading-[1.6] text-foreground">
            {captionText}
          </p>
        )}
      </div>

      <div className="relative z-10 flex items-center justify-around gap-4 pb-2">
        <button
          type="button"
          onClick={
            isRecording
              ? recorderStatus === "paused"
                ? onResumeRecording
                : onPauseRecording
              : onClose
          }
          aria-label={
            isRecording
              ? recorderStatus === "paused"
                ? "Resume recording"
                : "Pause recording"
              : "Switch to text chat"
          }
          className="flex h-12 w-12 items-center justify-center rounded-full border border-border bg-panel text-muted-foreground backdrop-blur-md transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {isRecording ? (
            recorderStatus === "paused" ? (
              <Play className="h-5 w-5" aria-hidden="true" />
            ) : (
              <Pause className="h-5 w-5" aria-hidden="true" />
            )
          ) : (
            <MessageSquare className="h-5 w-5" aria-hidden="true" />
          )}
        </button>

        <button
          type="button"
          onClick={handlePrimaryOrbOrMicClick}
          aria-label={
            isRecording
              ? "Send recording"
              : isAssistantBusy
                ? "Stop assistant"
                : "Start recording"
          }
          className={cn(
            "flex h-16 w-16 items-center justify-center rounded-full border transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
            isRecording
              ? "border-selected-border bg-primary text-primary-foreground shadow-selected"
              : isAssistantBusy
                ? "border-danger bg-danger-bg text-danger"
                : "border-selected-border bg-selected text-foreground shadow-selected",
          )}
        >
          {isRecording || isAssistantBusy ? (
            <Square className="h-5 w-5 fill-current" aria-hidden="true" />
          ) : (
            <Mic className="h-6 w-6" aria-hidden="true" />
          )}
        </button>

        <button
          type="button"
          onClick={() => {
            if (isRecording) {
              onCancelRecording();
            } else if (isAssistantBusy) {
              onStopAssistant();
            } else {
              onClose();
            }
          }}
          aria-label={isRecording || isAssistantBusy ? "Cancel" : "Close voice mode"}
          className="flex h-12 w-12 items-center justify-center rounded-full border border-border bg-panel text-muted-foreground backdrop-blur-md transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <X className="h-5 w-5" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
