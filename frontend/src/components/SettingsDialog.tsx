import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Mic, SlidersHorizontal, Trash2, Volume2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useToast } from "@/components/ui/toast";
import { clearAllSessions } from "@/lib/api";
import type { BackgroundIntensity, LanguageSetting, MicMode } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/useAppStore";

const VOICE_OPTIONS = [
  { value: "en-US-AriaNeural", label: "English (US) · Aria" },
  { value: "en-US-GuyNeural", label: "English (US) · Guy" },
  { value: "en-GB-SoniaNeural", label: "English (UK) · Sonia" },
  { value: "te-IN-ShrutiNeural", label: "Telugu (India) · Shruti" },
  { value: "hi-IN-SwaraNeural", label: "Hindi (India) · Swara" },
];

const LANGUAGE_OPTIONS: Array<{ value: LanguageSetting; label: string }> = [
  { value: "auto", label: "Auto-detect" },
  { value: "en", label: "English" },
  { value: "te", label: "Telugu" },
  { value: "hi", label: "Hindi" },
];

type SettingsSection = "voice" | "mic" | "display";

const INTENSITY_LEVELS: BackgroundIntensity[] = ["low", "medium", "high"];

const SECTIONS: Array<{ id: SettingsSection; label: string; icon: typeof Volume2 }> = [
  { id: "voice", label: "Voice & Audio", icon: Volume2 },
  { id: "mic", label: "Mic & Capture", icon: Mic },
  { id: "display", label: "Display & Data", icon: SlidersHorizontal },
];

interface SettingsDialogProps {
  onHistoryCleared: () => void;
}

/** Accessible settings modal using CSS token variables and selected-item blue glow. */
export function SettingsDialog({ onHistoryCleared }: SettingsDialogProps) {
  const open = useAppStore((s) => s.settingsOpen);
  const settings = useAppStore((s) => s.settings);
  const setOpen = useAppStore((s) => s.setSettingsOpen);
  const updateSettings = useAppStore((s) => s.updateSettings);
  const clearSessionTitles = useAppStore((s) => s.clearSessionTitles);
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const [activeSection, setActiveSection] = useState<SettingsSection>("voice");
  const [confirmClear, setConfirmClear] = useState(false);

  useEffect(() => {
    if (!open) {
      setConfirmClear(false);
      return;
    }
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, setOpen]);

  const clearMutation = useMutation({
    mutationFn: clearAllSessions,
    onSuccess: async () => {
      setConfirmClear(false);
      clearSessionTitles();
      await queryClient.invalidateQueries({ queryKey: ["sessions"] });
      onHistoryCleared();
      toast({ variant: "success", title: "Conversation history cleared" });
    },
    onError: (err) => {
      toast({
        variant: "error",
        title: "Failed to clear history",
        description: err instanceof Error ? err.message : undefined,
      });
    },
  });

  if (!open) {
    return null;
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-scrim p-3 backdrop-blur-sm sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Assistant Settings"
      onClick={() => setOpen(false)}
    >
      <div
        className="flex max-h-[90dvh] w-full max-w-xl flex-col overflow-hidden rounded-panel border border-border bg-panel text-foreground shadow-2xl backdrop-blur-[16px]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-border px-5 py-4">
          <h2 className="text-lg font-semibold tracking-tight">Settings</h2>
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setOpen(false)}
            aria-label="Close settings"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>

        <div className="flex min-h-0 flex-1 flex-col sm:flex-row">
          <nav
            aria-label="Settings sections"
            className="flex shrink-0 gap-1.5 border-b border-border bg-raised p-3 sm:w-48 sm:flex-col sm:border-b-0 sm:border-r"
          >
            {SECTIONS.map((sec) => {
              const Icon = sec.icon;
              const selected = activeSection === sec.id;
              return (
                <button
                  key={sec.id}
                  type="button"
                  onClick={() => setActiveSection(sec.id)}
                  className={cn(
                    "flex flex-1 items-center gap-2 rounded-control border px-3 py-2 text-left text-xs font-medium transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:flex-none sm:text-sm",
                    selected
                      ? "border-selected-border bg-selected text-foreground shadow-selected"
                      : "border-transparent text-muted-foreground hover:bg-panel hover:text-foreground",
                  )}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="truncate">{sec.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-5 text-sm">
            {activeSection === "voice" && (
              <div className="space-y-4">
                <label className="flex items-center justify-between gap-3 rounded-control border border-border bg-raised px-4 py-3">
                  <div>
                    <p className="font-medium">Spoken responses (TTS)</p>
                    <p className="text-xs text-muted-foreground">
                      Speak answers sentence by sentence as they stream
                    </p>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.voiceEnabled}
                    onChange={(e) => updateSettings({ voiceEnabled: e.target.checked })}
                    className="h-4 w-4 accent-primary"
                  />
                </label>

                <label className="block space-y-1.5">
                  <span className="text-xs font-medium text-muted-foreground">TTS Voice</span>
                  <select
                    value={settings.ttsVoice}
                    onChange={(e) => updateSettings({ ttsVoice: e.target.value })}
                    className="h-10 w-full rounded-control border border-border bg-input px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {VOICE_OPTIONS.map((v) => (
                      <option key={v.value} value={v.value}>
                        {v.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block space-y-2 rounded-control border border-border bg-raised p-4">
                  <div className="flex justify-between text-xs font-medium">
                    <span className="text-muted-foreground">Speech Speed</span>
                    <span className="tabular-nums text-foreground">
                      {settings.speechRate.toFixed(2)}x
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.8}
                    max={1.5}
                    step={0.05}
                    value={settings.speechRate}
                    onChange={(e) => updateSettings({ speechRate: Number(e.target.value) })}
                    className="w-full accent-primary"
                  />
                </label>
              </div>
            )}

            {activeSection === "mic" && (
              <div className="space-y-4">
                <div className="space-y-2">
                  <span className="text-xs font-medium text-muted-foreground">Mic Mode</span>
                  <div className="grid grid-cols-2 gap-2.5">
                    {(
                      [
                        { value: "toggle", title: "Tap to toggle", desc: "Click or press Space" },
                        { value: "push", title: "Push to talk", desc: "Hold mic or Space" },
                      ] as Array<{ value: MicMode; title: string; desc: string }>
                    ).map((mode) => {
                      const selected = settings.micMode === mode.value;
                      return (
                        <button
                          key={mode.value}
                          type="button"
                          onClick={() => updateSettings({ micMode: mode.value })}
                          className={cn(
                            "rounded-control border p-3 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                            selected
                              ? "border-selected-border bg-selected text-foreground shadow-selected"
                              : "border-border bg-raised text-muted-foreground hover:text-foreground",
                          )}
                        >
                          <p className="text-xs font-semibold text-foreground">{mode.title}</p>
                          <p className="mt-0.5 text-[11px] text-muted-foreground">{mode.desc}</p>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <label className="block space-y-1.5">
                  <span className="text-xs font-medium text-muted-foreground">
                    Speech Language
                  </span>
                  <select
                    value={settings.language}
                    onChange={(e) =>
                      updateSettings({ language: e.target.value as LanguageSetting })
                    }
                    className="h-10 w-full rounded-control border border-border bg-input px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {LANGUAGE_OPTIONS.map((lang) => (
                      <option key={lang.value} value={lang.value}>
                        {lang.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center justify-between gap-3 rounded-control border border-border bg-raised px-4 py-3">
                  <div>
                    <p className="font-medium">Edit transcript before sending</p>
                    <p className="text-xs text-muted-foreground">
                      Review voice recognition in the composer before asking
                    </p>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.editTranscriptBeforeSend}
                    onChange={(e) =>
                      updateSettings({ editTranscriptBeforeSend: e.target.checked })
                    }
                    className="h-4 w-4 accent-primary"
                  />
                </label>
              </div>
            )}

            {activeSection === "display" && (
              <div className="space-y-4">
                <label className="flex items-center justify-between gap-3 rounded-control border border-border bg-raised px-4 py-3">
                  <div>
                    <p className="font-medium">Animated background</p>
                    <p className="text-xs text-muted-foreground">
                      Gently rotate calm backdrop scenes every 12 seconds
                    </p>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.animatedBackground}
                    onChange={(e) =>
                      updateSettings({ animatedBackground: e.target.checked })
                    }
                    className="h-4 w-4 accent-primary"
                  />
                </label>

                <label
                  className={cn(
                    "block space-y-2 rounded-control border border-border bg-raised p-4",
                    !settings.animatedBackground && "opacity-60",
                  )}
                >
                  <div className="flex justify-between text-xs font-medium">
                    <span className="text-muted-foreground">Background intensity</span>
                    <span className="capitalize text-foreground">
                      {settings.backgroundIntensity}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={1}
                    disabled={!settings.animatedBackground}
                    value={Math.max(0, INTENSITY_LEVELS.indexOf(settings.backgroundIntensity))}
                    aria-label="Background intensity"
                    aria-valuetext={settings.backgroundIntensity}
                    onChange={(e) =>
                      updateSettings({
                        backgroundIntensity:
                          INTENSITY_LEVELS[Number(e.target.value)] ?? "low",
                      })
                    }
                    className="w-full accent-primary disabled:cursor-not-allowed"
                  />
                  <div className="flex justify-between text-[11px] text-muted-foreground">
                    <span>Low</span>
                    <span>Medium</span>
                    <span>High</span>
                  </div>
                </label>

                <label className="flex items-center justify-between gap-3 rounded-control border border-border bg-raised px-4 py-3">
                  <span>Show citations expanded by default</span>
                  <input
                    type="checkbox"
                    checked={settings.showSourcesByDefault}
                    onChange={(e) =>
                      updateSettings({ showSourcesByDefault: e.target.checked })
                    }
                    className="h-4 w-4 accent-primary"
                  />
                </label>

                <label className="flex items-center justify-between gap-3 rounded-control border border-border bg-raised px-4 py-3">
                  <div>
                    <p className="font-medium">Developer mode</p>
                    <p className="text-xs text-muted-foreground">
                      Show per-message latency badges
                    </p>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.developerMode}
                    onChange={(e) => updateSettings({ developerMode: e.target.checked })}
                    className="h-4 w-4 accent-primary"
                  />
                </label>

                <div className="border-t border-border pt-4">
                  {confirmClear ? (
                    <div className="flex items-center justify-between gap-2 rounded-control border border-danger bg-danger-bg px-4 py-2.5">
                      <span className="text-xs font-medium text-danger">
                        Delete all saved sessions?
                      </span>
                      <div className="flex gap-2">
                        <Button
                          size="sm"
                          onClick={() => clearMutation.mutate()}
                          disabled={clearMutation.isPending}
                          className="bg-danger text-primary-foreground hover:opacity-90"
                        >
                          Yes, clear
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => setConfirmClear(false)}
                        >
                          Cancel
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setConfirmClear(true)}
                      className="w-full justify-center gap-2 text-danger hover:border-danger hover:bg-danger-bg"
                    >
                      <Trash2 className="h-4 w-4" aria-hidden="true" />
                      Clear Chat History
                    </Button>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
