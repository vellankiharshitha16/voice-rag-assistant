import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { AppSettings, ThemeMode } from "@/lib/types";

export type ActivePage = "chat" | "documents";

interface AppStoreState {
  activePage: ActivePage;
  activeSessionId: string | null;
  theme: ThemeMode;
  settingsOpen: boolean;
  sidebarOpen: boolean;
  sidebarCollapsed: boolean;
  mobileVoiceOpen: boolean;
  orbGlowActive: boolean;
  sessionTitles: Record<string, string>;
  settings: AppSettings;
  setActivePage: (page: ActivePage) => void;
  setActiveSessionId: (sessionId: string | null) => void;
  setTheme: (theme: ThemeMode) => void;
  setSettingsOpen: (open: boolean) => void;
  setSidebarOpen: (open: boolean) => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  setMobileVoiceOpen: (open: boolean) => void;
  setOrbGlowActive: (active: boolean) => void;
  setSessionTitle: (sessionId: string, title: string, overwrite?: boolean) => void;
  removeSessionTitle: (sessionId: string) => void;
  clearSessionTitles: () => void;
  updateSettings: (patch: Partial<AppSettings>) => void;
}

const DEFAULT_SETTINGS: AppSettings = {
  voiceEnabled: true,
  ttsVoice: "en-US-AriaNeural",
  speechRate: 1.0,
  language: "auto",
  micMode: "toggle",
  editTranscriptBeforeSend: false,
  showSourcesByDefault: true,
  developerMode: false,
  animatedBackground: true,
  backgroundIntensity: "low",
};

export function normalizeSessionTitle(raw: string): string {
  const singleLine = raw.replace(/\s+/g, " ").trim();
  if (!singleLine) {
    return "New conversation";
  }
  return singleLine.length > 64 ? `${singleLine.slice(0, 61)}...` : singleLine;
}

export const useAppStore = create<AppStoreState>()(
  persist(
    (set) => ({
      activePage: "chat",
      activeSessionId: null,
      theme: "dark",
      settingsOpen: false,
      sidebarOpen: false,
      sidebarCollapsed: false,
      mobileVoiceOpen: false,
      orbGlowActive: false,
      sessionTitles: {},
      settings: DEFAULT_SETTINGS,
      setActivePage: (activePage) => set({ activePage }),
      setActiveSessionId: (activeSessionId) => set({ activeSessionId }),
      setTheme: (theme) => set({ theme }),
      setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
      setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),
      setSidebarCollapsed: (sidebarCollapsed) => set({ sidebarCollapsed }),
      setMobileVoiceOpen: (mobileVoiceOpen) => set({ mobileVoiceOpen }),
      setOrbGlowActive: (orbGlowActive) => set({ orbGlowActive }),
      setSessionTitle: (sessionId, title, overwrite = false) =>
        set((state) => {
          if (!sessionId) {
            return state;
          }
          const clean = normalizeSessionTitle(title);
          if (!overwrite && state.sessionTitles[sessionId]) {
            return state;
          }
          if (state.sessionTitles[sessionId] === clean) {
            return state;
          }
          return {
            sessionTitles: { ...state.sessionTitles, [sessionId]: clean },
          };
        }),
      removeSessionTitle: (sessionId) =>
        set((state) => {
          if (!(sessionId in state.sessionTitles)) {
            return state;
          }
          const next = { ...state.sessionTitles };
          delete next[sessionId];
          return { sessionTitles: next };
        }),
      clearSessionTitles: () => set({ sessionTitles: {} }),
      updateSettings: (patch) =>
        set((state) => ({
          settings: { ...state.settings, ...patch },
        })),
    }),
    {
      name: "voice-rag-assistant-store",
      partialize: (state) => ({
        theme: state.theme,
        sidebarCollapsed: state.sidebarCollapsed,
        sessionTitles: state.sessionTitles,
        settings: state.settings,
      }),
    },
  ),
);

export function formatEdgeRate(speed: number): string {
  const pct = Math.round((speed - 1.0) * 100);
  return pct >= 0 ? `+${pct}%` : `${pct}%`;
}
