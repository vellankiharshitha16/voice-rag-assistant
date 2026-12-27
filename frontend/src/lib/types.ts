export interface DocumentItem {
  id: string;
  name: string;
  status: "processing" | "ready" | "failed";
  pages: number;
  chunks: number;
  error_message: string | null;
  created_at: string;
}

export interface DocumentListResponse {
  documents: DocumentItem[];
  total: number;
}

export interface SourceChunk {
  doc_id: string;
  file_name: string;
  page: number;
  chunk_index: number;
  score: number;
  text: string;
}

export interface LatencyBreakdown {
  stt_ms?: number;
  rewrite_ms?: number;
  retrieval_ms?: number;
  llm_ms?: number;
  first_token_ms?: number;
  first_audio_ms?: number;
  total_ms?: number;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  text: string;
  sources: SourceChunk[];
  latencyBreakdown?: LatencyBreakdown;
  createdAt: string;
  isStreaming?: boolean;
  queryHint?: string;
}

export interface SessionSummary {
  id: string;
  created_at: string;
}

export interface SessionDetailResponse {
  id: string;
  created_at: string;
  messages: Array<{
    id: string;
    role: "user" | "assistant";
    text: string;
    sources: SourceChunk[];
    latency_breakdown: LatencyBreakdown;
    created_at: string;
  }>;
}

export type ThemeMode = "light" | "dark" | "system";
export type LanguageSetting = "auto" | "en" | "te" | "hi";
export type MicMode = "toggle" | "push";
export type BackgroundIntensity = "low" | "medium" | "high";

export interface AppSettings {
  voiceEnabled: boolean;
  ttsVoice: string;
  speechRate: number;
  language: LanguageSetting;
  micMode: MicMode;
  editTranscriptBeforeSend: boolean;
  showSourcesByDefault: boolean;
  developerMode: boolean;
  animatedBackground: boolean;
  backgroundIntensity: BackgroundIntensity;
}

export type WSServerMessage =
  | {
      type: "transcript";
      text: string;
      language: string;
      duration: number;
      latency_ms: number;
    }
  | {
      type: "sources";
      session_id: string;
      sources: SourceChunk[];
    }
  | {
      type: "token";
      token: string;
    }
  | {
      type: "audio_chunk";
      index: number;
      media_type: string;
      text: string;
      byte_length: number;
      latency_ms: number;
    }
  | {
      type: "done";
      session_id: string;
      message_id: string;
      answer: string;
      cancelled: boolean;
      latency_ms: LatencyBreakdown;
    }
  | {
      type: "error";
      detail: string;
    };
