import type {
  DocumentItem,
  DocumentListResponse,
  SessionDetailResponse,
  SessionSummary,
} from "@/lib/types";

export const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");
const ACCESS_KEY = (import.meta.env.VITE_ACCESS_KEY ?? "").trim();

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (ACCESS_KEY) {
    headers.set("X-API-Key", ACCESS_KEY);
  }
  return headers;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const msg = typeof body.detail === "string" ? body.detail : `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export function getDocumentFileUrl(docId: string): string {
  const baseUrl = `${API_BASE}/documents/${encodeURIComponent(docId)}/file`;
  return ACCESS_KEY ? `${baseUrl}?key=${encodeURIComponent(ACCESS_KEY)}` : baseUrl;
}

export async function fetchDocuments(): Promise<DocumentListResponse> {
  const res = await fetch(`${API_BASE}/documents`, { headers: buildHeaders() });
  return handleJson<DocumentListResponse>(res);
}

export function uploadDocumentWithProgress(
  file: File,
  onProgress: (percent: number) => void,
): Promise<DocumentItem> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/documents`);
    if (ACCESS_KEY) {
      xhr.setRequestHeader("X-API-Key", ACCESS_KEY);
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as DocumentItem);
        } catch {
          reject(new Error("Invalid response from upload endpoint."));
        }
      } else {
        try {
          const parsed = JSON.parse(xhr.responseText) as { detail?: string };
          reject(new Error(parsed.detail || `Upload failed (HTTP ${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (HTTP ${xhr.status})`));
        }
      }
    };

    xhr.onerror = () => reject(new Error("Network error while uploading document."));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export async function deleteDocument(docId: string): Promise<{ id: string; deleted: boolean }> {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
    headers: buildHeaders(),
  });
  return handleJson<{ id: string; deleted: boolean }>(res);
}

export async function fetchSessions(): Promise<{ sessions: SessionSummary[]; total: number }> {
  const res = await fetch(`${API_BASE}/sessions`, { headers: buildHeaders() });
  return handleJson<{ sessions: SessionSummary[]; total: number }>(res);
}

export async function fetchSessionDetail(sessionId: string): Promise<SessionDetailResponse> {
  const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
    headers: buildHeaders(),
  });
  return handleJson<SessionDetailResponse>(res);
}

export async function clearAllSessions(): Promise<{ deleted: number }> {
  const res = await fetch(`${API_BASE}/sessions`, {
    method: "DELETE",
    headers: buildHeaders(),
  });
  return handleJson<{ deleted: number }>(res);
}

export async function deleteSession(sessionId: string): Promise<{ id: string; deleted: boolean }> {
  const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
    headers: buildHeaders(),
  });
  return handleJson<{ id: string; deleted: boolean }>(res);
}

export async function transcribeAudio(
  blob: Blob,
  language?: string,
): Promise<{ text: string; language: string; duration: number; latency_ms: number }> {
  const ext = blob.type.includes("ogg") ? "ogg" : blob.type.includes("wav") ? "wav" : "webm";
  const form = new FormData();
  form.append("file", blob, `recording.${ext}`);
  if (language && language !== "auto") {
    form.append("language", language);
  }
  const res = await fetch(`${API_BASE}/transcribe`, {
    method: "POST",
    headers: buildHeaders(),
    body: form,
  });
  return handleJson(res);
}

export async function synthesizeTTS(
  text: string,
  voice?: string,
  rate?: string,
): Promise<ArrayBuffer> {
  const res = await fetch(`${API_BASE}/tts`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ text, voice: voice ?? null, rate: rate ?? null }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `TTS failed (HTTP ${res.status})`);
  }
  return res.arrayBuffer();
}

export async function submitFeedback(
  messageId: string,
  rating: 1 | -1,
  comment?: string,
): Promise<void> {
  const res = await fetch(`${API_BASE}/feedback`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ message_id: messageId, rating, comment: comment ?? null }),
  });
  await handleJson(res);
}
