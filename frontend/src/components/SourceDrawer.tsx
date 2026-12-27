import { useEffect } from "react";
import { ExternalLink, FileText, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { getDocumentFileUrl } from "@/lib/api";
import type { GroupedSource } from "@/lib/citations";

interface SourceDrawerProps {
  group: GroupedSource | null;
  queryHint?: string;
  onClose: () => void;
}

function renderHighlightedText(text: string, queryHint?: string) {
  if (!queryHint?.trim()) {
    return text;
  }
  const terms = Array.from(
    new Set(
      queryHint
        .toLowerCase()
        .split(/\W+/)
        .filter((word) => word.length >= 3),
    ),
  );
  if (terms.length === 0) {
    return text;
  }

  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(regex);

  return parts.map((part, idx) =>
    idx % 2 === 1 ? (
      <mark key={idx} className="rounded bg-selected px-0.5 text-foreground">
        {part}
      </mark>
    ) : (
      <span key={idx}>{part}</span>
    ),
  );
}

/**
 * Slide-over source drawer displaying every matched passage for the selected
 * file + page group along with relevance scores and direct document download link.
 */
export function SourceDrawer({ group, queryHint, onClose }: SourceDrawerProps) {
  useEffect(() => {
    if (!group) {
      return;
    }
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [onClose, group]);

  if (!group) {
    return null;
  }

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end bg-scrim backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={`Source passages from ${group.fileName}, page ${group.page}`}
      onClick={onClose}
    >
      <aside
        className="flex h-full w-full max-w-md flex-col border-l border-border bg-panel text-foreground shadow-2xl backdrop-blur-[16px]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-border px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="flex h-5 min-w-[20px] items-center justify-center rounded-full bg-selected px-1.5 text-xs font-semibold text-accent">
                {group.index}
              </span>
              <FileText className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
              <h2 className="truncate text-base font-semibold">{group.fileName}</h2>
            </div>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Page {group.page} · {group.passages.length}{" "}
              {group.passages.length === 1 ? "matched passage" : "matched passages"}
            </p>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close source drawer">
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {group.passages.map((passage) => (
            <div
              key={`${passage.doc_id}:${passage.chunk_index}`}
              className="rounded-control border border-border bg-raised p-4"
            >
              <div className="mb-2 flex items-center justify-between text-xs font-medium text-muted-foreground">
                <span>Chunk #{passage.chunk_index + 1}</span>
                <span className="tabular-nums">
                  Relevance {(passage.score * 100).toFixed(1)}%
                </span>
              </div>
              <p className="whitespace-pre-wrap text-base leading-[1.6] text-foreground">
                {renderHighlightedText(passage.text, queryHint)}
              </p>
            </div>
          ))}
        </div>

        {group.docId && (
          <div className="border-t border-border px-5 py-4">
            <a
              href={getDocumentFileUrl(group.docId)}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex w-full items-center justify-center gap-2 rounded-control bg-primary px-4 py-2.5 text-sm font-semibold text-primary-foreground transition-colors hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <ExternalLink className="h-4 w-4" aria-hidden="true" />
              Open Document
            </a>
          </div>
        )}
      </aside>
    </div>
  );
}
