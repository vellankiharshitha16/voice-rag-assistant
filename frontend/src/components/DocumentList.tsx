import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  CheckCircle2,
  ExternalLink,
  FileText,
  Loader2,
  Trash2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { useToast } from "@/components/ui/toast";
import { deleteDocument, getDocumentFileUrl } from "@/lib/api";
import type { DocumentItem } from "@/lib/types";

interface DocumentListProps {
  documents: DocumentItem[];
  isLoading: boolean;
  isError: boolean;
  onRetryLoad: () => void;
}

function StatusChip({ doc }: { doc: DocumentItem }) {
  if (doc.status === "ready") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-success bg-success-bg px-2.5 py-0.5 text-[11px] font-semibold text-success">
        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
        Ready
      </span>
    );
  }
  if (doc.status === "processing") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-warning bg-warning-bg px-2.5 py-0.5 text-[11px] font-medium text-warning">
        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
        Processing
      </span>
    );
  }
  return (
    <span
      title={doc.error_message ?? "Ingestion failed"}
      className="inline-flex items-center gap-1 rounded-full border border-danger bg-danger-bg px-2.5 py-0.5 text-[11px] font-medium text-danger"
    >
      <AlertCircle className="h-3 w-3" aria-hidden="true" />
      Failed
    </span>
  );
}

/** Knowledge-base document list with processing, ready, and failed states, View, and Delete. */
export function DocumentList({
  documents,
  isLoading,
  isError,
  onRetryLoad,
}: DocumentListProps) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [confirmId, setConfirmId] = useState<string | null>(null);

  const deleteMutation = useMutation({
    mutationFn: deleteDocument,
    onSuccess: async () => {
      setConfirmId(null);
      await queryClient.invalidateQueries({ queryKey: ["documents"] });
      toast({ variant: "success", title: "Document deleted" });
    },
    onError: (err) => {
      toast({
        variant: "error",
        title: "Failed to delete document",
        description: err instanceof Error ? err.message : undefined,
      });
    },
  });

  if (isLoading) {
    return (
      <div className="space-y-2.5" aria-label="Loading documents">
        <div className="h-16 animate-pulse rounded-control border border-border bg-panel" />
        <div className="h-16 animate-pulse rounded-control border border-border bg-panel" />
        <div className="h-16 animate-pulse rounded-control border border-border bg-panel" />
      </div>
    );
  }

  if (isError) {
    return (
      <div className="rounded-panel border border-danger bg-panel p-6 text-center backdrop-blur-md">
        <p className="text-sm font-medium text-danger">Failed to load documents.</p>
        <Button variant="outline" size="sm" onClick={onRetryLoad} className="mt-3">
          Retry
        </Button>
      </div>
    );
  }

  if (documents.length === 0) {
    return (
      <div className="rounded-panel border border-border bg-panel p-8 text-center backdrop-blur-md">
        <FileText className="mx-auto h-8 w-8 text-muted-foreground" aria-hidden="true" />
        <p className="mt-3 text-sm font-semibold">No documents uploaded yet</p>
        <p className="mt-1 text-xs text-muted-foreground">
          Drop PDF, DOCX, or TXT files in the upload panel to index them.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {documents.map((doc) => {
        const uploadedDate = new Date(doc.created_at).toLocaleDateString(undefined, {
          month: "short",
          day: "numeric",
          year: "numeric",
        });

        return (
          <div
            key={doc.id}
            className="flex flex-col justify-between gap-3 rounded-control border border-border bg-panel p-4 backdrop-blur-md sm:flex-row sm:items-center"
          >
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <FileText className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
                <span className="truncate text-sm font-semibold text-foreground">
                  {doc.name}
                </span>
                <StatusChip doc={doc} />
              </div>
              <p className="text-xs text-muted-foreground">
                {doc.pages} {doc.pages === 1 ? "page" : "pages"} · {doc.chunks} chunks ·{" "}
                {uploadedDate}
              </p>
              {doc.status === "failed" && doc.error_message && (
                <p className="text-xs text-danger">{doc.error_message}</p>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <a
                href={getDocumentFileUrl(doc.id)}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={`View ${doc.name}`}
                className="inline-flex h-9 items-center gap-1.5 rounded-control border border-border bg-raised px-3 text-xs font-medium text-foreground transition-colors hover:border-border-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <ExternalLink className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                View
              </a>

              {confirmId === doc.id ? (
                <div className="flex items-center gap-1.5">
                  <Button
                    size="sm"
                    disabled={deleteMutation.isPending}
                    onClick={() => deleteMutation.mutate(doc.id)}
                    className="h-9 bg-danger text-primary-foreground hover:opacity-90"
                  >
                    Confirm
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => setConfirmId(null)}
                    disabled={deleteMutation.isPending}
                  >
                    Cancel
                  </Button>
                </div>
              ) : (
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => setConfirmId(doc.id)}
                  aria-label={`Delete ${doc.name}`}
                  className="text-muted-foreground hover:bg-danger-bg hover:text-danger"
                >
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                </Button>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
