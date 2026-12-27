import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Menu } from "lucide-react";
import { DocumentList } from "@/components/DocumentList";
import { DocumentUploader } from "@/components/DocumentUploader";
import { Button } from "@/components/ui/button";
import { fetchDocuments } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/useAppStore";

/** Document management view over the same Deep Space backdrop with scroll-aware header. */
export function DocumentsPage() {
  const setSidebarOpen = useAppStore((s) => s.setSidebarOpen);
  const setActivePage = useAppStore((s) => s.setActivePage);
  const [isScrolled, setIsScrolled] = useState(false);

  const { data, isLoading, isError, refetch } = useQuery({
    queryKey: ["documents"],
    queryFn: fetchDocuments,
    refetchInterval: (query) => {
      const docs = query.state.data?.documents ?? [];
      return docs.some((doc) => doc.status === "processing") ? 2000 : false;
    },
  });

  const documents = data?.documents ?? [];
  const readyCount = documents.filter((d) => d.status === "ready").length;

  return (
    <div className="flex h-full min-h-0 flex-col bg-transparent">
      <header
        className={cn(
          "flex shrink-0 items-center justify-between gap-2 px-4 py-3 transition-colors duration-200 sm:px-6",
          isScrolled
            ? "border-b border-border bg-header backdrop-blur-md"
            : "border-b border-transparent bg-transparent",
        )}
      >
        <div className="flex items-center gap-3">
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open navigation menu"
            className="md:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </Button>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-foreground">
              Documents
            </h1>
            <p className="text-xs text-muted-foreground">
              <span className={readyCount > 0 ? "font-medium text-success" : undefined}>
                {readyCount} ready
              </span>{" "}
              for voice &amp; text Q&amp;A
            </p>
          </div>
        </div>

        <Button
          variant="outline"
          size="sm"
          onClick={() => setActivePage("chat")}
          className="gap-1.5"
        >
          <ArrowLeft className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
          <span>Back to Chat</span>
        </Button>
      </header>

      <main
        onScroll={(e) => setIsScrolled(e.currentTarget.scrollTop > 12)}
        className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6"
      >
        <div className="mx-auto grid max-w-5xl gap-6 lg:grid-cols-[1.05fr_0.95fr] lg:items-start">
          <DocumentUploader />

          <section
            aria-label="Uploaded documents"
            className="space-y-3 rounded-panel border border-border bg-panel p-4 backdrop-blur-md sm:p-5"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Uploaded Files ({documents.length})
              </h2>
            </div>
            <DocumentList
              documents={documents}
              isLoading={isLoading}
              isError={isError}
              onRetryLoad={() => void refetch()}
            />
          </section>
        </div>
      </main>
    </div>
  );
}
