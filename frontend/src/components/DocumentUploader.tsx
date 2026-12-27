import { useRef, useState, type DragEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { AlertCircle, CheckCircle2, FileUp, RotateCw, UploadCloud } from "lucide-react";
import { useToast } from "@/components/ui/toast";
import { uploadDocumentWithProgress } from "@/lib/api";
import { cn } from "@/lib/utils";

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt"];
const MAX_SIZE_BYTES = 20 * 1024 * 1024;

interface UploadJob {
  id: string;
  file: File;
  progress: number;
  status: "uploading" | "done" | "error";
  error?: string;
}

/**
 * Multi-file drag-and-drop uploader using CSS variable tokens:
 * dashed drop zone with blue-to-mint upload CTA, strictly PDF/DOCX/TXT.
 */
export function DocumentUploader() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [dragging, setDragging] = useState(false);
  const [jobs, setJobs] = useState<UploadJob[]>([]);

  const updateJob = (id: string, patch: Partial<UploadJob>) => {
    setJobs((prev) => prev.map((job) => (job.id === id ? { ...job, ...patch } : job)));
  };

  const runUpload = async (jobId: string, file: File) => {
    updateJob(jobId, { status: "uploading", progress: 0, error: undefined });
    try {
      await uploadDocumentWithProgress(file, (percent) => {
        updateJob(jobId, { progress: percent });
      });
      updateJob(jobId, { status: "done", progress: 100 });
      await queryClient.invalidateQueries({ queryKey: ["documents"] });
      toast({
        variant: "success",
        title: `Uploaded ${file.name}`,
        description: "Indexing started in the background.",
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Upload failed.";
      updateJob(jobId, { status: "error", error: msg });
      toast({ variant: "error", title: `Failed: ${file.name}`, description: msg });
    }
  };

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) {
      return;
    }

    Array.from(fileList).forEach((file) => {
      const lower = file.name.toLowerCase();
      const validExt = ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
      if (!validExt) {
        toast({
          variant: "error",
          title: `Unsupported file: ${file.name}`,
          description: "Only PDF, DOCX, and TXT files are supported.",
        });
        return;
      }
      if (file.size === 0) {
        toast({
          variant: "error",
          title: `Empty file: ${file.name}`,
          description: "Please choose a non-empty document.",
        });
        return;
      }
      if (file.size > MAX_SIZE_BYTES) {
        toast({
          variant: "error",
          title: `File too large: ${file.name}`,
          description: "Maximum upload size is 20 MB.",
        });
        return;
      }

      const jobId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      setJobs((prev) => [{ id: jobId, file, progress: 0, status: "uploading" }, ...prev]);
      void runUpload(jobId, file);
    });
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    handleFiles(event.dataTransfer.files);
  };

  return (
    <div className="space-y-4">
      <div className="rounded-panel border border-border bg-panel p-5 backdrop-blur-md sm:p-6">
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload documents by clicking or dragging files here"
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={cn(
            "flex cursor-pointer flex-col items-center justify-center rounded-panel border-2 border-dashed px-6 py-10 text-center transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
            dragging
              ? "border-success bg-success-bg"
              : "border-border bg-input hover:border-border-strong hover:bg-raised",
          )}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = "";
            }}
          />

          <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-control border border-border bg-raised text-accent">
            <UploadCloud className="h-6 w-6" aria-hidden="true" />
          </div>

          <p className="text-base font-semibold tracking-tight text-foreground">
            Drag and drop your files here,
            <br />
            or click to browse
          </p>
          <p className="mt-2 text-xs text-muted-foreground">
            PDF, DOCX, or TXT · Multiple files · Max 20 MB per file
          </p>
        </div>

        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="mt-4 inline-flex h-11 w-full items-center justify-center gap-2 rounded-control bg-gradient-to-r from-upload-from to-upload-to px-5 text-sm font-semibold text-upload-foreground transition-opacity hover:opacity-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <FileUp className="h-4 w-4" aria-hidden="true" />
          Upload Documents
        </button>
      </div>

      {jobs.length > 0 && (
        <ul className="space-y-2" aria-label="Upload progress">
          {jobs.slice(0, 5).map((job) => (
            <li
              key={job.id}
              className="rounded-control border border-border bg-panel p-3.5 text-xs backdrop-blur-md"
            >
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="truncate font-medium text-foreground">{job.file.name}</span>
                {job.status === "done" ? (
                  <span className="inline-flex shrink-0 items-center gap-1 font-medium text-success">
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Uploaded
                  </span>
                ) : job.status === "error" ? (
                  <div className="flex shrink-0 items-center gap-2">
                    <span className="inline-flex items-center gap-1 text-danger">
                      <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                      {job.error}
                    </span>
                    <button
                      type="button"
                      onClick={() => void runUpload(job.id, job.file)}
                      className="inline-flex items-center gap-1 rounded-lg border border-border bg-raised px-2 py-0.5 font-medium text-foreground hover:border-border-strong"
                    >
                      <RotateCw className="h-3 w-3" aria-hidden="true" />
                      Retry
                    </button>
                  </div>
                ) : (
                  <span className="shrink-0 tabular-nums text-muted-foreground">
                    {job.progress}%
                  </span>
                )}
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-raised">
                <div
                  className={cn(
                    "h-full transition-all duration-150",
                    job.status === "error"
                      ? "bg-danger"
                      : job.status === "done"
                        ? "bg-success"
                        : "bg-gradient-to-r from-upload-from to-upload-to",
                  )}
                  style={{ width: `${job.progress}%` }}
                />
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
