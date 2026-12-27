import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ChevronDown,
  ChevronUp,
  Files,
  MessageSquare,
  MoreHorizontal,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Search,
  Settings,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import { ThemeToggle } from "@/components/ThemeToggle";
import { useToast } from "@/components/ui/toast";
import { deleteSession, fetchDocuments, fetchSessionDetail, fetchSessions } from "@/lib/api";
import type { SessionSummary } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/useAppStore";

interface SidebarProps {
  onNewChat: () => void;
  onSelectSession: (sessionId: string) => void;
}

type DateBucket = "Today" | "Yesterday" | "Previous 7 days" | "Older";

function getDateBucket(isoDate: string): DateBucket {
  const date = new Date(isoDate);
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfItem = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  const diffDays = Math.round((startOfToday - startOfItem) / (24 * 60 * 60 * 1000));

  if (diffDays <= 0) {
    return "Today";
  }
  if (diffDays === 1) {
    return "Yesterday";
  }
  if (diffDays <= 7) {
    return "Previous 7 days";
  }
  return "Older";
}

const BUCKET_ORDER: DateBucket[] = ["Today", "Yesterday", "Previous 7 days", "Older"];

/**
 * 280px translucent sidebar with 16px backdrop blur, grouped rounded panels,
 * collapsible date groups titled by the first question, "..." menu on active/hovered chat,
 * and unclipped Settings + Theme switcher at the bottom.
 */
export function Sidebar({ onNewChat, onSelectSession }: SidebarProps) {
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const activePage = useAppStore((s) => s.activePage);
  const activeSessionId = useAppStore((s) => s.activeSessionId);
  const sidebarOpen = useAppStore((s) => s.sidebarOpen);
  const sidebarCollapsed = useAppStore((s) => s.sidebarCollapsed);
  const sessionTitles = useAppStore((s) => s.sessionTitles);
  const setActivePage = useAppStore((s) => s.setActivePage);
  const setActiveSessionId = useAppStore((s) => s.setActiveSessionId);
  const setSettingsOpen = useAppStore((s) => s.setSettingsOpen);
  const setSidebarOpen = useAppStore((s) => s.setSidebarOpen);
  const setSidebarCollapsed = useAppStore((s) => s.setSidebarCollapsed);
  const setSessionTitle = useAppStore((s) => s.setSessionTitle);
  const removeSessionTitle = useAppStore((s) => s.removeSessionTitle);

  const [searchQuery, setSearchQuery] = useState("");
  const [collapsedBuckets, setCollapsedBuckets] = useState<Record<string, boolean>>({});
  const [menuSessionId, setMenuSessionId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const attemptedFetchRef = useRef<Set<string>>(new Set());
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const isMac =
    typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform);

  const { data: sessionsData, isLoading } = useQuery({
    queryKey: ["sessions"],
    queryFn: fetchSessions,
  });

  const { data: docsData } = useQuery({
    queryKey: ["documents"],
    queryFn: fetchDocuments,
  });

  const sessions = sessionsData?.sessions ?? [];
  const readyDocCount =
    docsData?.documents.filter((doc) => doc.status === "ready").length ?? 0;

  // Hydrate missing session titles from first user question
  useEffect(() => {
    const missing = sessions
      .filter((s) => !sessionTitles[s.id] && !attemptedFetchRef.current.has(s.id))
      .slice(0, 8);
    if (missing.length === 0) {
      return;
    }

    let cancelled = false;
    void (async () => {
      for (const item of missing) {
        if (cancelled) {
          break;
        }
        attemptedFetchRef.current.add(item.id);
        try {
          const detail = await fetchSessionDetail(item.id);
          const firstUser = detail.messages.find((m) => m.role === "user");
          setSessionTitle(item.id, firstUser?.text || "Untitled chat");
        } catch {
          // Ignore transient errors while hydrating older titles.
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [sessions, sessionTitles, setSessionTitle]);

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (sidebarCollapsed) {
          setSidebarCollapsed(false);
        }
        window.requestAnimationFrame(() => {
          searchInputRef.current?.focus();
          searchInputRef.current?.select();
        });
      }
    };
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [setSidebarCollapsed, sidebarCollapsed]);

  useEffect(() => {
    if (!menuSessionId) {
      return;
    }
    const handlePointer = () => setMenuSessionId(null);
    window.addEventListener("click", handlePointer);
    return () => window.removeEventListener("click", handlePointer);
  }, [menuSessionId]);

  const deleteMutation = useMutation({
    mutationFn: deleteSession,
    onSuccess: async (_res, deletedId) => {
      removeSessionTitle(deletedId);
      setMenuSessionId(null);
      if (activeSessionId === deletedId) {
        setActiveSessionId(null);
        onNewChat();
      }
      await queryClient.invalidateQueries({ queryKey: ["sessions"] });
      toast({ variant: "success", title: "Chat deleted" });
    },
    onError: (err) => {
      toast({
        variant: "error",
        title: "Could not delete chat",
        description: err instanceof Error ? err.message : undefined,
      });
    },
  });

  const groupedSessions = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const groups: Record<DateBucket, Array<{ session: SessionSummary; title: string }>> = {
      Today: [],
      Yesterday: [],
      "Previous 7 days": [],
      Older: [],
    };

    for (const session of sessions) {
      const title = sessionTitles[session.id] ?? "Loading title...";
      if (query && !title.toLowerCase().includes(query)) {
        continue;
      }
      groups[getDateBucket(session.created_at)].push({ session, title });
    }
    return groups;
  }, [searchQuery, sessionTitles, sessions]);

  const handleCommitRename = (sessionId: string) => {
    if (renameDraft.trim()) {
      setSessionTitle(sessionId, renameDraft, true);
    }
    setRenamingId(null);
    setRenameDraft("");
  };

  const renderPanelContent = (isMobileDrawer: boolean) => (
    <div className="flex h-full min-h-0 flex-col gap-3 bg-sidebar p-3 text-foreground backdrop-blur-[16px]">
      {/* Top search bar + collapse button */}
      <div className="flex shrink-0 items-center gap-2">
        <div className="relative min-w-0 flex-1">
          <label
            htmlFor={isMobileDrawer ? "sidebar-search-mobile" : "sidebar-search-input"}
            className="sr-only"
          >
            Search chats
          </label>
          <Search
            className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <input
            ref={isMobileDrawer ? undefined : searchInputRef}
            id={isMobileDrawer ? "sidebar-search-mobile" : "sidebar-search-input"}
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search chats"
            className="h-9 w-full rounded-control border border-border bg-panel pl-8 pr-14 text-xs text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          />
          {searchQuery ? (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              aria-label="Clear search"
              className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          ) : (
            <kbd
              aria-hidden="true"
              className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 rounded border border-border bg-raised px-1.5 py-0.5 font-sans text-[10px] font-medium text-muted-foreground"
            >
              {isMac ? "⌘K" : "Ctrl+K"}
            </kbd>
          )}
        </div>

        <button
          type="button"
          onClick={() => {
            if (isMobileDrawer) {
              setSidebarOpen(false);
            } else {
              setSidebarCollapsed(true);
            }
          }}
          aria-label={isMobileDrawer ? "Close navigation drawer" : "Collapse sidebar"}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-control border border-border bg-panel text-muted-foreground transition-colors hover:border-border-strong hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {isMobileDrawer ? (
            <X className="h-4 w-4" aria-hidden="true" />
          ) : (
            <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
          )}
        </button>
      </div>

      {/* Primary actions */}
      <div className="shrink-0 space-y-1.5 rounded-panel border border-border bg-panel p-2 backdrop-blur-md">
        <button
          type="button"
          onClick={() => {
            onNewChat();
            setSidebarOpen(false);
          }}
          className="flex w-full items-center gap-2.5 rounded-control bg-primary px-3 py-2.5 text-left text-sm font-semibold text-primary-foreground transition-colors hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <SquarePen className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>New chat</span>
        </button>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => {
              setActivePage("chat");
              setSidebarOpen(false);
            }}
            className={cn(
              "flex items-center justify-center gap-1.5 rounded-control border px-2.5 py-2 text-xs font-medium transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              activePage === "chat"
                ? "border-selected-border bg-selected text-foreground shadow-selected"
                : "border-transparent text-muted-foreground hover:bg-raised hover:text-foreground",
            )}
          >
            <MessageSquare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Chat</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setActivePage("documents");
              setSidebarOpen(false);
            }}
            className={cn(
              "flex items-center justify-center gap-1.5 rounded-control border px-2.5 py-2 text-xs font-medium transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              activePage === "documents"
                ? "border-selected-border bg-selected text-foreground shadow-selected"
                : "border-transparent text-muted-foreground hover:bg-raised hover:text-foreground",
            )}
          >
            <Files className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Docs</span>
            <span
              className={cn(
                "rounded-full px-1.5 py-0.5 text-[10px] font-semibold tabular-nums",
                readyDocCount > 0 ? "bg-success-bg text-success" : "bg-raised text-muted-foreground",
              )}
            >
              {readyDocCount}
            </span>
          </button>
        </div>
      </div>

      {/* Collapsible date-grouped sessions */}
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-0.5">
        {isLoading ? (
          <div className="space-y-2 p-2">
            <div className="h-3.5 w-16 animate-pulse rounded bg-raised" />
            <div className="h-9 animate-pulse rounded-control bg-raised" />
            <div className="h-9 animate-pulse rounded-control bg-raised" />
          </div>
        ) : sessions.length === 0 ? (
          <div className="px-3 py-5 text-center text-xs text-muted-foreground">
            Saved conversations appear here.
          </div>
        ) : (
          BUCKET_ORDER.map((bucket) => {
            const entries = groupedSessions[bucket];
            if (entries.length === 0) {
              return null;
            }
            const isCollapsed = Boolean(collapsedBuckets[bucket]);

            return (
              <section key={bucket} aria-label={bucket}>
                <button
                  type="button"
                  onClick={() =>
                    setCollapsedBuckets((prev) => ({ ...prev, [bucket]: !prev[bucket] }))
                  }
                  aria-expanded={!isCollapsed}
                  className="flex w-full items-center justify-between rounded-control px-2.5 py-1 text-[11px] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <span>{bucket}</span>
                  {isCollapsed ? (
                    <ChevronUp className="h-3 w-3 text-muted-foreground" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="h-3 w-3 text-muted-foreground" aria-hidden="true" />
                  )}
                </button>

                {!isCollapsed && (
                  <ul className="mt-1 space-y-0.5">
                    {entries.map(({ session, title }) => {
                      const selected =
                        activeSessionId === session.id && activePage === "chat";
                      const menuOpen = menuSessionId === session.id;
                      const isRenaming = renamingId === session.id;

                      return (
                        <li key={session.id} className="group relative">
                          {isRenaming ? (
                            <form
                              onSubmit={(e) => {
                                e.preventDefault();
                                handleCommitRename(session.id);
                              }}
                              className="px-0.5"
                            >
                              <input
                                type="text"
                                autoFocus
                                value={renameDraft}
                                onChange={(e) => setRenameDraft(e.target.value)}
                                onBlur={() => handleCommitRename(session.id)}
                                onKeyDown={(e) => {
                                  if (e.key === "Escape") {
                                    setRenamingId(null);
                                  }
                                }}
                                aria-label="Rename conversation"
                                className="h-9 w-full rounded-control border border-selected-border bg-input px-2.5 text-xs text-foreground focus-visible:outline-none"
                              />
                            </form>
                          ) : (
                            <div
                              className={cn(
                                "flex h-9 items-center gap-1 rounded-control px-2.5 transition-colors",
                                selected
                                  ? "bg-selected text-foreground"
                                  : "text-muted-foreground hover:bg-raised hover:text-foreground",
                              )}
                            >
                              <button
                                type="button"
                                onClick={() => {
                                  onSelectSession(session.id);
                                  setActivePage("chat");
                                  setSidebarOpen(false);
                                }}
                                className="min-w-0 flex-1 truncate py-0.5 text-left text-xs font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                                title={title}
                              >
                                {title}
                              </button>

                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setMenuSessionId(menuOpen ? null : session.id);
                                }}
                                aria-label={`Options for ${title}`}
                                aria-expanded={menuOpen}
                                className={cn(
                                  "flex h-6 w-6 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-opacity hover:bg-panel hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                                  selected || menuOpen
                                    ? "opacity-100"
                                    : "opacity-0 group-hover:opacity-100 group-focus-within:opacity-100",
                                )}
                              >
                                <MoreHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            </div>
                          )}

                          {menuOpen && (
                            <div
                              role="menu"
                              onClick={(e) => e.stopPropagation()}
                              className="absolute right-1 top-9 z-30 w-36 rounded-control border border-border bg-panel p-1 shadow-xl backdrop-blur-[16px]"
                            >
                              <button
                                type="button"
                                role="menuitem"
                                onClick={() => {
                                  setMenuSessionId(null);
                                  setRenamingId(session.id);
                                  setRenameDraft(title);
                                }}
                                className="flex w-full items-center gap-2 rounded-[10px] px-2.5 py-1.5 text-left text-xs text-foreground hover:bg-raised"
                              >
                                <Pencil className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                                Rename
                              </button>
                              <button
                                type="button"
                                role="menuitem"
                                disabled={deleteMutation.isPending}
                                onClick={() => deleteMutation.mutate(session.id)}
                                className="flex w-full items-center gap-2 rounded-[10px] px-2.5 py-1.5 text-left text-xs text-danger hover:bg-danger-bg"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                Delete
                              </button>
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                )}
              </section>
            );
          })
        )}
      </div>

      {/* Pinned bottom Settings + Theme switcher */}
      <div className="shrink-0 space-y-2 rounded-panel border border-border bg-panel p-2.5 backdrop-blur-md">
        <button
          type="button"
          onClick={() => setSettingsOpen(true)}
          className="flex w-full items-center gap-2.5 rounded-control px-2.5 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-raised hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Settings className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
          <span>Settings</span>
        </button>
        <ThemeToggle />
      </div>
    </div>
  );

  return (
    <>
      {sidebarCollapsed ? (
        <aside className="hidden h-full shrink-0 flex-col items-center gap-2.5 border-r border-border bg-sidebar p-2.5 backdrop-blur-[16px] md:flex">
          <button
            type="button"
            onClick={() => setSidebarCollapsed(false)}
            aria-label="Expand sidebar"
            className="flex h-10 w-10 items-center justify-center rounded-control border border-border bg-panel text-muted-foreground hover:border-border-strong hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={onNewChat}
            aria-label="New chat"
            className="flex h-10 w-10 items-center justify-center rounded-control bg-primary text-primary-foreground hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <SquarePen className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => setActivePage("documents")}
            aria-label="Documents"
            className={cn(
              "flex h-10 w-10 items-center justify-center rounded-control border bg-panel focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              activePage === "documents"
                ? "border-selected-border bg-selected text-foreground shadow-selected"
                : "border-border text-muted-foreground hover:text-foreground",
            )}
          >
            <Files className="h-4 w-4" aria-hidden="true" />
          </button>
          <div className="mt-auto">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              aria-label="Settings"
              className="flex h-10 w-10 items-center justify-center rounded-control border border-border bg-panel text-accent hover:border-border-strong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <Settings className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </aside>
      ) : (
        <aside className="hidden h-full w-[280px] shrink-0 border-r border-border md:block">
          {renderPanelContent(false)}
        </aside>
      )}

      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 flex md:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Navigation menu"
        >
          <div
            className="fixed inset-0 bg-scrim backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-10 h-full w-[min(85vw,280px)] border-r border-border shadow-2xl">
            {renderPanelContent(true)}
          </aside>
        </div>
      )}
    </>
  );
}
