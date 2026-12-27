import type { GroupedSource } from "@/lib/citations";
import { cn } from "@/lib/utils";

interface CitationChipProps {
  group: GroupedSource;
  highlighted?: boolean;
  onHoverChange?: (groupKey: string | null) => void;
  onSelect: (group: GroupedSource) => void;
}

function truncateFileName(name: string, maxLength = 24): string {
  if (name.length <= maxLength) {
    return name;
  }
  return `${name.slice(0, maxLength - 1)}…`;
}

/**
 * Compact source pill displaying [number], file name truncated to 24 chars,
 * and "p. <page>". Supports synchronized highlight with inline citations.
 */
export function CitationChip({
  group,
  highlighted = false,
  onHoverChange,
  onSelect,
}: CitationChipProps) {
  const passageCount = group.passages.length;
  const displayName = truncateFileName(group.fileName, 24);

  return (
    <button
      type="button"
      onClick={() => onSelect(group)}
      onMouseEnter={() => onHoverChange?.(group.key)}
      onMouseLeave={() => onHoverChange?.(null)}
      onFocus={() => onHoverChange?.(group.key)}
      onBlur={() => onHoverChange?.(null)}
      title={`${group.fileName} · p. ${group.page}`}
      aria-label={`View source ${group.index}: ${group.fileName}, page ${group.page} (${passageCount} ${passageCount === 1 ? "passage" : "passages"})`}
      className={cn(
        "inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1 text-xs font-medium text-foreground transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        highlighted
          ? "border-selected-border bg-selected"
          : "border-border bg-raised hover:border-selected-border hover:bg-selected",
      )}
    >
      <span className="flex h-[18px] min-w-[18px] shrink-0 items-center justify-center rounded-full bg-selected px-1 text-[11px] font-semibold text-accent">
        {group.index}
      </span>
      <span className="whitespace-nowrap">{displayName}</span>
      <span className="shrink-0 text-muted-foreground">p. {group.page}</span>
      {passageCount > 1 && (
        <span className="shrink-0 rounded-full bg-panel px-1.5 py-0.5 text-[10px] font-semibold text-muted-foreground">
          ×{passageCount}
        </span>
      )}
    </button>
  );
}
