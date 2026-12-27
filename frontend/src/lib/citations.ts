import type { SourceChunk } from "@/lib/types";

export interface GroupedSource {
  key: string;
  index: number;
  docId: string;
  fileName: string;
  page: number;
  passages: SourceChunk[];
  topScore: number;
}

export type TextSegment =
  | { kind: "text"; value: string }
  | { kind: "citation"; index: number; group: GroupedSource; raw: string };

/**
 * Group retrieved chunks by (docId/fileName, page) preserving first-seen order
 * so repeated chunks from the same file & page collapse into one numbered source entry.
 */
export function groupSourcesByFileAndPage(sources: SourceChunk[]): GroupedSource[] {
  const map = new Map<string, GroupedSource>();

  for (const chunk of sources) {
    const fileKey = chunk.doc_id || chunk.file_name;
    const key = `${fileKey}::${chunk.page}`;
    const existing = map.get(key);
    if (existing) {
      existing.passages.push(chunk);
      existing.topScore = Math.max(existing.topScore, chunk.score);
    } else {
      map.set(key, {
        key,
        index: map.size + 1,
        docId: chunk.doc_id,
        fileName: chunk.file_name,
        page: chunk.page,
        passages: [chunk],
        topScore: chunk.score,
      });
    }
  }

  return Array.from(map.values());
}

const INLINE_CITATION_RE = /\[([^[\]]+?),\s*(?:p\.?|page)\s*(\d+)\]/gi;

/**
 * Split assistant prose into plain text and numbered clickable citation chips.
 * Consecutive identical citations in the same spot are deduplicated cleanly.
 */
export function parseInlineCitations(
  text: string,
  groups: GroupedSource[],
): TextSegment[] {
  if (!text) {
    return [];
  }

  const findGroup = (fileName: string, page: number): GroupedSource | undefined => {
    const cleanName = fileName.trim().toLowerCase();
    return (
      groups.find(
        (g) => g.fileName.toLowerCase() === cleanName && g.page === page,
      ) ??
      groups.find(
        (g) =>
          (g.fileName.toLowerCase().includes(cleanName) ||
            cleanName.includes(g.fileName.toLowerCase())) &&
          g.page === page,
      ) ??
      groups.find((g) => g.fileName.toLowerCase() === cleanName)
    );
  };

  const segments: TextSegment[] = [];
  let lastIndex = 0;
  let lastCitationKey: string | null = null;
  const regex = new RegExp(INLINE_CITATION_RE.source, "gi");

  let match: RegExpExecArray | null;
  while ((match = regex.exec(text)) !== null) {
    const before = text.slice(lastIndex, match.index);
    if (before) {
      // Only treat as consecutive duplicate if separated purely by whitespace.
      if (before.trim().length > 0) {
        lastCitationKey = null;
      }
      segments.push({ kind: "text", value: before });
    }

    const fileName = match[1] ?? "";
    const page = Number.parseInt(match[2] ?? "1", 10);
    const group = findGroup(fileName, page);

    if (group) {
      if (lastCitationKey !== group.key) {
        segments.push({
          kind: "citation",
          index: group.index,
          group,
          raw: match[0],
        });
        lastCitationKey = group.key;
      }
    } else {
      lastCitationKey = null;
      segments.push({ kind: "text", value: match[0] });
    }

    lastIndex = match.index + match[0].length;
  }

  const tail = text.slice(lastIndex);
  if (tail) {
    segments.push({ kind: "text", value: tail });
  }

  return segments;
}
