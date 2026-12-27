import { cn } from "@/lib/utils";

interface WaveformProps {
  levels: number[];
  active?: boolean;
  className?: string;
}

/** Smooth vertical microphone waveform bars modeled after Reference 7. */
export function Waveform({ levels, active = false, className }: WaveformProps) {
  return (
    <div
      aria-hidden="true"
      className={cn(
        "flex h-9 min-w-0 flex-1 items-center justify-center gap-[2px] overflow-hidden sm:gap-[3px]",
        className,
      )}
    >
      {levels.map((level, idx) => {
        const heightPct = active ? Math.max(14, Math.min(100, Math.round(level * 100))) : 16;
        return (
          <span
            key={idx}
            className="w-[2px] shrink-0 rounded-full bg-primary transition-[height] duration-75 sm:w-[3px]"
            style={{ height: `${heightPct}%` }}
          />
        );
      })}
    </div>
  );
}

export function formatDurationClock(durationMs: number): string {
  const totalSec = Math.max(0, Math.floor(durationMs / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}
