import { useEffect, useRef, useState } from "react";
import { AlertCircle, Mic } from "lucide-react";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/useAppStore";

export type OrbState =
  | "idle"
  | "listening"
  | "transcribing"
  | "thinking"
  | "speaking"
  | "error";

interface VoiceOrbProps {
  state: OrbState;
  level?: number;
  size?: "hero" | "avatar";
  label?: string;
  errorHint?: string | null;
  onClick?: () => void;
  onRetry?: () => void;
  className?: string;
}

const DEFAULT_LABELS: Record<OrbState, string> = {
  idle: "Ready to listen",
  listening: "Listening...",
  transcribing: "Transcribing...",
  thinking: "Thinking...",
  speaking: "Speaking...",
  error: "Action needed",
};

interface OrbPalette {
  baseInner: string;
  baseMid: string;
  baseEdge: string;
  idleRibbon1: string;
  idleRibbon2: string;
  specular: string;
  rim: string;
  rimSpeaking: string;
  listenRing: string;
  listenGlow: string;
  errorRim: string;
  errorInner: string;
  glowAura: string;
  speak1: string;
  speak2: string;
  speak3: string;
  speak4: string;
}

function readOrbPalette(): OrbPalette {
  const styles = getComputedStyle(document.documentElement);
  const v = (name: string) => styles.getPropertyValue(name).trim();
  return {
    baseInner: v("--orb-base-inner"),
    baseMid: v("--orb-base-mid"),
    baseEdge: v("--orb-base-edge"),
    idleRibbon1: v("--orb-idle-ribbon-1"),
    idleRibbon2: v("--orb-idle-ribbon-2"),
    specular: v("--orb-specular"),
    rim: v("--orb-rim"),
    rimSpeaking: v("--orb-rim-speaking"),
    listenRing: v("--orb-listen-ring"),
    listenGlow: v("--orb-listen-glow"),
    errorRim: v("--orb-error-rim"),
    errorInner: v("--orb-error-inner"),
    glowAura: v("--bg-glow-orb-active"),
    speak1: v("--orb-speak-1"),
    speak2: v("--orb-speak-2"),
    speak3: v("--orb-speak-3"),
    speak4: v("--orb-speak-4"),
  };
}

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() =>
    typeof window !== "undefined"
      ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
      : false,
  );

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setReduced(media.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);

  return reduced;
}

/**
 * Showpiece VoiceOrb rendered with 2D Canvas reading CSS custom properties
 * (zero hard-coded colors, smooth on CPU-only laptops, reduced-motion safe).
 */
export function VoiceOrb({
  state,
  level = 0,
  size = "hero",
  label,
  errorHint,
  onClick,
  onRetry,
  className,
}: VoiceOrbProps) {
  const theme = useAppStore((s) => s.theme);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef(state);
  const levelRef = useRef(level);
  const smoothLevelRef = useRef(0);
  const reducedMotion = useReducedMotion();

  stateRef.current = state;
  levelRef.current = level;

  const isHero = size === "hero";
  const pxSize = isHero ? 176 : 28;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    let palette = readOrbPalette();
    const observer = new MutationObserver(() => {
      palette = readOrbPalette();
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = pxSize * dpr;
    canvas.height = pxSize * dpr;

    let rafId = 0;
    const startTime = performance.now();

    const drawFrame = (now: number) => {
      const elapsed = reducedMotion ? 0 : (now - startTime) / 1000;
      const curState = stateRef.current;
      const targetLevel = curState === "listening" || curState === "speaking" ? levelRef.current : 0;
      smoothLevelRef.current += (targetLevel - smoothLevelRef.current) * 0.22;
      const lvl = reducedMotion ? 0 : smoothLevelRef.current;

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, pxSize, pxSize);

      const cx = pxSize / 2;
      const cy = pxSize / 2;
      const r = pxSize * 0.39;

      const isActiveAura =
        curState === "speaking" ||
        curState === "listening" ||
        curState === "thinking" ||
        curState === "transcribing";

      if (curState !== "error") {
        ctx.save();
        ctx.globalAlpha = isActiveAura ? 1 : 0.55;
        const auraR = r * (isActiveAura ? 1.28 + lvl * 0.22 : 1.22);
        const aura = ctx.createRadialGradient(cx, cy, r * 0.55, cx, cy, auraR);
        aura.addColorStop(0, palette.glowAura);
        aura.addColorStop(1, "transparent");
        ctx.fillStyle = aura;
        ctx.beginPath();
        ctx.arc(cx, cy, auraR, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.clip();

      const base = ctx.createRadialGradient(
        cx - r * 0.28,
        cy - r * 0.28,
        r * 0.1,
        cx,
        cy,
        r,
      );
      base.addColorStop(0, palette.baseInner);
      base.addColorStop(0.65, palette.baseMid);
      base.addColorStop(1, palette.baseEdge);
      ctx.fillStyle = base;
      ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

      if (curState === "speaking") {
        const blobs = [
          { rgb: palette.speak1, speed: 1.15, offset: 0.0, scale: 0.78 },
          { rgb: palette.speak2, speed: -0.9, offset: 2.1, scale: 0.72 },
          { rgb: palette.speak3, speed: 1.4, offset: 4.0, scale: 0.62 },
          { rgb: palette.speak4, speed: -1.25, offset: 5.2, scale: 0.65 },
        ];
        ctx.globalCompositeOperation = "screen";
        for (const b of blobs) {
          const angle = elapsed * b.speed + b.offset;
          const dist = r * (0.26 + lvl * 0.16);
          const bx = cx + Math.cos(angle) * dist;
          const by = cy + Math.sin(angle * 1.15) * dist;
          const br = r * (b.scale + lvl * 0.22);
          const grad = ctx.createRadialGradient(bx, by, 0, bx, by, br);
          grad.addColorStop(0, `rgba(${b.rgb}, ${0.72 + lvl * 0.22})`);
          grad.addColorStop(0.55, `rgba(${b.rgb}, 0.28)`);
          grad.addColorStop(1, `rgba(${b.rgb}, 0)`);
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(bx, by, br, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalCompositeOperation = "source-over";
      } else if (curState === "thinking" || curState === "transcribing") {
        ctx.globalCompositeOperation = "screen";
        const swirlColors = [palette.speak1, palette.speak2, palette.speak4];
        for (let i = 0; i < 3; i += 1) {
          const angle = elapsed * 0.85 + (i * Math.PI * 2) / 3;
          const bx = cx + Math.cos(angle) * r * 0.34;
          const by = cy + Math.sin(angle) * r * 0.34;
          const grad = ctx.createRadialGradient(bx, by, 0, bx, by, r * 0.72);
          const rgb = swirlColors[i];
          grad.addColorStop(0, `rgba(${rgb}, 0.56)`);
          grad.addColorStop(1, `rgba(${rgb}, 0)`);
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(bx, by, r * 0.72, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalCompositeOperation = "source-over";
      } else if (curState === "listening") {
        const inner = ctx.createRadialGradient(cx, cy, r * 0.1, cx, cy, r);
        inner.addColorStop(0, `rgba(${palette.speak1}, ${0.18 + lvl * 0.24})`);
        inner.addColorStop(1, `rgba(${palette.speak4}, 0.05)`);
        ctx.fillStyle = inner;
        ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
      } else if (curState === "error") {
        const errGrad = ctx.createRadialGradient(cx, cy, r * 0.2, cx, cy, r);
        errGrad.addColorStop(0, palette.errorInner);
        errGrad.addColorStop(1, "transparent");
        ctx.fillStyle = errGrad;
        ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
      } else {
        const ribbonAngle = elapsed * 0.28;
        ctx.strokeStyle = palette.idleRibbon1;
        ctx.lineWidth = isHero ? 1.5 : 0.9;
        ctx.beginPath();
        ctx.ellipse(cx, cy, r * 0.88, r * 0.36, ribbonAngle + 0.45, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeStyle = palette.idleRibbon2;
        ctx.beginPath();
        ctx.ellipse(cx, cy, r * 0.72, r * 0.44, -ribbonAngle - 0.55, 0, Math.PI * 2);
        ctx.stroke();

        // Soft crescent highlight along lower-left rim
        ctx.strokeStyle = palette.specular;
        ctx.lineWidth = 2;
        ctx.shadowColor = palette.rim;
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.97, 0.55 * Math.PI, 1.25 * Math.PI);
        ctx.stroke();
        ctx.shadowBlur = 0;
      }

      const spec = ctx.createLinearGradient(cx - r, cy - r, cx + r * 0.5, cy + r * 0.5);
      spec.addColorStop(0, palette.specular);
      spec.addColorStop(0.35, "transparent");
      ctx.fillStyle = spec;
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.94, 0, Math.PI * 2);
      ctx.fill();

      // Secondary lower-right specular highlight & thin inner rim for glass depth
      ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
      ctx.lineWidth = isHero ? 1.75 : 1;
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.9, 0.08 * Math.PI, 0.42 * Math.PI);
      ctx.stroke();

      ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
      ctx.lineWidth = isHero ? 1 : 0.75;
      ctx.beginPath();
      ctx.arc(cx, cy, r * 0.92, 0, Math.PI * 2);
      ctx.stroke();

      ctx.restore();

      if (curState === "listening") {
        const ringRadius = r * (1.06 + lvl * 0.11);
        ctx.strokeStyle = palette.listenRing;
        ctx.lineWidth = isHero ? 3 + lvl * 2.5 : 1.5;
        ctx.shadowColor = palette.listenGlow;
        ctx.shadowBlur = isHero ? 14 + lvl * 12 : 6;
        ctx.beginPath();
        ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.shadowBlur = 0;
      } else if (curState === "error") {
        ctx.strokeStyle = palette.errorRim;
        ctx.lineWidth = isHero ? 2 : 1.25;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.strokeStyle = curState === "speaking" ? palette.rimSpeaking : palette.rim;
        ctx.lineWidth = isHero ? 1.5 : 1;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.restore();

      if (!reducedMotion && curState !== "error") {
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    rafId = requestAnimationFrame(drawFrame);
    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
    };
  }, [isHero, pxSize, reducedMotion, state, theme]);

  if (!isHero) {
    return (
      <div
        className={cn("relative inline-flex shrink-0 items-center justify-center", className)}
        style={{ width: pxSize, height: pxSize }}
        aria-hidden="true"
      >
        <canvas ref={canvasRef} style={{ width: pxSize, height: pxSize }} />
      </div>
    );
  }

  const displayLabel = label ?? DEFAULT_LABELS[state];

  return (
    <div className={cn("flex flex-col items-center gap-3", className)}>
      <div className="relative flex items-center justify-center">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute left-1/2 top-1/2 h-[260px] w-[260px] -translate-x-1/2 -translate-y-1/2 rounded-full opacity-0 blur-2xl dark:opacity-100"
          style={{ backgroundImage: "var(--orb-backdrop-glow, none)" }}
        />

        <button
          type="button"
          onClick={onClick}
          disabled={!onClick}
          aria-label={
            state === "listening"
              ? "Stop recording"
              : state === "speaking" || state === "thinking"
                ? "Stop assistant"
                : "Start voice input"
          }
          className={cn(
            "group relative flex items-center justify-center rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
            onClick ? "cursor-pointer" : "cursor-default",
          )}
          style={{ width: pxSize, height: pxSize }}
        >
          <canvas
            ref={canvasRef}
            style={{
              width: pxSize,
              height: pxSize,
              filter: "var(--orb-hero-shadow, none)",
            }}
          />
          {state === "listening" && (
            <Mic
              className="pointer-events-none absolute h-8 w-8 text-primary-foreground"
              aria-hidden="true"
            />
          )}
          {state === "error" && (
            <AlertCircle
              className="pointer-events-none absolute h-8 w-8 text-danger"
              aria-hidden="true"
            />
          )}
        </button>
      </div>

      <div className="space-y-2 text-center">
        <p
          className={cn(
            "text-sm font-medium tracking-wide",
            state === "error" ? "text-danger" : "text-muted-foreground",
          )}
        >
          {displayLabel}
        </p>
        {state === "error" && errorHint && (
          <div className="mx-auto flex max-w-sm flex-col items-center gap-2 rounded-control border border-danger bg-danger-bg px-4 py-2.5 text-xs text-foreground">
            <p>{errorHint}</p>
            {onRetry && (
              <button
                type="button"
                onClick={onRetry}
                className="rounded-control border border-selected-border bg-selected px-3 py-1 text-xs font-semibold text-foreground shadow-selected hover:bg-primary hover:text-primary-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                Retry
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
