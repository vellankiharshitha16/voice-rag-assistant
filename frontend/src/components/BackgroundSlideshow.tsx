import { useEffect, useRef, useState } from "react";
import {
  BACKGROUND_CROSSFADE_MS,
  BACKGROUND_IMAGES,
  BACKGROUND_INTENSITY_MULTIPLIER,
  BACKGROUND_SLIDESHOW_INTERVAL_MS,
} from "@/lib/backgrounds";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/useAppStore";

interface SlideSlot {
  index: number;
  gen: number;
}

function preloadImage(src: string): Promise<boolean> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(true);
    img.onerror = () => resolve(false);
    img.src = src;
  });
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() =>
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
 * Calm, low-contrast rotating background layer mounted fixed behind app content.
 * Preloads the next local WebP image before crossfading, pauses when tab is hidden,
 * falls back to theme base gradient on error, and respects prefers-reduced-motion.
 */
export function BackgroundSlideshow() {
  const animatedBackground = useAppStore((s) => s.settings.animatedBackground);
  const backgroundIntensity = useAppStore((s) => s.settings.backgroundIntensity);
  const prefersReducedMotion = usePrefersReducedMotion();

  const [isTabHidden, setIsTabHidden] = useState<boolean>(() =>
    typeof document !== "undefined" ? document.hidden : false,
  );
  const [activeSlot, setActiveSlot] = useState<SlideSlot>({ index: 0, gen: 0 });
  const [outgoingSlot, setOutgoingSlot] = useState<SlideSlot | null>(null);
  const [incomingVisible, setIncomingVisible] = useState<boolean>(true);
  const [allFailed, setAllFailed] = useState<boolean>(false);
  const failedIndicesRef = useRef<Set<number>>(new Set());

  useEffect(() => {
    const handleVisibility = () => {
      setIsTabHidden(document.hidden);
    };
    document.addEventListener("visibilitychange", handleVisibility);
    return () => document.removeEventListener("visibilitychange", handleVisibility);
  }, []);

  const shouldAnimate = animatedBackground && !prefersReducedMotion && !allFailed;

  useEffect(() => {
    if (!shouldAnimate || isTabHidden || BACKGROUND_IMAGES.length <= 1) {
      return;
    }

    let cancelled = false;
    let fadeCleanupTimer: number | null = null;
    let rafId: number | null = null;

    const advanceTimer = window.setTimeout(async () => {
      let nextIdx = -1;
      for (let offset = 1; offset <= BACKGROUND_IMAGES.length; offset++) {
        const candidate = (activeSlot.index + offset) % BACKGROUND_IMAGES.length;
        if (!failedIndicesRef.current.has(candidate)) {
          nextIdx = candidate;
          break;
        }
      }

      if (nextIdx === -1) {
        if (!cancelled) setAllFailed(true);
        return;
      }

      let loaded = await preloadImage(BACKGROUND_IMAGES[nextIdx].src);
      if (!loaded) {
        failedIndicesRef.current.add(nextIdx);
        // Try finding another valid image before falling back cleanly
        let foundBackup = -1;
        for (let offset = 1; offset <= BACKGROUND_IMAGES.length; offset++) {
          const candidate = (nextIdx + offset) % BACKGROUND_IMAGES.length;
          if (!failedIndicesRef.current.has(candidate)) {
            const ok = await preloadImage(BACKGROUND_IMAGES[candidate].src);
            if (ok) {
              foundBackup = candidate;
              loaded = true;
              break;
            }
            failedIndicesRef.current.add(candidate);
          }
        }
        if (!loaded || foundBackup === -1) {
          if (!cancelled && failedIndicesRef.current.size >= BACKGROUND_IMAGES.length) {
            setAllFailed(true);
          }
          return;
        }
        nextIdx = foundBackup;
      }

      if (cancelled || document.hidden) return;

      setOutgoingSlot(activeSlot);
      setIncomingVisible(false);
      setActiveSlot({ index: nextIdx, gen: activeSlot.gen + 1 });

      rafId = window.requestAnimationFrame(() => {
        if (!cancelled) setIncomingVisible(true);
      });

      fadeCleanupTimer = window.setTimeout(() => {
        if (!cancelled) setOutgoingSlot(null);
      }, BACKGROUND_CROSSFADE_MS + 50);
    }, BACKGROUND_SLIDESHOW_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearTimeout(advanceTimer);
      if (fadeCleanupTimer !== null) window.clearTimeout(fadeCleanupTimer);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [activeSlot, isTabHidden, shouldAnimate]);

  const handleImageError = (failedIndex: number) => {
    failedIndicesRef.current.add(failedIndex);
    if (failedIndicesRef.current.size >= BACKGROUND_IMAGES.length) {
      setAllFailed(true);
    }
  };

  const multiplier = BACKGROUND_INTENSITY_MULTIPLIER[backgroundIntensity] ?? 1;
  const targetOpacity = `calc(var(--bg-image-opacity) * ${multiplier})`;
  const slidesToRender = [
    !prefersReducedMotion ? outgoingSlot : null,
    activeSlot,
  ].filter(
    (slot): slot is SlideSlot =>
      slot !== null &&
      Boolean(BACKGROUND_IMAGES[slot.index]) &&
      !failedIndicesRef.current.has(slot.index),
  );

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden"
    >
      {/* Fallback theme gradient when images are disabled, loading, or unavailable */}
      <div
        className="absolute inset-0"
        style={{
          backgroundImage:
            "linear-gradient(180deg, var(--bg-base-start) 0%, var(--bg-base-end) 100%)",
        }}
      />

      {animatedBackground && !allFailed && (
        <>
          {slidesToRender.map((slot) => {
            const item = BACKGROUND_IMAGES[slot.index];
            const isActive = slot.gen === activeSlot.gen;
            const visible = isActive ? incomingVisible : false;
            return (
              <div
                key={`bg-${slot.index}-${slot.gen}`}
                className="absolute inset-0 will-change-[opacity]"
                style={{
                  opacity: visible ? targetOpacity : 0,
                  transition: prefersReducedMotion
                    ? "none"
                    : `opacity ${BACKGROUND_CROSSFADE_MS}ms ease-in-out`,
                }}
              >
                <img
                  src={item.src}
                  alt=""
                  loading="lazy"
                  decoding="async"
                  onError={() => handleImageError(slot.index)}
                  className={cn(
                    "h-full w-full object-cover will-change-transform",
                    !prefersReducedMotion && "animate-bg-zoom",
                  )}
                  style={{
                    filter: "saturate(0.6) blur(2px)",
                    animationPlayState: isTabHidden ? "paused" : "running",
                  }}
                />
              </div>
            );
          })}

          {/* Theme-colored gradient vignette overlay keeping the center clean and readable */}
          <div
            className="absolute inset-0"
            style={{ backgroundImage: "var(--bg-slideshow-vignette)" }}
          />
        </>
      )}
    </div>
  );
}
