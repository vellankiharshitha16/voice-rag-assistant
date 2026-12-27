import { cn } from "@/lib/utils";

interface DeepSpaceBackgroundProps {
  orbActive?: boolean;
}

/**
 * Continuous 3-layer Deep Space backdrop fixed behind the entire application:
 * - Layer 1: 180deg base linear gradient (#050814 -> #070D1F in dark, #F4F6FC in light)
 * - Layer 2: 3 drifting radial glows (top-right, bottom-left, behind mic/orb; brightened on voice activity)
 * - Layer 3: Subtle SVG fractalNoise grain (opacity 0.035) preventing gradient banding
 */
export function DeepSpaceBackground({ orbActive = false }: DeepSpaceBackgroundProps) {
  return (
    <>
      {/* Layer 1: Base linear gradient behind the -z-10 slideshow */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 -z-20"
        style={{
          backgroundImage:
            "linear-gradient(180deg, var(--bg-base-start) 0%, var(--bg-base-end) 100%)",
        }}
      />

      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 overflow-hidden"
      >
        {/* Layer 2: Three drifting radial glows (transform-only animation, stopped for reduced motion) */}
      <div
        className="animate-space-drift-a absolute -right-40 -top-40 h-[600px] w-[600px] rounded-full will-change-transform"
        style={{
          backgroundImage:
            "radial-gradient(circle, var(--bg-glow-tr) 0%, transparent 70%)",
        }}
      />

      <div
        className="animate-space-drift-b absolute -bottom-36 -left-32 h-[520px] w-[520px] rounded-full will-change-transform"
        style={{
          backgroundImage:
            "radial-gradient(circle, var(--bg-glow-bl) 0%, transparent 70%)",
        }}
      />

      <div
        className={cn(
          "animate-space-drift-c absolute left-1/2 top-[calc(30%-210px)] h-[420px] w-[420px] rounded-full transition-opacity duration-500 will-change-transform md:left-[calc(50%+140px)]",
          orbActive ? "opacity-100" : "opacity-85",
        )}
        style={{
          backgroundImage: orbActive
            ? "radial-gradient(circle, var(--bg-glow-orb-active) 0%, transparent 68%)"
            : "radial-gradient(circle, var(--bg-glow-orb) 0%, transparent 68%)",
        }}
      />

      {/* Layer 3: Faint SVG noise grain to eliminate gradient banding */}
      <svg className="absolute inset-0 h-full w-full opacity-[0.035]" xmlns="http://www.w3.org/2000/svg">
        <filter id="deep-space-noise">
          <feTurbulence
            type="fractalNoise"
            baseFrequency="0.8"
            numOctaves="3"
            stitchTiles="stitch"
          />
        </filter>
        <rect width="100%" height="100%" filter="url(#deep-space-noise)" />
      </svg>
    </div>
    </>
  );
}
