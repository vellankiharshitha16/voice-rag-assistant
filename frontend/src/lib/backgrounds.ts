import type { BackgroundIntensity } from "@/lib/types";

export interface BackgroundImageItem {
  id: string;
  src: string;
  label: string;
}

/** Local WebP background themes rotated by BackgroundSlideshow. */
export const BACKGROUND_IMAGES: readonly BackgroundImageItem[] = [
  {
    id: "sound-waves",
    src: "/backgrounds/bg1.webp",
    label: "Soft abstract sound waves",
  },
  {
    id: "library-books",
    src: "/backgrounds/bg2.webp",
    label: "Softly lit books",
  },
  {
    id: "neural-mesh",
    src: "/backgrounds/bg3.webp",
    label: "Abstract neural network visualization",
  },
  {
    id: "studio-mic",
    src: "/backgrounds/bg4.webp",
    label: "Out-of-focus studio microphone",
  },
  {
    id: "pastel-mesh",
    src: "/backgrounds/bg5.webp",
    label: "Soft pastel gradient mesh",
  },
  {
    id: "network-nodes",
    src: "/backgrounds/bg6.webp",
    label: "Glowing dark blue wave particles",
  },
  {
    id: "study-desk",
    src: "/backgrounds/bg7.webp",
    label: "Tidy morning study desk",
  },
];

export const BACKGROUND_SLIDESHOW_INTERVAL_MS = 12000;
export const BACKGROUND_CROSSFADE_MS = 1800;

/**
 * Scales the theme's baseline image opacity (0.14 light / 0.10 dark at "low")
 * while keeping text contrast safe in both themes.
 */
export const BACKGROUND_INTENSITY_MULTIPLIER: Record<BackgroundIntensity, number> = {
  low: 1,
  medium: 1.5,
  high: 2,
};
