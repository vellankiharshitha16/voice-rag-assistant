import { useLayoutEffect } from "react";
import { useAppStore } from "@/store/useAppStore";

/**
 * Synchronously applies the active theme class ("dark" vs light) to <html> before
 * paint/effects so canvas components (VoiceOrb) read up-to-date CSS variables.
 */
export function useApplyTheme(): void {
  const theme = useAppStore((s) => s.theme);

  useLayoutEffect(() => {
    const root = document.documentElement;
    const media = window.matchMedia("(prefers-color-scheme: dark)");

    const apply = () => {
      const isDark = theme === "dark" || (theme === "system" && media.matches);
      root.classList.toggle("dark", isDark);
    };

    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [theme]);
}
