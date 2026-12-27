import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Urbanist", "system-ui", "-apple-system", "BlinkMacSystemFont", "sans-serif"],
      },
      borderRadius: {
        panel: "24px",
        control: "14px",
      },
      colors: {
        foreground: "var(--text-primary)",
        muted: {
          DEFAULT: "var(--raised-bg)",
          foreground: "var(--text-muted)",
        },
        sidebar: "var(--sidebar-bg)",
        header: "var(--header-scrolled-bg)",
        panel: "var(--panel-bg)",
        raised: "var(--raised-bg)",
        input: "var(--input-bg)",
        border: "var(--border-subtle)",
        "border-strong": "var(--border-strong)",
        primary: {
          DEFAULT: "var(--btn-primary)",
          hover: "var(--btn-primary-hover)",
          foreground: "var(--btn-primary-fg)",
        },
        accent: "var(--link-accent)",
        ring: "var(--link-accent)",
        selected: {
          DEFAULT: "var(--selected-fill)",
          border: "var(--selected-border)",
        },
        "user-bubble": {
          from: "var(--user-bubble-from)",
          to: "var(--user-bubble-to)",
          foreground: "var(--user-bubble-fg)",
        },
        upload: {
          from: "var(--upload-from)",
          to: "var(--upload-to)",
          foreground: "var(--upload-fg)",
        },
        success: {
          DEFAULT: "var(--status-success)",
          bg: "var(--status-success-bg)",
        },
        warning: {
          DEFAULT: "var(--status-warning)",
          bg: "var(--status-warning-bg)",
        },
        danger: {
          DEFAULT: "var(--status-error)",
          bg: "var(--status-error-bg)",
        },
        scrim: "var(--scrim-bg)",
      },
      boxShadow: {
        selected: "var(--selected-glow)",
        composer: "var(--composer-glow)",
      },
    },
  },
  plugins: [],
};

export default config;
