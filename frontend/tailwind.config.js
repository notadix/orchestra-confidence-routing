/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#0a0806",
        panel: "#12100c",
        fg: "#f0ece5",
        muted: "#a79f94",        // brightened for contrast
        dim: "#8b8377",          // secondary muted, still readable
        faint: "#3d372f",       // borders: brightened for visibility
        hair: "#2a251f",
        teal: "#5fb0a1",         // slightly brighter accent
        tealdim: "#3f6b63",
        // functional tier colors (visible, warm)
        tlocal: "#5fb0a1",
        tgroq: "#e0a458",
      },
      fontFamily: {
        // one family for headline + body (Fraunces), mono for labels
        display: ["Fraunces", "Georgia", "serif"],
        sans: ["Fraunces", "Georgia", "serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      letterSpacing: {
        label: "0.06em",
      },
      keyframes: {
        blink: { "0%,49%": { opacity: "1" }, "50%,100%": { opacity: "0" } },
        fadein: { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "translateY(0)" } },
      },
      animation: {
        blink: "blink 1.1s step-end infinite",
        fadein: "fadein 300ms ease-out",
      },
    },
  },
  plugins: [],
};
