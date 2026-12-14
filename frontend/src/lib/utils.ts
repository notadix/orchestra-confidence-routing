import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const TEAL = "#5a9b8f";

// functional tier colors (visible, warm)
export const TIER_COLOR: Record<string, string> = {
  local: "#5fb0a1",
  groq: "#e0a458",
  mock: "#6b6459",
};

export function tierColor(tier?: string) {
  if (!tier) return "#6b6459";
  const key = tier.includes("local") ? "local" : tier;
  return TIER_COLOR[key] || "#6b6459";
}

export function pct(x?: number) {
  return x == null ? "-" : `${(x * 100).toFixed(1)}%`;
}
