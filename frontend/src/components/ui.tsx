import * as React from "react";
import { cn } from "@/lib/utils";
import { useCountUp } from "@/lib/useCountUp";

// big stat with animated count-up; supports %, x, $ and decimals
export function Stat({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: React.ReactNode;
  sub?: string;
  accent?: boolean;
}) {
  return (
    <div>
      <div className="label">{label}</div>
      <div
        className={cn("mt-2 display leading-none", accent ? "text-teal" : "text-fg")}
        style={{ fontSize: "42px" }}
      >
        {value}
      </div>
      {sub && <div className="mt-1 font-mono text-muted" style={{ fontSize: "10px" }}>{sub}</div>}
    </div>
  );
}

// numeric stat that animates from 0
export function StatNum({
  label,
  value,
  suffix = "",
  prefix = "",
  decimals = 0,
  sub,
  accent,
}: {
  label: string;
  value: number;
  suffix?: string;
  prefix?: string;
  decimals?: number;
  sub?: string;
  accent?: boolean;
}) {
  const v = useCountUp(value);
  return <Stat label={label} value={`${prefix}${v.toFixed(decimals)}${suffix}`} sub={sub} accent={accent} />;
}

// icon-only action: labelled for screen readers, visible focus ring, 40px touch
// target on phones (32px on desktop)
export function IconButton({
  label,
  onClick,
  active,
  disabled,
  children,
  className,
}: {
  label: string;
  onClick?: () => void;
  active?: boolean;
  disabled?: boolean;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      aria-pressed={active}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "inline-flex h-10 w-10 md:h-8 md:w-8 items-center justify-center rounded-md transition-colors duration-150 cursor-pointer",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80",
        "disabled:opacity-40 disabled:cursor-not-allowed",
        active ? "text-teal bg-teal/10" : "text-muted hover:text-fg hover:bg-faint/60",
        className
      )}
    >
      {children}
    </button>
  );
}
