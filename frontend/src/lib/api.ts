const BASE = (import.meta as any).env?.VITE_API_BASE || "/api";

export interface ConfidenceBreakdown {
  consistency?: number;
  verifier?: number;
  trust?: number;
  composite?: number;
  agreement_ratio?: number;
  n_samples?: number;
}

export interface Decision {
  task_id: string;
  task_type?: string;
  model_used?: string;
  tier?: string;
  escalated?: boolean;
  confidence_composite?: number;
  confidence_breakdown?: ConfidenceBreakdown;
  reason?: string;
  final_answer?: string;
}

export interface MemoryRow {
  task_id: string;
  task_type: string;
  prompt: string;
  answer: string;
  source_tier: string;
  created_s: number;
  seed: boolean;
}

export interface SessionRow {
  session: string;
  started: number;
  updated: number;
  turns: number;
  title: string;
}

export interface StatusResp {
  tiers: Record<string, { backend: string; model: string; real: boolean; enabled?: boolean }>;
  features: Record<string, boolean>;
  settings: Record<string, any>;
}

export interface Summary {
  total_decisions: number;
  escalated: number;
  escalation_rate: number;
  avg_confidence: number;
}

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${BASE}${path}`, init);
  if (!r.ok) {
    const body = await r.json().catch(() => null);
    throw new Error(body?.detail ? String(body.detail) : `${r.status} ${r.statusText}`);
  }
  return r.json();
}

export const api = {
  status: () => j<StatusResp>("/status"),
  health: () => j<{ status: string }>("/health"),
  decisions: (limit = 100) => j<Decision[]>(`/decisions?limit=${limit}`),
  explain: (id: string) => j<{ explanation: string; record: Decision }>(`/explain/${encodeURIComponent(id)}`),
  compare: (message: string) => j<CompareResult>(`/compare?message=${encodeURIComponent(message)}`),
  thresholds: () => j<Record<string, { threshold: number; learned: boolean; observations: number }>>("/thresholds"),
  study: () => j<any>("/study"),
  memory: (q = "") => j<MemoryRow[]>(`/memory?q=${encodeURIComponent(q)}&limit=300`),
  forget: (id: string) => j<{ forgot: string }>(`/memory/${encodeURIComponent(id)}`, { method: "DELETE" }),
  reset: (scope: "history" | "all") =>
    j<{ backup: string; scope: string }>("/admin/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope }),
    }),
  documents: (session: string) => j<{ file: string; chunks: number }[]>(`/documents?session=${encodeURIComponent(session)}`),
  clearDocuments: (session: string) =>
    j<{ cleared: boolean }>(`/documents?session=${encodeURIComponent(session)}`, { method: "DELETE" }),
  upload: async (file: File, session: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("session", session);
    const r = await fetch(`${BASE}/upload`, { method: "POST", body: fd });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body?.detail || `${r.status} ${r.statusText}`);
    return body as { file: string; chunks: number; characters: number };
  },
  summary: () => j<Summary>("/summary"),
  trust: () => j<Record<string, number>>("/trust"),
  metrics: () => j<Record<string, number>>("/metrics"),
  history: (limit = 100) => j<any[]>(`/history?limit=${limit}`),
  historyOne: (id: string) => j<any>(`/history/${encodeURIComponent(id)}`),
  sessions: (limit = 100) => j<SessionRow[]>(`/sessions?limit=${limit}`),
  sessionTurns: (id: string) => j<any[]>(`/sessions/${encodeURIComponent(id)}`),
  deleteSession: (id: string) => j<{ deleted: number }>(`/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  feedback: (task_id: string, positive: boolean) =>
    j("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id, positive }),
    }),
};

export interface CompareSide {
  tier: string;
  model: string;
  answer: string;
  latency_s: number;
  cost_usd: number;
  available: boolean;
}

export interface CompareResult {
  message: string;
  local: CompareSide;
  cloud: CompareSide;
}

export interface ChatEvent {
  type: string;
  [k: string]: any;
}

export type RouteMode = "auto" | "local" | "cloud";

export function streamChat(
  message: string,
  session: string | null,
  onEvent: (ev: ChatEvent) => void,
  onDone: () => void,
  onError: (e: string) => void,
  opts: { mode?: RouteMode; fresh?: boolean } = {}
): () => void {
  const qs = new URLSearchParams({ message });
  if (session) qs.set("session", session);
  if (opts.mode && opts.mode !== "auto") qs.set("mode", opts.mode);
  if (opts.fresh) qs.set("fresh", "true");
  const es = new EventSource(`${BASE}/chat/stream?${qs.toString()}`);
  let finished = false;
  const handle = (e: MessageEvent) => {
    try {
      onEvent(JSON.parse(e.data));
    } catch {
      /* ignore malformed event */
    }
  };
  for (const t of [
    "start", "context", "intent", "thought", "plan", "cache", "stage", "votes", "confidence",
    "decision", "escalate", "learn", "subtask_result", "result", "assess", "tool", "failure",
    "delta", "delta_reset", "docs", "notice",
  ]) {
    es.addEventListener(t, handle);
  }
  es.addEventListener("done", () => {
    finished = true;
    es.close();
    onDone();
  });
  es.onerror = () => {
    if (finished) return;
    finished = true;
    es.close();
    onError("lost connection to the orchestrator api - is the backend running on port 8000?");
  };
  return () => {
    finished = true;
    es.close();
  };
}
