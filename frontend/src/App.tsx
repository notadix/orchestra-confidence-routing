import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { cn, tierColor } from "@/lib/utils";
import { api, type SessionRow, type StatusResp } from "@/lib/api";
import { IconBrain, IconChart, IconLedger, IconMark, IconMenu, IconRoute, IconX } from "@/components/icons";
import { IconButton } from "@/components/ui";
import { ChatView, type Turn } from "@/views/ChatView";
import { HistoryView } from "@/views/HistoryView";
import { MemoryView } from "@/views/MemoryView";
// charts (recharts) are only needed on the analytics page: load them on demand
const AnalyticsView = lazy(() => import("@/views/AnalyticsView").then((m) => ({ default: m.AnalyticsView })));

const NAV = [
  { key: "chat", label: "chat", icon: IconRoute },
  { key: "analytics", label: "analytics", icon: IconChart },
  { key: "history", label: "chat history", icon: IconLedger },
  { key: "memory", label: "learned memory", icon: IconBrain },
];

const LS_KEY = "orchestra.chat.turns";
const LS_SESSION = "orchestra.chat.session";

function newSession(): string {
  return "s-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
}

function load<T>(key: string, fallback: () => T): T {
  try {
    const raw = localStorage.getItem(key);
    if (raw) return key === LS_SESSION ? (raw as unknown as T) : JSON.parse(raw);
  } catch {
    /* storage unavailable (private window) - start fresh */
  }
  return fallback();
}

function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
}

function StatusBar() {
  const [s, setS] = useState<StatusResp | null>(null);
  const [down, setDown] = useState(false);
  useEffect(() => {
    // poll, so the bar recovers when the api starts after the page loads
    const tick = () => api.status().then((r) => { setS(r); setDown(false); }).catch(() => setDown(true));
    tick();
    const id = setInterval(tick, 15000);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="flex items-center gap-3 md:gap-5 flex-wrap justify-end">
      {down && <span className="label" style={{ color: "#e39a78" }}>api offline</span>}
      {s &&
        Object.entries(s.tiers).map(([name, t]) => {
          const on = t.real && t.enabled !== false;
          return (
            <span key={name} className="flex items-center gap-1.5 label" title={`${t.model}${t.enabled === false ? " (not in ESCALATION_TIERS)" : ""}`}>
              <span
                className="h-2 w-2 rounded-full"
                aria-hidden="true"
                style={{ background: on ? tierColor(name) : "#6b6459", boxShadow: on ? `0 0 7px ${tierColor(name)}` : "none" }}
              />
              <span className="text-fg">{name}</span>
              <span style={{ color: on ? tierColor(name) : "#8b8377" }}>
                {t.enabled === false ? "off" : t.real ? "live" : "mock"}
              </span>
            </span>
          );
        })}
    </div>
  );
}

// live running total of what routing has saved against sending everything to the cloud
function Savings({ tick }: { tick: number }) {
  const [m, setM] = useState<{ baseline_cost_usd: number; total_cost_usd: number; cost_saving: number } | null>(null);
  useEffect(() => {
    api.metrics().then((x: any) => setM(x)).catch(() => {});
  }, [tick]);
  if (!m || !m.baseline_cost_usd) return null;
  const saved = Math.max(0, m.baseline_cost_usd - m.total_cost_usd);
  return (
    <div className="rounded-md border border-faint px-3 py-2" title="compared with sending every request to the cloud model">
      <div className="label" style={{ fontSize: "11px" }}>saved vs always-cloud</div>
      <div className="num text-teal" style={{ fontSize: "15px" }}>
        ${saved.toFixed(5)} <span className="text-muted" style={{ fontSize: "12px" }}>({Math.round(m.cost_saving * 100)}%)</span>
      </div>
    </div>
  );
}

function Sidebar({
  active, go, turnsLen, startNewChat, recent, openRecent, deleteRecent, session, tick, onClose,
}: {
  active: string;
  go: (k: string) => void;
  turnsLen: number;
  startNewChat: () => void;
  recent: SessionRow[];
  openRecent: (id: string) => void;
  deleteRecent: (id: string, title: string) => void;
  session: string;
  tick: number;
  onClose?: () => void;
}) {
  return (
    <div className="flex h-full w-full min-w-0 flex-col px-6 py-7">
      <div className="flex items-center gap-3">
        <IconMark size={22} className="text-teal" />
        <div className="leading-tight flex-1">
          <div className="display text-fg" style={{ fontSize: "20px" }}>Orchestra</div>
          <div className="label" style={{ fontSize: "11px" }}>confidence routing</div>
        </div>
        {onClose && <IconButton label="close menu" onClick={onClose}><IconX size={18} /></IconButton>}
      </div>

      <nav className="mt-10 flex flex-col gap-1" aria-label="main">
        {NAV.map((n) => {
          const Icon = n.icon;
          const on = active === n.key;
          return (
            <button
              key={n.key}
              onClick={() => go(n.key)}
              aria-current={on ? "page" : undefined}
              className={cn(
                "group flex items-center gap-3 py-2.5 text-left transition-colors cursor-pointer rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80",
                on ? "text-fg" : "text-muted hover:text-fg"
              )}
            >
              <span className="h-4 w-px transition-colors" style={{ background: on ? "#5fb0a1" : "transparent" }} />
              <Icon size={18} className={on ? "text-teal" : "text-muted group-hover:text-fg"} />
              <span className="label" style={{ color: "inherit", fontSize: "13px" }}>{n.label}</span>
            </button>
          );
        })}
      </nav>

      {(active !== "chat" || turnsLen > 0) && (
        <button
          onClick={startNewChat}
          title="new chat (ctrl + k)"
          className="mt-6 label text-muted hover:text-teal transition-colors text-left cursor-pointer rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
          style={{ fontSize: "13px" }}
        >
          + new chat
        </button>
      )}

      {recent.length > 0 && (
        <div className="mt-8 min-h-0 flex-1 overflow-auto scroll-thin -mr-2 pr-2">
          <div className="label mb-2" style={{ fontSize: "11px" }}>recent</div>
          <ul className="space-y-0.5">
            {recent.slice(0, 12).map((r) => (
              <li key={r.session} className="group relative">
                <button
                  onClick={() => openRecent(r.session)}
                  title={r.title}
                  className={cn(
                    "w-full truncate text-left rounded pl-2 pr-8 py-1.5 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80",
                    r.session === session ? "bg-faint/70 text-fg" : "text-muted hover:text-fg hover:bg-faint/40"
                  )}
                  style={{ fontSize: "13px" }}
                >
                  {r.title}
                </button>
                <button
                  onClick={(e) => { e.stopPropagation(); deleteRecent(r.session, r.title); }}
                  aria-label={`delete chat: ${r.title}`}
                  title="delete this chat"
                  className="absolute right-1 top-1/2 -translate-y-1/2 p-1 rounded text-muted opacity-0 group-hover:opacity-100 focus-visible:opacity-100 hover:text-tgroq transition-opacity cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
                >
                  <IconX size={14} />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="mt-auto pt-6 space-y-4">
        <Savings tick={tick} />
        <div className="label" style={{ fontSize: "11px" }}>
          Aditya Roy
          <br />
          Snigda Chandanala
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const initial = typeof window !== "undefined" && window.location.hash ? window.location.hash.replace("#", "") : "chat";
  const [active, setActive] = useState(NAV.some((n) => n.key === initial) ? initial : "chat");
  const [turns, setTurns] = useState<Turn[]>(() => load<Turn[]>(LS_KEY, () => []));
  const [session, setSession] = useState<string>(() => load<string>(LS_SESSION, newSession));
  const [recent, setRecent] = useState<SessionRow[]>([]);
  const [menuOpen, setMenuOpen] = useState(false);
  const [tick, setTick] = useState(0);        // bumps after every answer: refresh sidebar data
  const current = NAV.find((n) => n.key === active)!;

  useEffect(() => { document.title = "Orchestra"; }, [active]);
  useEffect(() => { save(LS_SESSION, session); }, [session]);
  useEffect(() => { save(LS_KEY, JSON.stringify(turns.slice(-40))); }, [turns]);
  useEffect(() => { api.sessions(30).then(setRecent).catch(() => {}); }, [tick]);

  const go = (k: string) => { setActive(k); setMenuOpen(false); };

  const startNewChat = useCallback(() => {
    setTurns([]);
    setSession(newSession());
    setActive("chat");
    setMenuOpen(false);
  }, []);

  function openConversation(id: string, loaded: Turn[]) {
    setTurns(loaded);
    setSession(id);
    setActive("chat");
    setMenuOpen(false);
  }

  function openRecent(id: string) {
    api.sessionTurns(id)
      .then((ts) => openConversation(id, ts.map((t) => ({ user: t.message, events: t.events || [], done: true }))))
      .catch(() => {});
  }

  function deleteRecent(id: string, title: string) {
    if (!window.confirm(`Delete this chat?

${title}`)) return;
    api.deleteSession(id)
      .then(() => {
        setRecent((rs) => rs.filter((r) => r.session !== id));
        if (id === session) startNewChat();
        setTick((t) => t + 1);
      })
      .catch(() => {});
  }

  // ctrl/cmd + k: new chat
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); startNewChat(); }
      if (e.key === "Escape") setMenuOpen(false);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [startNewChat]);

  const sidebarProps = {
    active, go, turnsLen: turns.length, startNewChat, recent, openRecent, deleteRecent, session, tick,
  };

  return (
    <div className="flex h-full">
      {/* desktop sidebar */}
      <aside className="hidden md:flex w-64 shrink-0 border-r border-hair print:hidden">
        <Sidebar {...sidebarProps} />
      </aside>

      {/* mobile drawer */}
      {menuOpen && (
        <div className="md:hidden fixed inset-0 z-40 print:hidden" role="dialog" aria-modal="true" aria-label="menu">
          <div className="absolute inset-0 bg-black/60" onClick={() => setMenuOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 max-w-[85%] bg-bg border-r border-hair animate-fadein">
            <Sidebar {...sidebarProps} onClose={() => setMenuOpen(false)} />
          </aside>
        </div>
      )}

      <div className="flex-1 flex flex-col min-w-0">
        <header className="flex items-center justify-between gap-3 px-4 md:px-12 pt-4 md:pt-8 pb-3 md:pb-4 print:hidden">
          <div className="flex items-center gap-2 min-w-0">
            <span className="md:hidden">
              <IconButton label="open menu" onClick={() => setMenuOpen(true)}><IconMenu size={20} /></IconButton>
            </span>
            <h1 className="display text-fg truncate text-[22px] md:text-[30px]">
              {active === "chat" ? <span className="md:hidden">Orchestra</span> : current.label}
            </h1>
          </div>
          <StatusBar />
        </header>
        {/* chat stays mounted so a streaming answer survives switching tabs */}
        <main className={"flex-1 min-h-0 px-4 md:px-12 pb-4 md:pb-8 " + (active === "chat" ? "" : "hidden")}>
          <ChatView turns={turns} setTurns={setTurns} session={session} onTurnDone={() => setTick((t) => t + 1)} />
        </main>
        {active !== "chat" && (
          <main className="flex-1 overflow-auto scroll-thin px-4 md:px-12 pb-16">
            {active === "analytics"
              ? <Suspense fallback={<p className="label">loading analytics…</p>}><AnalyticsView /></Suspense>
              : active === "memory" ? <MemoryView />
              : <HistoryView onOpen={openConversation} currentSession={session} />}
          </main>
        )}
      </div>
    </div>
  );
}
