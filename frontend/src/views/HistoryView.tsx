import { useEffect, useState } from "react";
import { WorkflowPanel } from "@/components/WorkflowPanel";
import { api, type SessionRow } from "@/lib/api";
import type { Turn } from "@/views/ChatView";

function when(ts: number) {
  try {
    return new Date(ts * 1000).toLocaleString();
  } catch {
    return "";
  }
}

export function HistoryView({ onOpen, currentSession }: {
  onOpen: (session: string, turns: Turn[]) => void;
  currentSession: string;
}) {
  const [rows, setRows] = useState<SessionRow[]>([]);
  const [sel, setSel] = useState<{ session: string; turns: any[] } | null>(null);
  const [err, setErr] = useState("");
  const [q, setQ] = useState("");

  async function load() {
    try {
      setErr("");
      setRows(await api.sessions(300));
    } catch (e: any) {
      setErr(String(e.message || e));
    }
  }
  useEffect(() => { load(); }, []);

  async function open(id: string) {
    try {
      setSel({ session: id, turns: await api.sessionTurns(id) });
    } catch {
      setSel(null);
    }
  }

  async function remove(id: string) {
    if (!window.confirm("Delete this conversation from history? This cannot be undone.")) return;
    try {
      await api.deleteSession(id);
      setSel(null);
      load();
    } catch (e: any) {
      setErr(String(e.message || e));
    }
  }

  function toTurns(turns: any[]): Turn[] {
    return turns.map((t) => ({ user: t.message, events: t.events || [], done: true }));
  }

  if (sel) {
    return (
      <div className="max-w-4xl">
        <div className="flex items-center gap-6 mb-6">
          <button onClick={() => setSel(null)} className="label text-muted hover:text-teal cursor-pointer">
            &lt; back to history
          </button>
          <button
            onClick={() => onOpen(sel.session, toTurns(sel.turns))}
            className="label text-teal hover:text-fg cursor-pointer"
          >
            continue this chat →
          </button>
          <button onClick={() => remove(sel.session)} className="label text-muted hover:text-tgroq cursor-pointer ml-auto">
            delete
          </button>
        </div>
        {sel.turns.map((t) => (
          <div key={t.id} className="mb-10">
            <div className="flex justify-end">
              <p className="text-fg rounded-2xl rounded-br-md bg-panel border border-hair px-4 py-2.5 max-w-[80%] whitespace-pre-wrap"
                 style={{ fontSize: "15px", lineHeight: 1.55 }}>
                {t.message}
              </p>
            </div>
            <div className="label mt-1 text-right">{when(t.created)}</div>
            <WorkflowPanel events={t.events || []} done={true} />
          </div>
        ))}
      </div>
    );
  }

  const shown = q.trim()
    ? rows.filter((r) => (r.title || "").toLowerCase().includes(q.trim().toLowerCase()))
    : rows;

  return (
    <div className="max-w-4xl">
      <div className="flex items-center gap-4 mb-6">
        <span className="label">{rows.length} conversations</span>
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="search..."
          className="ml-auto bg-transparent border border-faint rounded-full px-3 py-1 text-fg placeholder:text-dim focus:border-teal/70"
          style={{ fontSize: "13px" }}
        />
        <button onClick={load} className="label text-muted hover:text-teal cursor-pointer">refresh</button>
      </div>
      {shown.length === 0 && (
        <p className="label">{err ? `error: ${err}` : q ? "no matches" : "nothing yet, ask something on the chat page"}</p>
      )}
      {shown.map((r) => (
        <div key={r.session} onClick={() => open(r.session)} className="row hairline cursor-pointer group">
          <div className="flex-1 min-w-0">
            <p className="text-fg group-hover:text-teal transition-colors truncate" style={{ fontSize: "15px" }}>
              {r.title}
            </p>
            <div className="flex items-center gap-3 mt-1.5">
              <span className="label">{r.turns} message{r.turns === 1 ? "" : "s"}</span>
              <span className="label">{when(r.updated)}</span>
              {r.session === currentSession && <span className="label text-teal">current</span>}
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
