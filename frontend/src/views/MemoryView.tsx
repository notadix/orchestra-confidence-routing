import { useEffect, useState } from "react";
import { api, type MemoryRow } from "@/lib/api";
import { IconButton } from "@/components/ui";
import { IconX } from "@/components/icons";
import { Markdown } from "@/components/Markdown";

// What the system has learned: verified answers it will reuse locally for $0,
// plus demo data management (every reset takes a backup first).
export function MemoryView() {
  const [rows, setRows] = useState<MemoryRow[]>([]);
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [showSeeds, setShowSeeds] = useState(false);

  async function load(query = q) {
    try {
      setRows(await api.memory(query));
    } catch (e: any) {
      setNote(`could not load memory: ${e.message}`);
    }
  }
  useEffect(() => {
    const t = setTimeout(() => load(q), 250);     // debounce search
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q]);

  async function forget(id: string) {
    try {
      await api.forget(id);
      setRows((r) => r.filter((x) => x.task_id !== id));
      setNote("forgotten - that question will be answered fresh next time");
    } catch (e: any) {
      setNote(`could not forget: ${e.message}`);
    }
  }

  async function reset(scope: "history" | "all") {
    const msg = scope === "history"
      ? "Clear all conversations from history? A backup zip is saved first."
      : "Reset EVERYTHING the system has learned (memory, trust, learned gates, audit log, metrics) and all conversations? A backup zip is saved first.";
    if (!window.confirm(msg)) return;
    try {
      const r = await api.reset(scope);
      setNote(`reset done - backup saved to ${r.backup}. reload the page to refresh the sidebar.`);
      load();
    } catch (e: any) {
      setNote(`reset failed: ${e.message}`);
    }
  }

  const learned = rows.filter((r) => !r.seed);
  const seeds = rows.filter((r) => r.seed);
  const shown = showSeeds ? rows : learned;

  return (
    <div className="max-w-4xl">
      <p className="text-muted max-w-3xl mb-6" style={{ fontSize: "14px", lineHeight: 1.6 }}>
        answers the cloud model gave that checked out are stored here and reused locally, for free, when the same
        question comes back. {learned.length} learned from use, {seeds.length} starter examples.
        a thumbs-down on an answer, or the × here, removes it.
      </p>
      <div className="flex items-center gap-4 mb-4 flex-wrap">
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="search learned answers…"
          aria-label="search learned answers"
          className="flex-1 min-w-[200px] bg-transparent border border-faint rounded-full px-4 py-2 text-fg placeholder:text-dim focus:border-teal/70"
          style={{ fontSize: "14px" }}
        />
        <label className="label flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={showSeeds} onChange={(e) => setShowSeeds(e.target.checked)} />
          show starter examples
        </label>
      </div>
      {note && <p className="label text-teal mb-4" role="status">{note}</p>}
      {shown.length === 0 && <p className="label">nothing learned yet - ask questions that need the cloud model.</p>}
      <ul>
        {shown.map((r) => (
          <li key={r.task_id} className="hairline py-3">
            <div className="flex items-start gap-3">
              <button
                onClick={() => setOpen(open === r.task_id ? null : r.task_id)}
                aria-expanded={open === r.task_id}
                className="flex-1 min-w-0 text-left cursor-pointer rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
              >
                <p className="text-fg" style={{ fontSize: "15px" }}>{r.prompt}</p>
                <p className="label mt-1">
                  {r.seed ? "starter" : `learned from ${r.source_tier}`} · {r.task_type}
                  {r.created_s > 1e9 && ` · ${new Date(r.created_s * 1000).toLocaleString()}`}
                </p>
              </button>
              <IconButton label="forget this answer" onClick={() => forget(r.task_id)}><IconX size={16} /></IconButton>
            </div>
            {open === r.task_id && (
              <div className="mt-2 rounded-md border border-faint p-4"><Markdown text={r.answer} size={14} /></div>
            )}
          </li>
        ))}
      </ul>

      <section className="mt-14 hairline pt-8">
        <h2 className="display text-fg mb-2" style={{ fontSize: "22px" }}>demo data</h2>
        <p className="text-muted mb-4 max-w-3xl" style={{ fontSize: "13.5px" }}>
          start a demo from a clean slate. a zip backup of all data is saved first, so nothing is lost.
        </p>
        <div className="flex gap-3 flex-wrap">
          <button onClick={() => reset("history")}
                  className="rounded-full border border-faint px-4 py-2 text-fg hover:border-teal/70 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
                  style={{ fontSize: "13px" }}>
            clear conversations
          </button>
          <button onClick={() => reset("all")}
                  className="rounded-full border px-4 py-2 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
                  style={{ fontSize: "13px", borderColor: "#cf7a5288", color: "#e39a78" }}>
            reset everything learned
          </button>
        </div>
      </section>
    </div>
  );
}
