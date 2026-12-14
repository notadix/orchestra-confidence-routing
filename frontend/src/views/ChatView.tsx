import { useCallback, useEffect, useRef, useState } from "react";
import { WorkflowPanel } from "@/components/WorkflowPanel";
import { IconButton } from "@/components/ui";
import { IconClip, IconDownload, IconFile, IconMic, IconPlay, IconPrinter, IconSend, IconStop, IconX } from "@/components/icons";
import { useSpeech } from "@/lib/useSpeech";
import { api, streamChat, type ChatEvent, type RouteMode } from "@/lib/api";

export interface Turn {
  user: string;
  events: ChatEvent[];
  done: boolean;
  error?: string;
}

const SUGGESTIONS = [
  "what is a water bottle, what is the sum of 2, 5, 19 and 102, and when did world war 1 happen?",
  "explain how a transformer neural network works",
  "convert 72 fahrenheit to celsius",
  "write a short poem about the monsoon",
];

// scripted walkthrough for the viva: each step shows off one mechanism
const DEMO: { caption: string; prompt: string }[] = [
  { caption: "1/6 · exact tools: arithmetic is computed by a deterministic calculator - no LLM, $0",
    prompt: "what is 18% GST on 2450?" },
  { caption: "2/6 · confidence routing: a hard knowledge question escalates to the cloud and streams back",
    prompt: "explain how a transformer neural network works in a short paragraph" },
  { caption: "3/6 · multi-part: split into subtasks, each routed on its own (local or cloud), in parallel",
    prompt: "what is a water bottle, what is the sum of 2, 5, 19 and 102, and when did world war 1 happen?" },
  { caption: "4/6 · learning: the same question again is served from learned memory, locally, at $0",
    prompt: "explain how a transformer neural network works in a short paragraph" },
  { caption: "5/6 · conversation: a follow-up is rewritten using the chat so far",
    prompt: "why is it called a transformer?" },
  { caption: "6/6 · cheap path: a simple creative task stays on the free local model",
    prompt: "write a haiku about rain" },
];

const MODES: { key: RouteMode; label: string; hint: string }[] = [
  { key: "auto", label: "auto", hint: "confidence-gated routing (recommended)" },
  { key: "local", label: "local", hint: "never call a cloud model" },
  { key: "cloud", label: "cloud", hint: "skip the local model" },
];

function answerOf(turn: Turn): string {
  const r = turn.events.find((e) => e.type === "result");
  return r ? String(r.answer ?? "") : turn.error ? `(${turn.error})` : "";
}

export function ChatView({ turns, setTurns, session, onTurnDone }: {
  turns: Turn[];
  setTurns: React.Dispatch<React.SetStateAction<Turn[]>>;
  session: string;
  onTurnDone?: () => void;
}) {
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [mode, setMode] = useState<RouteMode>("auto");
  const [docs, setDocs] = useState<{ file: string; chunks: number }[]>([]);
  const [uploadNote, setUploadNote] = useState("");
  const [demo, setDemo] = useState<number | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const ta = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const cancel = useRef<() => void>();
  const stick = useRef(true);   // auto-scroll only while the user is at the bottom

  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [turns]);

  // documents belong to a conversation
  useEffect(() => {
    setUploadNote("");
    api.documents(session).then(setDocs).catch(() => setDocs([]));
  }, [session]);

  // a turn left mid-stream (refresh) can't resume - mark it finished
  useEffect(() => {
    setTurns((t) => t.map((tn) => (tn.done ? tn : { ...tn, done: true, error: tn.error ?? "interrupted" })));
    const q = new URLSearchParams(window.location.search).get("q");
    if (q) send(q);
    return () => cancel.current?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function send(text?: string, opts: { fresh?: boolean } = {}) {
    const msg = (text ?? input).trim();
    if (!msg || busy) return;
    if (text === undefined) setInput("");
    setBusy(true);
    stick.current = true;
    const idx = turns.length;
    setTurns((t) => [...t, { user: msg, events: [], done: false }]);
    const patch = (fn: (tn: Turn) => Turn) =>
      setTurns((t) => t.map((tn, i) => (i === idx ? fn(tn) : tn)));
    const finish = (err?: string) => {
      patch((tn) => ({ ...tn, done: true, ...(err ? { error: err } : {}) }));
      setBusy(false);
      onTurnDone?.();
    };
    cancel.current = streamChat(
      msg, session,
      // once the full answer arrives, drop the streamed pieces (keeps saved chats small)
      (ev) => patch((tn) => ({
        ...tn,
        events: ev.type === "result"
          ? [...tn.events.filter((e) => e.type !== "delta" && e.type !== "delta_reset"), ev]
          : [...tn.events, ev],
      })),
      () => finish(),
      (err) => finish(err),
      { mode, fresh: opts.fresh }
    );
  }

  const stop = useCallback(() => {
    cancel.current?.();
    setDemo(null);
    setTurns((t) => t.map((tn, i) => (i === t.length - 1 && !tn.done ? { ...tn, done: true, error: "stopped" } : tn)));
    setBusy(false);
  }, [setTurns]);

  // guided demo: send the next step once the previous answer has finished
  useEffect(() => {
    if (demo === null || busy) return;
    if (demo >= DEMO.length) { setDemo(null); return; }
    const t = setTimeout(() => { send(DEMO[demo].prompt); setDemo(demo + 1); }, demo === 0 ? 200 : 1600);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [demo, busy]);

  // keyboard: "/" focuses the composer, Esc stops a running answer
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      // the target is not always an element (e.g. the window itself has focus)
      const typing = e.target instanceof Element && e.target.closest("textarea, input");
      if (e.key === "/" && !typing) { e.preventDefault(); ta.current?.focus(); }
      if (e.key === "Escape" && busy) stop();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, stop]);

  async function onFile(f: File | undefined) {
    if (!f) return;
    setUploadNote(`reading ${f.name}…`);
    try {
      const r = await api.upload(f, session);
      setUploadNote(`${r.file} added (${r.chunks} passages) - ask questions about it`);
      setDocs(await api.documents(session));
    } catch (e: any) {
      setUploadNote(`upload failed: ${e.message}`);
    } finally {
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function clearDocs() {
    await api.clearDocuments(session).catch(() => {});
    setDocs([]);
    setUploadNote("documents removed from this conversation");
  }

  function exportMarkdown() {
    const md = ["# Orchestra conversation", ""]
      .concat(turns.flatMap((t) => {
        const r = t.events.find((e) => e.type === "result");
        const meta = r ? (r.mode === "decompose" ? `${r.n_subtasks} parts, ${r.local_count} local / ${r.cloud_count} cloud`
          : `${r.tier}${r.learned_hit ? ", learned" : ""}, ${r.latency_s}s, $${Number(r.cost_usd || 0).toFixed(6)}`) : "";
        return [`## You`, "", t.user, "", `## Orchestra${meta ? ` (${meta})` : ""}`, "", answerOf(t), ""];
      }))
      .join("\n");
    const url = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `orchestra-chat-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const empty = turns.length === 0;
  const lastIdx = turns.length - 1;

  const composer = (
    <Composer
      input={input} setInput={setInput} send={() => send()} stop={stop} busy={busy} taRef={ta}
      mode={mode} setMode={setMode} onAttach={() => fileRef.current?.click()}
      docs={docs} onClearDocs={clearDocs} note={uploadNote}
    />
  );

  return (
    <div className="flex flex-col h-full">
      <input ref={fileRef} type="file" className="hidden" aria-hidden="true" tabIndex={-1}
             accept=".txt,.md,.csv,.json,.pdf,.docx,.py,.html"
             onChange={(e) => onFile(e.target.files?.[0])} />
      {empty ? (
        <div className="flex-1 flex flex-col items-center justify-center px-1 md:px-4 overflow-auto scroll-thin">
          <h2 className="display text-fg text-center text-[32px] md:text-[44px]" style={{ lineHeight: 1.05 }}>
            what should the orchestrator run?
          </h2>
          <p className="mt-4 text-muted text-center max-w-lg" style={{ fontSize: "15px", lineHeight: 1.6 }}>
            ask anything. it decides on its own whether to route one task or split a big one,
            picks the cheapest capable model, and learns to handle repeats locally.
          </p>
          <div className="w-full max-w-2xl mt-8 md:mt-10">
            {composer}
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => send(s)}
                  className="rounded-full border border-faint px-3.5 py-2 text-muted hover:text-fg hover:border-tealdim transition-colors cursor-pointer text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
                  style={{ fontSize: "13px" }}
                >
                  {s.length > 58 ? s.slice(0, 56) + "…" : s}
                </button>
              ))}
            </div>
            <div className="mt-6 flex justify-center">
              <button
                onClick={() => setDemo(0)}
                className="inline-flex items-center gap-2 rounded-full bg-teal/10 border border-teal/50 px-4 py-2 text-teal hover:bg-teal hover:text-bg transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
                style={{ fontSize: "13px" }}
              >
                <IconPlay size={14} /> run the guided demo
              </button>
            </div>
          </div>
        </div>
      ) : (
        <>
          <div
            ref={scroller}
            onScroll={(e) => {
              const el = e.currentTarget;
              stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
            }}
            className="flex-1 overflow-auto scroll-thin md:pr-2"
            role="log"
            aria-label="conversation"
          >
            <div className="max-w-4xl mx-auto">
              <div className="flex items-center justify-end gap-1 mb-3 print:hidden">
                <IconButton label="export conversation as markdown" onClick={exportMarkdown}><IconDownload size={16} /></IconButton>
                <IconButton label="print or save as pdf" onClick={() => window.print()}><IconPrinter size={16} /></IconButton>
                {demo === null && !busy && (
                  <IconButton label="run the guided demo" onClick={() => setDemo(0)}><IconPlay size={16} /></IconButton>
                )}
              </div>
              {turns.map((turn, i) => (
                <div key={i} className="mb-10 md:mb-12">
                  <div className="flex justify-end">
                    <p
                      className="text-fg rounded-2xl rounded-br-md bg-panel border border-hair px-4 py-2.5 max-w-[85%] md:max-w-[80%] whitespace-pre-wrap break-words"
                      style={{ fontSize: "15px", lineHeight: 1.55 }}
                    >
                      {turn.user}
                    </p>
                  </div>
                  <WorkflowPanel
                    events={turn.events} done={turn.done} error={turn.error} message={turn.user}
                    onRegenerate={i === lastIdx && turn.done && !busy ? () => send(turn.user, { fresh: true }) : undefined}
                    onEdit={i === lastIdx && turn.done && !busy ? () => { setInput(turn.user); ta.current?.focus(); } : undefined}
                  />
                </div>
              ))}
            </div>
          </div>
          <div className="pt-3 md:pt-4 max-w-4xl w-full mx-auto print:hidden">
            {demo !== null && (
              <div role="status" className="mb-3 flex items-center gap-3 rounded-lg border border-teal/50 bg-teal/10 px-4 py-2.5">
                <span className="text-teal flex-1" style={{ fontSize: "13.5px" }}>
                  {DEMO[Math.max(0, demo - 1)]?.caption ?? "starting the demo…"}
                </span>
                <IconButton label="stop the demo" onClick={stop}><IconX size={16} /></IconButton>
              </div>
            )}
            {composer}
          </div>
        </>
      )}
    </div>
  );
}

function Composer({
  input, setInput, send, stop, busy, taRef, mode, setMode, onAttach, docs, onClearDocs, note,
}: {
  input: string;
  setInput: (s: string) => void;
  send: () => void;
  stop: () => void;
  busy: boolean;
  taRef: React.RefObject<HTMLTextAreaElement>;
  mode: RouteMode;
  setMode: (m: RouteMode) => void;
  onAttach: () => void;
  docs: { file: string; chunks: number }[];
  onClearDocs: () => void;
  note: string;
}) {
  // auto-grow like ChatGPT: reset, then match content height up to ~40% of the screen.
  // Re-measured on resize too (a width change re-wraps the text).
  useEffect(() => {
    const fit = () => {
      const el = taRef.current;
      if (!el) return;
      el.style.height = "auto";
      const max = Math.max(160, Math.round(window.innerHeight * 0.4));
      el.style.height = Math.min(el.scrollHeight, max) + "px";
      el.style.overflowY = el.scrollHeight > max ? "auto" : "hidden";
    };
    fit();
    const raf = requestAnimationFrame(fit);
    window.addEventListener("resize", fit);
    return () => { cancelAnimationFrame(raf); window.removeEventListener("resize", fit); };
  }, [input, taRef]);
  useEffect(() => {
    if (window.matchMedia?.("(min-width: 768px)").matches) taRef.current?.focus();   // no keyboard pop-up on phones
  }, [taRef]);
  const canSend = !busy && input.trim().length > 0;
  // dictation appends to whatever is already typed
  const speech = useSpeech((text) => setInput(input ? `${input.trimEnd()} ${text}` : text));
  return (
    <div>
      {docs.length > 0 && (
        <div className="mb-2 flex items-center gap-2 flex-wrap">
          {docs.map((d) => (
            <span key={d.file} className="inline-flex items-center gap-1.5 rounded-full border border-faint px-3 py-1 text-muted" style={{ fontSize: "12.5px" }}>
              <IconFile size={13} /> {d.file}
            </span>
          ))}
          <button onClick={onClearDocs} className="label text-muted hover:text-fg cursor-pointer underline underline-offset-2">remove</button>
        </div>
      )}
      {/* the wrapper owns the only border; the textarea itself is borderless */}
      <div
        className="flex items-end gap-2 rounded-3xl border border-faint bg-panel pl-2 pr-3 py-2.5 focus-within:border-teal/70 transition-colors cursor-text"
        onClick={() => taRef.current?.focus()}
      >
        <IconButton label="attach a document (pdf, docx, txt, md, csv)" onClick={onAttach} className="shrink-0">
          <IconClip size={17} />
        </IconButton>
        <label htmlFor="composer" className="sr-only">message</label>
        <textarea
          id="composer"
          ref={taRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send();
            }
          }}
          rows={1}
          placeholder="message…"
          className="composer flex-1 min-w-0 bg-transparent resize-none text-fg placeholder:text-dim scroll-thin py-1.5"
          style={{ fontSize: "16px", lineHeight: 1.55 }}
        />
        {speech.supported && !busy && (
          <IconButton
            label={speech.listening ? "stop dictation" : "dictate (speak your message)"}
            active={speech.listening}
            onClick={() => (speech.listening ? speech.stop() : speech.start())}
            className={"shrink-0 " + (speech.listening ? "animate-pulse" : "")}
          >
            <IconMic size={17} />
          </IconButton>
        )}
        {busy ? (
          <button
            onClick={(e) => { e.stopPropagation(); stop(); }}
            aria-label="stop generating"
            title="stop generating (esc)"
            className="shrink-0 flex h-10 w-10 md:h-9 md:w-9 items-center justify-center rounded-full border border-teal/70 text-teal hover:bg-teal hover:text-bg transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
          >
            <IconStop size={15} />
          </button>
        ) : (
          <button
            onClick={(e) => { e.stopPropagation(); send(); }}
            disabled={!canSend}
            aria-label="send message"
            title="send (enter)"
            className="shrink-0 flex h-10 w-10 md:h-9 md:w-9 items-center justify-center rounded-full transition-colors cursor-pointer disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80"
            style={{ background: canSend ? "#5fb0a1" : "#3d372f", color: canSend ? "#0a0806" : "#8b8377" }}
          >
            <IconSend size={16} />
          </button>
        )}
      </div>
      <div className="mt-2 flex items-center justify-between gap-3 flex-wrap">
        <div role="radiogroup" aria-label="routing mode" className="inline-flex rounded-full border border-faint p-0.5">
          {MODES.map((m) => (
            <button
              key={m.key}
              role="radio"
              aria-checked={mode === m.key}
              title={m.hint}
              onClick={() => setMode(m.key)}
              className={
                "rounded-full px-3.5 py-2 md:py-1 font-mono lowercase transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80 " +
                (mode === m.key ? "bg-teal text-bg" : "text-muted hover:text-fg")
              }
              style={{ fontSize: "12px" }}
            >
              {m.label}
            </button>
          ))}
        </div>
        <p className="label hidden sm:block" style={{ fontSize: "11px" }}>
          enter to send · shift + enter for a new line · / to focus · esc to stop
        </p>
      </div>
      {note && <p className="label mt-2 text-teal" role="status">{note}</p>}
    </div>
  );
}
