import { useState } from "react";
import type { ChatEvent, CompareResult } from "@/lib/api";
import { api } from "@/lib/api";
import { tierColor } from "@/lib/utils";
import { Markdown } from "@/components/Markdown";
import { IconButton } from "@/components/ui";
import {
  IconCheck, IconColumns, IconCopy, IconEdit, IconInfo, IconRefresh, IconThumbDown, IconThumbUp,
} from "@/components/icons";

// Everything the orchestrator did for one message: a collapsible step-by-step
// trace, then the answer (streamed live) with its actions.

function isProse(a: any): boolean {
  const s = String(a ?? "");
  return s.length > 40 || /\s\S+\s\S+\s/.test(s.trim()) || /[*#`\n]/.test(s);
}

function Node({
  n, label, color = "#a79f94", active, children, last,
}: {
  n: number | string;
  label: string;
  color?: string;
  active?: boolean;
  children: React.ReactNode;
  last?: boolean;
}) {
  return (
    <div className="flex gap-3 md:gap-4 animate-fadein">
      <div className="flex flex-col items-center">
        <div
          className={"flex h-7 w-7 items-center justify-center rounded-full border shrink-0 " + (active ? "animate-pulse" : "")}
          style={{ borderColor: color, color }}
          aria-hidden="true"
        >
          <span className="num" style={{ fontSize: "11px" }}>{n}</span>
        </div>
        {!last && <div className="w-px flex-1 my-1 bg-hair" />}
      </div>
      <div className="flex-1 min-w-0 pb-6">
        <div className="label mb-1.5" style={{ color }}>{label}</div>
        {children}
      </div>
    </div>
  );
}

function Chip({ children, on }: { children: React.ReactNode; on?: boolean }) {
  return (
    <span
      className="inline-flex items-center rounded px-2 py-0.5 num mr-1.5 mb-1.5 max-w-full truncate"
      style={{
        fontSize: "12px",
        color: on ? "#0a0806" : "#a79f94",
        background: on ? "#5fb0a1" : "transparent",
        border: `1px solid ${on ? "#5fb0a1" : "#3d372f"}`,
      }}
    >
      {children}
    </span>
  );
}

function Bar({ label, v, color = "#a79f94" }: { label: string; v: number; color?: string }) {
  return (
    <div className="flex items-center gap-2 mb-1">
      <span className="label w-20 shrink-0" style={{ fontSize: "11px" }}>{label}</span>
      <div className="flex-1 h-1.5 bg-faint rounded-full overflow-hidden" role="presentation">
        <div className="h-full rounded-full" style={{ width: `${Math.min(1, Math.max(0, v)) * 100}%`, background: color }} />
      </div>
      <span className="num w-10 text-right" style={{ fontSize: "11px", color }}>{Number(v).toFixed(2)}</span>
    </div>
  );
}

function Answer({ text, size = 15, big = 44 }: { text: any; size?: number; big?: number }) {
  const s = String(text ?? "");
  return isProse(s) ? (
    <div className="max-w-3xl"><Markdown text={s} size={size} /></div>
  ) : (
    <div className="display text-fg break-words" style={{ fontSize: `${big}px`, lineHeight: 1.05 }}>{s}</div>
  );
}

// ---- answer actions --------------------------------------------------------
function Actions({
  taskId, text, message, onRegenerate, onEdit,
}: {
  taskId?: string;
  text: string;
  message?: string;
  onRegenerate?: () => void;
  onEdit?: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const [fb, setFb] = useState<null | boolean>(null);
  const [note, setNote] = useState("");
  const [why, setWhy] = useState<string | null>(null);
  const [cmp, setCmp] = useState<CompareResult | "loading" | null>(null);

  function vote(positive: boolean) {
    setFb(positive);
    if (!taskId) return;
    api.feedback(taskId, positive)
      .then((r: any) => setNote(r?.forgot ? "thanks - that wrong answer was removed from learned memory"
                                           : "thanks - recorded, this updates trust for this task type"))
      .catch(() => setNote("could not record feedback"));
  }
  function explain() {
    if (why !== null) return setWhy(null);
    if (!taskId) return;
    setWhy("…");
    api.explain(taskId).then((r) => setWhy(r.explanation)).catch((e) => setWhy(`could not explain: ${e.message}`));
  }
  function compare() {
    if (cmp) return setCmp(null);
    if (!message) return;
    setCmp("loading");
    api.compare(message).then(setCmp).catch((e) => { setNote(`compare failed: ${e.message}`); setCmp(null); });
  }

  return (
    <div>
      <div className="flex items-center gap-1 flex-wrap -ml-2">
        <IconButton label={copied ? "copied" : "copy answer"} onClick={() => {
          navigator.clipboard?.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1400); }).catch(() => {});
        }}>
          {copied ? <IconCheck size={16} /> : <IconCopy size={16} />}
        </IconButton>
        <IconButton label="good answer" active={fb === true} onClick={() => vote(true)}><IconThumbUp size={16} /></IconButton>
        <IconButton label="wrong or unhelpful answer" active={fb === false} onClick={() => vote(false)}><IconThumbDown size={16} /></IconButton>
        {taskId && (
          <IconButton label="why was it routed this way?" active={why !== null} onClick={explain}><IconInfo size={16} /></IconButton>
        )}
        {message && (
          <IconButton label="compare local vs cloud answers" active={!!cmp} onClick={compare}><IconColumns size={16} /></IconButton>
        )}
        {onRegenerate && (
          <IconButton label="regenerate (skip learned memory)" onClick={onRegenerate}><IconRefresh size={16} /></IconButton>
        )}
        {onEdit && <IconButton label="edit this question" onClick={onEdit}><IconEdit size={16} /></IconButton>}
      </div>
      {note && <p className="label text-teal mt-1" role="status">{note}</p>}
      {why !== null && (
        <div className="mt-3 rounded-md border border-faint bg-bg/40 p-4 animate-fadein">
          <div className="label mb-1.5">why this route (from the mcp audit log)</div>
          <p className="text-fg" style={{ fontSize: "14px", lineHeight: 1.6 }}>{why}</p>
        </div>
      )}
      {cmp && (
        <div className="mt-3 animate-fadein">
          {cmp === "loading" ? (
            <p className="label text-teal animate-pulse">asking the local and the cloud model the same question…</p>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
              {[cmp.local, cmp.cloud].map((side) => (
                <div key={side.tier} className="rounded-md border border-faint p-4 min-w-0">
                  <div className="flex items-center gap-2 mb-2 flex-wrap">
                    <TierPill tier={side.tier} />
                    <span className="label">{side.model}</span>
                  </div>
                  <div className="label mb-2">{side.latency_s}s · ${Number(side.cost_usd).toFixed(6)}</div>
                  <Answer text={side.answer} size={14} big={26} />
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ---- main panel -------------------------------------------------------------
export function WorkflowPanel({
  events, done, error, message, onRegenerate, onEdit,
}: {
  events: ChatEvent[];
  done: boolean;
  error?: string;
  message?: string;
  onRegenerate?: () => void;
  onEdit?: () => void;
}) {
  // trace: open while working, folded to a summary line once answered (user can toggle)
  const [traceOpen, setTraceOpen] = useState<boolean | null>(null);
  const showTrace = traceOpen ?? !done;
  const get = (t: string) => events.find((e) => e.type === t);
  const all = (t: string) => events.filter((e) => e.type === t);

  const intent = get("intent");
  const ctx = get("context");
  const docs = get("docs");
  const result = get("result");
  const failure = get("failure");
  const start = get("start");
  const isDecomp = intent?.mode === "decompose" || result?.mode === "decompose";
  const steps = events.filter((e) => !["stage", "thought", "start", "done", "delta", "delta_reset"].includes(e.type)).length;

  // live text: concatenate streamed pieces since the last reset (fail-over)
  let live = "";
  for (const e of events) {
    if (e.type === "delta") live += e.text;
    else if (e.type === "delta_reset") live = "";
  }

  const summary = result
    ? isDecomp
      ? `${result.n_subtasks} parts · ${result.local_count} local · ${result.cloud_count} cloud · ${result.wall_time_s}s`
      : `${result.tier}${result.learned_hit ? " (learned)" : ""} · ${result.latency_s}s · $${Number(result.cost_usd || 0).toFixed(6)}`
    : "";

  return (
    <div className="mt-4 rounded-lg border border-hair bg-panel/60 p-4 md:p-6">
      <div className="flex items-center justify-between gap-3 mb-3 -mt-1">
        <button
          type="button"
          className="label text-left text-muted hover:text-fg cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80 rounded min-w-0"
          aria-expanded={showTrace}
          onClick={() => setTraceOpen(!showTrace)}
        >
          {done
            ? <>{showTrace ? "▾" : "▸"} how it was answered · {steps} steps{summary && <span className="text-dim"> · {summary}</span>}</>
            : <span className="text-teal">orchestrating…</span>}
        </button>
        {start?.mode && start.mode !== "auto" && (
          <span className="label shrink-0 rounded border border-faint px-2 py-0.5">{start.mode} only</span>
        )}
      </div>

      {all("notice").map((n, i) => (
        <p key={i} role="status" className="mb-3 rounded border border-faint px-3 py-2 text-muted" style={{ fontSize: "13px" }}>
          {n.text}
        </p>
      ))}

      {showTrace && (
        <div className="mb-2">
          {ctx && (
            <Node n="↺" label="follow-up understood as" color="#a79f94">
              <p className="text-fg" style={{ fontSize: "14px" }}>{ctx.rewritten}</p>
            </Node>
          )}
          {docs && (
            <Node n="▤" label="your documents" color="#5fb0a1">
              <p className="text-fg mb-1.5" style={{ fontSize: "13.5px" }}>{docs.note}</p>
              <div className="space-y-1">
                {docs.snippets.slice(0, 3).map((d: any, i: number) => (
                  <p key={i} className="text-muted" style={{ fontSize: "12.5px" }}>
                    <span className="num text-teal">{d.file}</span> · “{d.text.slice(0, 140)}…”
                  </p>
                ))}
              </div>
            </Node>
          )}
          {intent && (
            <Node n="1" label="route decision" color="#5fb0a1">
              <p className="text-fg" style={{ fontSize: "14px" }}>
                {isDecomp ? "multi-part request - split & answered in parallel" : "single task - direct routing"}
              </p>
              <p className="text-muted" style={{ fontSize: "13px" }}>
                {intent.reason}{intent.task_type ? ` · type: ${intent.task_type}` : ""}
              </p>
            </Node>
          )}
          {isDecomp ? <DecompPlan events={events} /> : <RouteBody get={get} all={all} />}
        </div>
      )}

      {/* ---- answer (single task) ---- */}
      {!isDecomp && (result || live) && (
        <Node n="✓" label="answer" color="#5fb0a1" last>
          {result && (
            <div className="flex items-center gap-2 mb-3 flex-wrap">
              <TierPill tier={result.tier} />
              <Pill on={result.learned_hit}>
                {result.learned_hit ? "learned, local" : result.escalated ? "escalated" : "kept local"}
              </Pill>
              <span className="label">{result.latency_s}s · ${Number(result.cost_usd || 0).toFixed(6)}</span>
            </div>
          )}
          <div aria-live="polite">
            {result ? <Answer text={result.answer} /> : (
              <div className="max-w-3xl"><Markdown text={live} />{!done && <span className="inline-block w-2 h-4 bg-teal/70 animate-blink align-middle" />}</div>
            )}
          </div>
          {result && result.confidence != null && !isProse(result.answer) && (
            <div className="mt-4 max-w-xs">
              <Bar label="confidence" v={result.confidence} color={!result.escalated ? "#5fb0a1" : "#e0a458"} />
            </div>
          )}
          {result && (
            <div className="mt-3">
              <Actions taskId={result.task_id} text={String(result.answer ?? "")} message={message}
                       onRegenerate={onRegenerate} onEdit={onEdit} />
            </div>
          )}
        </Node>
      )}

      {/* ---- answers (multi-part) ---- */}
      {isDecomp && <DecompAnswers events={events} />}
      {result && isDecomp && (
        <Node n="✓" label="done" color="#5fb0a1" last>
          <div className="label">
            {result.n_subtasks} parts · {result.local_count} local · {result.cloud_count} cloud ·{" "}
            {result.wall_time_s}s parallel vs {result.sequential_time_s}s sequential ·{" "}
            <span className="text-teal">{result.speedup}x faster</span>
            {result.cost_usd != null && <> · ${Number(result.cost_usd).toFixed(6)}</>}
          </div>
          <div className="mt-2">
            <Actions text={String(result.answer ?? "")} onRegenerate={onRegenerate} onEdit={onEdit} />
          </div>
        </Node>
      )}

      {(failure || (error && !result)) && (
        <div role="alert" className="mt-2 rounded border px-4 py-3" style={{ borderColor: "#cf7a5266", color: "#e39a78", fontSize: "13.5px" }}>
          {failure ? `something went wrong: ${failure.message}` : error === "stopped" ? "stopped." :
            error === "interrupted" ? "this answer was interrupted (page reloaded) - ask again to retry." : error}
        </div>
      )}

      {!done && !live && <div className="label text-teal animate-pulse ml-10">working…</div>}
    </div>
  );
}

function RouteBody({ get, all }: { get: (t: string) => ChatEvent | undefined; all: (t: string) => ChatEvent[] }) {
  const cache = all("cache").slice(-1)[0];
  const tools = all("tool");
  const assess = get("assess");
  const votes = get("votes");
  const conf = get("confidence");
  const escs = all("escalate");
  const learn = get("learn");
  const isOpen = conf?.kind === "open" || !!assess;
  let step = 1;                 // number steps in the order they are shown
  const next = () => String(++step);
  return (
    <>
      {cache && (
        <Node n={next()} label="learned memory" color={cache.hit ? "#5fb0a1" : "#a79f94"}>
          {cache.hit ? (
            <p className="text-teal" style={{ fontSize: "14px" }}>
              recognised (similarity {cache.similarity}) - serving locally from memory, $0
            </p>
          ) : (
            <p className="text-muted" style={{ fontSize: "13px" }}>{cache.note}</p>
          )}
        </Node>
      )}
      {tools.map((tool, i) => (
        <Node key={i} n={next()} label={tool.name === "wikipedia" ? "wikipedia lookup" : tool.name} color="#5fb0a1">
          {tool.name === "wikipedia" ? (
            <p className="text-fg" style={{ fontSize: "13px" }}>
              time-sensitive question - grounded on{" "}
              <a href={tool.url} target="_blank" rel="noreferrer noopener" className="text-teal underline underline-offset-2">{tool.result}</a>
            </p>
          ) : (
            <p className="text-fg" style={{ fontSize: "13px" }}>
              answered exactly by the {tool.name} = <span className="num text-teal">{tool.result}</span>
            </p>
          )}
        </Node>
      ))}
      {assess && (
        <Node n={next()} label="complexity assessment" color="#a79f94">
          <div className="flex items-center gap-4 flex-wrap">
            <span className="text-fg" style={{ fontSize: "13px" }}>
              {assess.knowledge ? "needs world knowledge" : "open-ended generation"}
            </span>
            <span className="label">difficulty {assess.difficulty}</span>
          </div>
        </Node>
      )}
      {votes && (
        <Node n={next()} label="local ollama · self-consistency" color="#a79f94">
          <div className="flex flex-wrap items-center">
            {votes.samples.map((s: string, i: number) => (
              <Chip key={i} on={votes.samples.filter((x: string) => x === s).length >= Math.ceil(votes.samples.length / 2) && votes.consistency >= 0.5}>
                {String(s).length > 60 ? String(s).slice(0, 58) + "…" : s}
              </Chip>
            ))}
            <span className="label ml-1">{Math.round(votes.consistency * 100)}% agree</span>
          </div>
        </Node>
      )}
      {conf && !isOpen && (
        <Node n={next()} label="confidence gate" color={conf.composite >= conf.threshold ? "#5fb0a1" : "#e0a458"}>
          <div className="max-w-sm">
            <Bar label="consistency" v={conf.breakdown.consistency} />
            <Bar label={conf.verifier === "abstain" ? "verifier ~" : "verifier"} v={conf.breakdown.verifier} />
            <Bar label="trust" v={conf.breakdown.trust} />
            <div className="mt-2 flex items-center gap-2 flex-wrap">
              <span className="label">composite</span>
              <span className="num" style={{ color: conf.composite >= conf.threshold ? "#5fb0a1" : "#e0a458" }}>
                {conf.composite}
              </span>
              <span className="label">vs {conf.learned_gate ? "learned " : ""}gate {conf.threshold > 1 ? "(always cloud)" : conf.threshold} →</span>
              <span className="num" style={{ color: conf.composite >= conf.threshold ? "#5fb0a1" : "#e0a458" }}>
                {conf.composite >= conf.threshold ? "keep local" : "escalate"}
              </span>
            </div>
            {conf.verifier === "abstain" && (
              <p className="label mt-1" style={{ fontSize: "11px" }}>
                verifier abstained (answer shape not checkable) - counts 0.5
              </p>
            )}
          </div>
        </Node>
      )}
      {conf && isOpen && (
        <Node n={next()} label="capability check" color={conf.composite >= conf.threshold ? "#5fb0a1" : "#e0a458"}>
          <div className="max-w-sm">
            <Bar label="local fit" v={conf.breakdown.consistency} color={conf.composite >= conf.threshold ? "#5fb0a1" : "#e0a458"} />
            <div className="mt-1 label">
              {conf.composite >= conf.threshold ? "local model can handle it" : "beyond local - route to cloud"}
            </div>
          </div>
        </Node>
      )}
      {escs.map((e: ChatEvent, i: number) => (
        <Node key={i} n="↑" label={`escalate → ${e.tier}`} color={tierColor(e.tier)}>
          <p className="text-fg" style={{ fontSize: "13px" }}>
            {e.answer === "(prose answer)"
              ? `${e.model} wrote the full answer`
              : <>{e.tier} returned <span className="num">{String(e.answer).slice(0, 120)}</span> · {e.verifier}</>}
          </p>
          {e.note && e.answer === "(unavailable)" && <p className="label mt-1">{e.note}</p>}
        </Node>
      ))}
      {learn && (
        <Node n="✦" label="learned" color="#5fb0a1">
          <p className="text-teal" style={{ fontSize: "13.5px" }}>
            stored as a verified exemplar - the same question will be answered locally next time
          </p>
        </Node>
      )}
    </>
  );
}

function sortedSubs(events: ChatEvent[]) {
  return events.filter((e) => e.type === "subtask_result").sort((a, b) => a.index - b.index);
}

function SubCard({ s }: { s: ChatEvent }) {
  return (
    <div className="rounded-lg border border-hair p-4 animate-fadein min-w-0">
      <div className="flex items-center gap-2 mb-2 flex-wrap">
        <span className="num text-teal" style={{ fontSize: "12px" }}>S{s.index}</span>
        <TierPill tier={s.tier} />
        <Pill on={s.learned_hit}>
          {s.learned_hit ? "learned, local" : s.escalated ? "cloud" : "local"}
        </Pill>
        <Pill>{s.kind === "open" ? "open" : "short"}</Pill>
        {s.confidence != null && <span className="label">conf {Number(s.confidence).toFixed(2)}</span>}
        {s.latency_s != null && <span className="label">{s.latency_s}s</span>}
      </div>
      <p className="text-fg mb-2 display" style={{ fontSize: "15px" }}>{s.prompt}</p>
      <Answer text={s.answer} size={14.5} big={30} />
      {s.reason && <p className="label mt-3" style={{ fontSize: "11px" }}>{s.reason}</p>}
      <div className="mt-2"><Actions taskId={s.task_id} text={String(s.answer ?? "")} message={s.prompt} /></div>
    </div>
  );
}

function DecompAnswers({ events }: { events: ChatEvent[] }) {
  const subs = sortedSubs(events);
  const plan = events.find((e) => e.type === "plan");
  const pending = plan ? plan.subtasks.length - subs.length : 0;
  if (!subs.length && !pending) return null;
  return (
    <div className="space-y-4 mb-6">
      {subs.map((s) => <SubCard key={s.index} s={s} />)}
      {pending > 0 && (
        <p className="label text-teal animate-pulse">{pending} part{pending > 1 ? "s" : ""} still running…</p>
      )}
    </div>
  );
}

function DecompPlan({ events }: { events: ChatEvent[] }) {
  const plan = events.find((e) => e.type === "plan");
  if (!plan) return null;
  return (
    <Node n="2" label={`split into ${plan.subtasks.length} subtasks - each routed on its own, in parallel`} color="#a79f94">
      <div className="space-y-1">
        {plan.subtasks.map((s: any, i: number) => (
          <div key={i} className="flex items-start gap-2">
            <span className="num text-muted shrink-0" style={{ fontSize: "11px" }}>[{i + 1}]</span>
            <span className="text-muted" style={{ fontSize: "13px" }}>{s.prompt}</span>
          </div>
        ))}
      </div>
    </Node>
  );
}

function TierPill({ tier }: { tier?: string }) {
  const c = tierColor(tier);
  return (
    <span className="inline-flex items-center gap-1.5 rounded px-2 py-0.5 label" style={{ fontSize: "11px", border: `1px solid ${c}66` }}>
      <span className="h-2 w-2 rounded-full" style={{ background: c }} aria-hidden="true" />
      {tier}
    </span>
  );
}

function Pill({ children, on }: { children: React.ReactNode; on?: boolean }) {
  return (
    <span
      className="inline-flex items-center rounded px-2 py-0.5 label"
      style={{ fontSize: "11px", color: on ? "#5fb0a1" : "#a79f94", border: `1px solid ${on ? "#5fb0a1" : "#3d372f"}` }}
    >
      {children}
    </span>
  );
}
