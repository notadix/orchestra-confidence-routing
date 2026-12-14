import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api } from "@/lib/api";

// Research results (python -m project.eval.experiments): routing baselines,
// ablation of the confidence signals, learned gates, learning over time and
// calibration. Series colours validated for CVD separation / contrast on the
// dark surface (dataviz validator: all checks pass).
const C_SUCCESS = "#22a08a";
const C_SAVING = "#c9812c";
const AXIS = { stroke: "#a79f94", fontSize: 11, fontFamily: "'JetBrains Mono', monospace" };
const GRID = "#2a251f";
const TT = {
  contentStyle: { background: "#12100c", border: "1px solid #3d372f", borderRadius: 6, fontSize: 12, fontFamily: "'JetBrains Mono', monospace" },
  itemStyle: { color: "#f0ece5" },
  labelStyle: { color: "#a79f94" },
  cursor: { fill: "#1a1712" },
};
const pct = (x: number) => `${Math.round(x * 1000) / 10}%`;
const NAMES: Record<string, string> = {
  always_local: "always local",
  always_cloud: "always cloud",
  random_route: "random",
  difficulty_router: "difficulty router",
  composite_gate: "fixed gate (0.65)",
  learned_gates: "learned gates (ours)",
  learned_weights: "learned weights (ours)",
};

interface Metric { success_rate: number; escalation_rate: number; cost_saving: number; ece: number; cost_usd: number }

function Table({ rows, highlight }: { rows: [string, Metric][]; highlight?: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left" style={{ fontSize: "13px" }}>
        <thead>
          <tr className="label border-b border-faint">
            <th className="py-2 pr-4 font-normal">policy</th>
            <th className="py-2 pr-4 font-normal text-right">correct</th>
            <th className="py-2 pr-4 font-normal text-right">escalated</th>
            <th className="py-2 pr-4 font-normal text-right">cost saved</th>
            <th className="py-2 font-normal text-right">ece ↓</th>
          </tr>
        </thead>
        <tbody className="num">
          {rows.map(([name, m]) => (
            <tr key={name} className={"border-b border-hair " + (name === highlight ? "text-teal" : "text-fg")}>
              <td className="py-2 pr-4 font-sans">{NAMES[name] ?? name}</td>
              <td className="py-2 pr-4 text-right">{pct(m.success_rate)}</td>
              <td className="py-2 pr-4 text-right">{pct(m.escalation_rate)}</td>
              <td className="py-2 pr-4 text-right">{pct(m.cost_saving)}</td>
              <td className="py-2 text-right">{m.ece.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function StudyPanel() {
  const [study, setStudy] = useState<any | null>(null);
  const [gates, setGates] = useState<Record<string, { threshold: number; learned: boolean; observations: number }>>({});
  const [missing, setMissing] = useState(false);
  const [showTables, setShowTables] = useState(false);

  useEffect(() => {
    api.study().then(setStudy).catch(() => setMissing(true));
    api.thresholds().then(setGates).catch(() => {});
  }, []);

  if (missing) {
    return (
      <p className="label">
        no study results yet - run <span className="text-fg">python -m project.eval.experiments</span> to produce them.
      </p>
    );
  }
  if (!study) return <p className="label">loading study…</p>;

  const policies: [string, Metric][] = [
    ...Object.entries(study.baselines as Record<string, Metric>),
    ["learned_gates", study.learned_gates_cv as Metric],
    ...(study.learned_weights_cv ? [["learned_weights", study.learned_weights_cv as Metric] as [string, Metric]] : []),
  ];
  const fitted = study.learned_weights_cv?.fitted_on_all?.weights as Record<string, number> | undefined;
  const barData = policies.map(([k, m]) => ({ name: NAMES[k] ?? k, correct: m.success_rate * 100, saved: m.cost_saving * 100 }));
  const curve = (study.learning_curve || []) as any[];
  const rel = (study.reliability || []) as { confidence: number; accuracy: number; n: number }[];
  const gateRows = Object.entries(gates);

  return (
    <div className="space-y-14">
      <p className="text-muted max-w-3xl" style={{ fontSize: "14px", lineHeight: 1.6 }}>
        {study.n_tasks} graded tasks, {study.mode}. The local and cloud model were both run on every task, then each
        routing policy was replayed on the same logged signals, so every row is compared on identical answers.
        Learned gates are 2-fold cross-validated (never tested on the tasks they learned from).
      </p>

      <section>
        <div className="flex items-center justify-between gap-3 mb-4 flex-wrap">
          <h3 className="label" style={{ fontSize: "13px" }}>routing strategies · % correct vs % cost saved (higher is better for both)</h3>
          <button className="label text-muted hover:text-fg underline underline-offset-2 cursor-pointer" onClick={() => setShowTables((v) => !v)}>
            {showTables ? "hide tables" : "show as tables"}
          </button>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={barData} margin={{ left: 0, right: 8, bottom: 8 }} barGap={2}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="name" {...AXIS} interval={0} tick={{ ...AXIS, fontSize: 10 }} height={48} />
            <YAxis domain={[0, 100]} unit="%" {...AXIS} width={44} />
            <Tooltip {...TT} formatter={(v: number) => `${v.toFixed(1)}%`} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: "'JetBrains Mono', monospace", color: "#a79f94" }} />
            <Bar dataKey="correct" name="answers correct" fill={C_SUCCESS} radius={[4, 4, 0, 0]} isAnimationActive={false} />
            <Bar dataKey="saved" name="cost saved vs always-cloud" fill={C_SAVING} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
        {showTables && <div className="mt-4"><Table rows={policies} highlight="learned_gates" /></div>}
        {fitted && (
          <p className="text-muted mt-4 max-w-3xl" style={{ fontSize: "13px", lineHeight: 1.6 }}>
            learned weights (logistic regression on the three signals):{" "}
            {Object.entries(fitted).map(([k, v]) => (
              <span key={k} className="num text-fg mr-3">{k} {v.toFixed(2)}</span>
            ))}
            - consistency carries most of the evidence; the answer-shape verifier adds little, matching the ablation.
          </p>
        )}
      </section>

      <section>
        <h3 className="label mb-2" style={{ fontSize: "13px" }}>ablation · which confidence signals matter</h3>
        <p className="text-muted mb-3 max-w-3xl" style={{ fontSize: "13px" }}>
          the composite gate with one signal alone, or with one removed (fixed 0.65 gate).
        </p>
        <Table rows={Object.entries(study.ablation as Record<string, Metric>)} highlight="all_three (ours)" />
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-12">
        <div>
          <h3 className="label mb-4" style={{ fontSize: "13px" }}>learning over time · % of repeated questions answered locally</h3>
          {curve.length ? (
            <>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={curve.map((c) => ({ round: `round ${c.round}`, local: c.local_rate * 100 }))}>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <XAxis dataKey="round" {...AXIS} />
                  <YAxis domain={[0, 100]} unit="%" {...AXIS} width={44} />
                  <Tooltip {...TT} formatter={(v: number) => `${v.toFixed(0)}% local`} />
                  <Bar dataKey="local" name="answered locally" fill={C_SUCCESS} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
              <table className="w-full mt-3 num" style={{ fontSize: "12.5px" }}>
                <thead><tr className="label border-b border-faint">
                  <th className="py-1.5 text-left font-normal">round</th><th className="py-1.5 text-right font-normal">cloud calls</th>
                  <th className="py-1.5 text-right font-normal">memory hits</th><th className="py-1.5 text-right font-normal">cost</th>
                  <th className="py-1.5 text-right font-normal">avg time</th></tr></thead>
                <tbody>
                  {curve.map((c) => (
                    <tr key={c.round} className="border-b border-hair text-fg">
                      <td className="py-1.5">{c.round}</td><td className="py-1.5 text-right">{c.cloud_calls}</td>
                      <td className="py-1.5 text-right">{c.memory_hits}</td><td className="py-1.5 text-right">${c.cost_usd.toFixed(6)}</td>
                      <td className="py-1.5 text-right">{c.avg_latency_s}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : <p className="label">run the study with --rounds 3</p>}
        </div>

        <div>
          <h3 className="label mb-4" style={{ fontSize: "13px" }}>calibration · confidence vs how often the local answer was right</h3>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={rel} margin={{ right: 12 }}>
              <CartesianGrid stroke={GRID} />
              <XAxis dataKey="confidence" type="number" domain={[0, 1]} {...AXIS} tickCount={6} />
              <YAxis domain={[0, 1]} {...AXIS} width={36} />
              <Tooltip {...TT} formatter={(v: number, k: string) => [Number(v).toFixed(2), k]}
                       labelFormatter={(l) => `confidence ${Number(l).toFixed(2)}`} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#6b6459" strokeDasharray="4 4"
                             label={{ value: "perfect calibration", fill: "#8b8377", fontSize: 10, position: "insideTopLeft" }} />
              <Line dataKey="accuracy" name="fraction correct" stroke={C_SUCCESS} strokeWidth={2}
                    dot={{ r: 4, fill: C_SUCCESS }} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section>
        <h3 className="label mb-2" style={{ fontSize: "13px" }}>learned confidence gates per task type</h3>
        <p className="text-muted mb-3 max-w-3xl" style={{ fontSize: "13px" }}>
          lowest gate at which kept-local answers were right ≥ 90% of the time, learned from graded outcomes and
          thumbs-up/down. types with fewer than 6 labelled examples use the default 0.65.
        </p>
        {gateRows.length ? (
          <div className="overflow-x-auto">
            <table className="w-full num" style={{ fontSize: "13px" }}>
              <thead><tr className="label border-b border-faint">
                <th className="py-2 text-left font-normal">task type</th><th className="py-2 text-right font-normal">gate</th>
                <th className="py-2 text-right font-normal">examples</th><th className="py-2 text-left pl-6 font-normal">meaning</th></tr></thead>
              <tbody>
                {gateRows.map(([t, g]) => (
                  <tr key={t} className="border-b border-hair text-fg">
                    <td className="py-2 font-sans">{t}</td>
                    <td className="py-2 text-right">{g.threshold > 1 ? "—" : g.threshold.toFixed(2)}</td>
                    <td className="py-2 text-right">{g.observations}</td>
                    <td className="py-2 pl-6 font-sans text-muted">
                      {!g.learned ? "default (not enough data yet)" : g.threshold > 1 ? "local model unreliable here: always escalate"
                        : g.threshold <= 0.6 ? "local model trusted early" : "keep local only when confident"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="label">no labelled outcomes yet</p>}
      </section>
    </div>
  );
}
