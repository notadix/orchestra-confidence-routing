import { useEffect, useState } from "react";
import { Bar, BarChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { StatNum, Stat } from "@/components/ui";
import { api, type Summary } from "@/lib/api";
import { StudyPanel } from "@/components/StudyPanel";

const AXIS = { stroke: "#a79f94", fontSize: 11, fontFamily: "'JetBrains Mono', monospace" };
const TT = {
  contentStyle: { background: "#12100c", border: "1px solid #332e28", borderRadius: 6, fontSize: 12, fontFamily: "'JetBrains Mono', monospace" },
  itemStyle: { color: "#f0ece5" },
  labelStyle: { color: "#a79f94" },
};

interface Metrics {
  requests: number; local_handled: number; escalated: number; cache_hits: number;
  learned: number; total_cost_usd: number; avg_latency_s: number;
  local_rate: number; cache_hit_rate: number; exemplars_learned: number;
  routed_tasks: number; cost_saving: number; baseline_cost_usd: number;
}

export function AnalyticsView() {
  const [m, setM] = useState<Metrics | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [trust, setTrust] = useState<Record<string, number>>({});

  async function load() {
    api.metrics().then((x) => setM(x as any)).catch(() => {});
    api.summary().then(setSummary).catch(() => {});
    api.trust().then(setTrust).catch(() => {});
  }
  useEffect(() => {
    load();
    const t = setInterval(load, 4000); // live refresh
    return () => clearInterval(t);
  }, []);

  const empty = !m || m.requests === 0;

  const routeData = m
    ? [
        { name: "learned→local", value: m.cache_hits, color: "#5fb0a1" },
        { name: "local", value: Math.max(0, m.local_handled - m.cache_hits), color: "#8bbfb2" },
        { name: "escalated", value: m.escalated, color: "#e0a458" },
      ].filter((d) => d.value > 0)
    : [];

  const trustData = Object.entries(trust)
    .map(([k, v]) => ({ type: k, trust: +v.toFixed(3) }))
    .sort((a, b) => b.trust - a.trust);

  // measured by the backend against an "always send to the cloud" baseline
  const saved = m?.cost_saving || 0;

  return (
    <div>
      {empty && (
        <p className="label mb-8">
          no activity yet - ask the orchestrator a few things on the chat page and this fills in live.
        </p>
      )}

      <section className="grid grid-cols-2 md:grid-cols-4 gap-10">
        <StatNum label="requests" value={m?.requests || 0} />
        <StatNum label="handled locally" value={(m?.local_rate || 0) * 100} decimals={0} suffix="%" accent
                 sub={`${m?.local_handled || 0} of ${m?.routed_tasks || 0} tasks`} />
        <StatNum label="learned hits" value={m?.cache_hits || 0} sub="served from memory, $0" />
        <StatNum label="exemplars learned" value={m?.exemplars_learned || 0} sub="grows as you use it" />
      </section>

      <section className="section grid grid-cols-1 lg:grid-cols-2 gap-16">
        <div>
          <div className="label mb-6">where the work went</div>
          {routeData.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <PieChart>
                <Pie data={routeData} dataKey="value" nameKey="name" innerRadius={70} outerRadius={104} paddingAngle={2} stroke="none" isAnimationActive={false}>
                  {routeData.map((d, i) => (<Cell key={i} fill={d.color} />))}
                </Pie>
                <Tooltip {...TT} />
              </PieChart>
            </ResponsiveContainer>
          ) : <Placeholder />}
          <div className="flex flex-wrap justify-center gap-5 label mt-2">
            {routeData.map((d) => (
              <span key={d.name} className="flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full" style={{ background: d.color }} />{d.name}
              </span>
            ))}
          </div>
        </div>

        <div>
          <div className="label mb-6">learned trust by task type</div>
          {trustData.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={trustData} layout="vertical" margin={{ left: 28 }}>
                <XAxis type="number" domain={[0, 1]} {...AXIS} />
                <YAxis type="category" dataKey="type" width={100} interval={0} {...AXIS} />
                <Tooltip {...TT} cursor={{ fill: "#1a1712" }} />
                <Bar dataKey="trust" isAnimationActive={false}>
                  {trustData.map((_, i) => (<Cell key={i} fill="#8bbfb2" />))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <Placeholder />}
        </div>

        <div className="lg:col-span-2 grid grid-cols-2 md:grid-cols-4 gap-10 pt-4">
          <Stat label="avg latency" value={m ? `${m.avg_latency_s}s` : "-"} />
          <Stat label="escalations" value={m?.escalated ?? "-"}
                sub={summary ? `${summary.total_decisions} decisions in the mcp audit log` : undefined} />
          <StatNum label="cost saved" value={saved * 100} decimals={0} suffix="%" accent
                   sub={m ? `vs $${(m.baseline_cost_usd || 0).toFixed(5)} always-cloud` : "vs always-cloud"} />
          <Stat label="spent" value={m ? `$${m.total_cost_usd.toFixed(5)}` : "-"} />
        </div>
      </section>

      <section className="section hairline">
        <h2 className="display text-fg mb-6" style={{ fontSize: "26px" }}>research results</h2>
        <StudyPanel />
      </section>
    </div>
  );
}

function Placeholder() {
  return (
    <div className="h-[280px] flex items-center justify-center border border-hair rounded-lg">
      <span className="label">waiting for activity</span>
    </div>
  );
}
