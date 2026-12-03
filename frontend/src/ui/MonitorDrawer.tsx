import { useEffect, useState } from "react";
import { api, type Stats } from "../api";
import stress from "../data/stress.json";

type StressRow = { judge: string; metrics: Record<string, number> };

const ERRORS = ["negated", "swapped", "fabricated", "number", "unrelated"];
const SERVED = "gpt-4o-mini";
const uptime = (s: number) => (s < 3600 ? `${Math.floor(s / 60)}m` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`);
const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);

/** Live service health, and the judge stress test that decided which judge the app trusts. */
export default function MonitorDrawer({ onClose }: { onClose: () => void }) {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = () => api.stats().then(setStats, (e: Error) => setError(e.message));
    load();
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, []);

  const rows = (stress as StressRow[]).slice().sort((a, b) => b.metrics.balanced_accuracy - a.metrics.balanced_accuracy);
  const judge = stats?.live_judge;
  const drift = judge?.drift == null ? "Collecting" : judge.drift ? "Drift" : "Stable";

  return (
    <div className="drawer" role="dialog" aria-label="Monitoring">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="display" style={{ fontSize: 28 }}>Monitoring</div>
        <button className="pill" onClick={onClose}>Close</button>
      </div>
      {error && <div className="error">{error}</div>}
      <div className="label" style={{ marginTop: 10 }}>Live service</div>
      <div className="stat-grid">
        <div className="stat"><b>{stats?.request_count ?? "—"}</b><span className="small steel">requests</span></div>
        <div className="stat">
          <b>{stats ? `${((stats.by_path["/predict"]?.average_latency_ms ?? 0) / 1000).toFixed(1)}s` : "—"}</b>
          <span className="small steel">avg answer time</span>
        </div>
        <div className="stat"><b>{stats ? uptime(stats.uptime_s) : "—"}</b><span className="small steel">uptime</span></div>
        <div className="stat"><b>{pct(judge?.recent_faithfulness)}</b><span className="small steel">live faithfulness · {judge?.judged ?? 0} judged</span></div>
        <div className="stat">
          <b style={{ color: judge?.drift ? "var(--bad)" : undefined }}>{drift}</b>
          <span className="small steel">vs offline {pct(judge?.baseline_faithfulness)}</span>
        </div>
        <div className="stat"><b>{stats ? `${stats.builds.today}/${stats.builds.daily_cap}` : "—"}</b><span className="small steel">papers built today</span></div>
      </div>

      {stats?.alerts && (
        <p className="small steel" style={{ margin: "-12px 0 22px" }}>
          <span className="dot" style={{ background: stats.alerts.enabled ? "var(--ok)" : "var(--muted)", marginRight: 6 }} />
          Discord alerts for fallback and drift: {stats.alerts.enabled ? "on" : "off"} · {stats.alerts.sent} sent
          {stats.alerts.last ? ` · last: ${stats.alerts.last.title} (${stats.alerts.last.at})` : ""}
        </p>
      )}
      <div className="label">Can the judge be trusted? Planted-error stress test</div>
      <p className="small steel" style={{ margin: "6px 0 12px" }}>
        140 claims with known answers: half restate a passage, half carry one planted error. A judge must pass
        the true ones and catch the errors. No judge is significantly more accurate than {SERVED}, which is
        also the fastest and does not write the answers, so it checks live answers and powers Verify.
      </p>
      <table>
        <thead>
          <tr><th>Judge</th><th>Accuracy</th><th>False alarms</th><th>Errors caught</th><th>$ / 1k claims</th></tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.judge}>
              <td style={{ fontWeight: row.judge === SERVED ? 500 : 300 }}>
                {row.judge}
                {row.judge === SERVED && <span className="small muted"> · served</span>}
              </td>
              <td>
                <div className="row" style={{ flexWrap: "nowrap" }}>
                  <div className={`meter ${row.judge === SERVED ? "best" : ""}`} style={{ flex: 1 }}>
                    <div style={{ width: pct(row.metrics.balanced_accuracy) }} />
                  </div>
                  {pct(row.metrics.balanced_accuracy)}
                </div>
              </td>
              <td>{pct(row.metrics.false_alarm_rate)}</td>
              <td>{pct(row.metrics.error_catch_rate)}</td>
              <td>{row.metrics.cost_per_claim_usd ? (row.metrics.cost_per_claim_usd * 1000).toFixed(2) : "free"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="label" style={{ marginTop: 22 }}>Errors caught, by kind</div>
      <table style={{ marginTop: 6 }}>
        <thead>
          <tr><th>Judge</th>{ERRORS.map((e) => <th key={e}>{e}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.judge}>
              <td>{row.judge}</td>
              {ERRORS.map((e) => <td key={e}>{pct(row.metrics[`catch_${e}`])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
