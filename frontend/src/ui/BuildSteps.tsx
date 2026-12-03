import type { Job } from "../api";

/** The build's steps as they happen, under the graph that fills in beside them. */
export default function BuildSteps({ job }: { job: Job }) {
  const done = job.steps.filter((s) => s.status === "done").length;
  return (
    <div className="steps glass fade-up">
      <div className="label" style={{ marginBottom: 6 }}>
        {job.status === "failed" ? "Build failed" : job.status === "done" ? "Built" : "Building the corpus"}
      </div>
      {job.steps.map((step) => (
        <div key={step.name} className={`step ${step.status}`}>
          <span className="s" />
          <span>
            {step.label}
            {step.detail && <span className="small muted"> · {step.detail}</span>}
          </span>
          <span className="small muted">{step.seconds != null ? `${step.seconds.toFixed(0)}s` : ""}</span>
        </div>
      ))}
      {job.error && <div className="error" style={{ marginTop: 6 }}>{job.error}</div>}
      <div className="bar">
        <div style={{ width: `${(done / job.steps.length) * 100}%` }} />
      </div>
    </div>
  );
}
