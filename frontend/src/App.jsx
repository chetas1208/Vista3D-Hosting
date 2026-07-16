import React, { useEffect, useRef, useState } from "react";

const DEFAULT_API = import.meta.env.VITE_API_BASE || "";

export default function App() {
  const [apiBase, setApiBase] = useState(DEFAULT_API);
  const [file, setFile] = useState(null);
  const [mode, setMode] = useState("automatic");
  const [labelPrompt, setLabelPrompt] = useState("[1,3,4]");
  const [points, setPoints] = useState("");
  const [pointLabels, setPointLabels] = useState("");
  const [spacing, setSpacing] = useState("[1.5,1.5,1.5]");
  const [priority, setPriority] = useState(0);
  const [genPreview, setGenPreview] = useState(true);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [job, setJob] = useState(null);
  const [meta, setMeta] = useState(null);
  const [previews, setPreviews] = useState([]);
  const [health, setHealth] = useState(null);
  const [autoDownload, setAutoDownload] = useState(true);
  const pollRef = useRef(null);
  const downloadedRef = useRef(null);

  const api = (p) => `${apiBase}${p}`;
  const abs = (u) => (u && /^https?:\/\//.test(u) ? u : api(u));

  useEffect(() => {
    refreshHealth();
    const t = setInterval(refreshHealth, 5000);
    return () => clearInterval(t);
  }, [apiBase]);

  async function refreshHealth() {
    try {
      const r = await fetch(api("/health"));
      if (r.ok) setHealth(await r.json());
    } catch {
      setHealth(null);
    }
  }

  const showLabel = mode === "automatic";
  const showPoints = mode === "interactive";

  async function submit(e) {
    e.preventDefault();
    setError("");
    setMeta(null);
    setPreviews([]);
    setJob(null);
    if (!file) {
      setError("Please choose a CT scan (.nii, .nii.gz, or .zip).");
      return;
    }
    const fd = new FormData();
    fd.append("image", file);
    fd.append("mode", mode);
    fd.append("priority", String(priority));
    fd.append("generate_preview", String(genPreview));
    if (showLabel && labelPrompt.trim()) fd.append("label_prompt", labelPrompt.trim());
    if (showPoints && points.trim()) fd.append("points", points.trim());
    if (showPoints && pointLabels.trim()) fd.append("point_labels", pointLabels.trim());
    if (spacing.trim()) fd.append("resample_spacing", spacing.trim());

    setSubmitting(true);
    try {
      const r = await fetch(api("/api/v1/segment"), { method: "POST", body: fd });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
      startPolling(body.job_id);
    } catch (err) {
      setError(String(err.message || err));
    } finally {
      setSubmitting(false);
    }
  }

  function startPolling(jobId) {
    if (pollRef.current) clearInterval(pollRef.current);
    const tick = async () => {
      try {
        const r = await fetch(api(`/api/v1/jobs/${jobId}`));
        if (!r.ok) return;
        const s = await r.json();
        setJob(s);
        if (["completed", "failed", "cancelled"].includes(s.status)) {
          clearInterval(pollRef.current);
          pollRef.current = null;
          if (s.status === "completed") {
            loadMeta(jobId);
            loadPreviews(jobId);
            if (autoDownload && downloadedRef.current !== jobId) {
              downloadedRef.current = jobId;
              downloadResult(jobId);
            }
          }
        }
      } catch {
        /* keep polling */
      }
    };
    tick();
    pollRef.current = setInterval(tick, 2000);
  }

  async function downloadResult(jobId) {
    try {
      const r = await fetch(api(`/api/v1/jobs/${jobId}/result`));
      if (!r.ok) return;
      const blob = await r.blob();
      triggerDownload(blob, `${jobId}_vista3d_segmentation.nii.gz`);
    } catch {
      /* ignore; manual button remains */
    }
  }

  async function downloadMetadata(jobId) {
    try {
      const r = await fetch(api(`/api/v1/jobs/${jobId}/metadata`));
      if (!r.ok) return;
      const text = JSON.stringify(await r.json(), null, 2);
      triggerDownload(new Blob([text], { type: "application/json" }), `${jobId}_metadata.json`);
    } catch {
      /* ignore */
    }
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  async function loadMeta(jobId) {
    const r = await fetch(api(`/api/v1/jobs/${jobId}/metadata`));
    if (r.ok) setMeta(await r.json());
  }

  async function loadPreviews(jobId) {
    const r = await fetch(api(`/api/v1/jobs/${jobId}/preview`));
    if (r.ok) {
      const body = await r.json();
      setPreviews((body.previews || []).map(abs));
    }
  }

  async function cancelOrDelete() {
    if (!job) return;
    const r = await fetch(api(`/api/v1/jobs/${job.job_id}`), { method: "DELETE" });
    if (r.ok) {
      const body = await r.json();
      if (body.action === "deleted") {
        setJob(null);
        setMeta(null);
        setPreviews([]);
      } else {
        startPolling(job.job_id);
      }
    }
  }

  return (
    <div className="app">
      <h1>VISTA-3D CT Segmentation</h1>
      <p className="sub">Self-hosted MONAI / NVIDIA VISTA-3D inference API.</p>
      <div className="warn">
        No authentication. Do not expose this endpoint to the public internet with patient
        data. See the README security note.
      </div>

      <HealthBar health={health} />

      <form className="card" onSubmit={submit}>
        <label>Unique API base URL (the secret /x/... URL)</label>
        <input
          type="text"
          value={apiBase}
          placeholder="http://SERVER_IP:8000/x/v3d_yourSecret"
          onChange={(e) => setApiBase(e.target.value)}
        />

        <label>CT scan (.nii, .nii.gz, or zipped DICOM .zip)</label>
        <input type="file" accept=".nii,.nii.gz,.gz,.zip" onChange={(e) => setFile(e.target.files[0])} />

        <div className="row">
          <div>
            <label>Mode</label>
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="automatic">automatic (label prompt)</option>
              <option value="interactive">interactive (point prompts)</option>
              <option value="segment_everything">segment everything</option>
            </select>
          </div>
          <div>
            <label>Priority (higher runs first)</label>
            <input type="text" value={priority} onChange={(e) => setPriority(e.target.value)} />
          </div>
        </div>

        {showLabel && (
          <>
            <label>Label prompt (JSON list of class IDs)</label>
            <textarea value={labelPrompt} placeholder="[1,3,4]"
                      onChange={(e) => setLabelPrompt(e.target.value)} />
            <div className="hint">liver=1, spleen=3, pancreas=4, right kidney=5, aorta=6, heart=115</div>
          </>
        )}

        {showPoints && (
          <div className="row">
            <div>
              <label>Points (JSON [x,y,z], original image space)</label>
              <textarea value={points} placeholder="[[138,245,18],[271,343,27]]"
                        onChange={(e) => setPoints(e.target.value)} />
            </div>
            <div>
              <label>Point labels (1=fg, 0=bg, -1=ignore)</label>
              <textarea value={pointLabels} placeholder="[1,0]"
                        onChange={(e) => setPointLabels(e.target.value)} />
            </div>
          </div>
        )}

        {mode === "segment_everything" && (
          <div className="hint">Segments all 117 supported classes. Slower and more VRAM-intensive.</div>
        )}

        <div className="row">
          <div>
            <label>Resample spacing (JSON, mm)</label>
            <textarea value={spacing} onChange={(e) => setSpacing(e.target.value)} />
            <div className="hint">Default [1.5,1.5,1.5]; [-1,-1,-1] = original resolution</div>
          </div>
          <div>
            <label>Options</label>
            <div style={{ marginTop: 8 }}>
              <input type="checkbox" checked={genPreview} onChange={(e) => setGenPreview(e.target.checked)} />{" "}
              generate preview slices
            </div>
            <div style={{ marginTop: 6 }}>
              <input type="checkbox" checked={autoDownload} onChange={(e) => setAutoDownload(e.target.checked)} />{" "}
              auto-download result on completion
            </div>
          </div>
        </div>

        <button type="submit" disabled={submitting}>
          {submitting ? "Submitting…" : "Submit segmentation job"}
        </button>
        {error && <div className="err">Error: {error}</div>}
      </form>

      {job && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>
            Job <span className="mono">{job.job_id}</span>{" "}
            <span className={`status-pill ${job.status}`}>{job.status}</span>
          </h3>
          <div className="kv">
            <div>Mode</div><div>{job.mode}</div>
            <div>GPU</div><div>{job.gpu ?? "—"}</div>
            <div>Worker</div><div className="mono">{job.worker_id || "—"}</div>
            <div>Runtime</div><div>{job.runtime_seconds ? `${job.runtime_seconds.toFixed(1)} s` : "—"}</div>
            <div>Peak GPU mem</div><div>{job.peak_memory_mb ? `${job.peak_memory_mb} MB` : "—"}</div>
            <div>Created</div><div>{job.created_at || "—"}</div>
            <div>Completed</div><div>{job.completed_at || "—"}</div>
          </div>
          {job.status === "failed" && <div className="err">{job.error_message}</div>}
          {job.callback_status && job.callback_status !== "none" && (
            <div className="kv" style={{ marginTop: 4 }}>
              <div>Callback</div>
              <div>
                <span className={`status-pill ${job.callback_status === "delivered" ? "completed" : job.callback_status === "failed" ? "failed" : "queued"}`}>
                  {job.callback_status}
                </span>
                {job.callback_last_status_code ? ` (HTTP ${job.callback_last_status_code})` : ""}
                {job.callback_error ? ` — ${job.callback_error}` : ""}
              </div>
            </div>
          )}
          <div style={{ marginTop: 12, display: "flex", gap: 10, flexWrap: "wrap" }}>
            {job.status === "completed" && (
              <button type="button" onClick={() => downloadResult(job.job_id)}>
                Download segmentation (.nii.gz)
              </button>
            )}
            {job.status === "completed" && (
              <button type="button" className="secondary" onClick={() => downloadMetadata(job.job_id)}>
                Download metadata (.json)
              </button>
            )}
            <button type="button" className="secondary" onClick={cancelOrDelete}>
              {["queued", "running"].includes(job.status) ? "Cancel job" : "Delete job"}
            </button>
          </div>
        </div>
      )}

      {meta && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Result metadata</h3>
          <div className="kv">
            <div>Model</div><div>{meta.model_name} {meta.model_version}</div>
            <div>Input filename</div><div>{meta.input_filename}</div>
            <div>Input shape</div><div className="mono">{JSON.stringify(meta.input_shape)}</div>
            <div>Input spacing</div><div className="mono">{JSON.stringify(meta.input_spacing)}</div>
            <div>Output shape</div><div className="mono">{JSON.stringify(meta.output_shape)}</div>
            <div>Output labels</div><div className="mono">{JSON.stringify(meta.output_labels)}</div>
            <div>Label prompt</div><div className="mono">{JSON.stringify(meta.label_prompt)}</div>
            <div>MONAI / Torch / CUDA</div>
            <div className="mono">{meta.versions?.monai} / {meta.versions?.torch} / {meta.versions?.cuda}</div>
            <div>Output files</div><div className="mono">{(meta.output_files || []).join("\n") || "—"}</div>
          </div>
        </div>
      )}

      {previews.length > 0 && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Preview slices</h3>
          <div className="previews">
            {previews.map((src) => (
              <img key={src} src={src} alt="preview slice" />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function HealthBar({ health }) {
  if (!health) return <div className="health">Backend: <b>unreachable</b></div>;
  return (
    <div className="health">
      Backend: <b>{health.status}</b> · DB: <b>{health.database}</b> · CUDA: <b>{String(health.cuda_available)}</b> ·
      GPUs: <b>{health.gpu_count}</b> · model loaded: <b>{String(health.model_loaded)}</b> · queue:{" "}
      <b>{health.queue_depth}</b> · active/done/failed: <b>{health.active_jobs}/{health.completed_jobs}/{health.failed_jobs}</b>
      {health.gpus?.length > 0 && (
        <span> · {health.gpus.map((g) => `GPU${g.index} ${g.free_memory_mb}/${g.total_memory_mb}MB`).join(", ")}</span>
      )}
    </div>
  );
}
