import csv
import http.server
import json
import socketserver
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

PORT = 8501
BASE_DIR = Path(__file__).resolve().parent


def read_runs():
    hist = BASE_DIR / "runs_history.csv"
    if not hist.exists():
        return []
    with hist.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json_safe(rel_path):
    p = BASE_DIR / rel_path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def fetch_minio_summary():
    try:
        import boto3
    except ImportError:
        return {"connected": False, "error": "boto3 not installed", "prefixes": {}}

    pf = subprocess.Popen(
        ["kubectl", "port-forward", "svc/minio-service", "9000:9000", "-n", "kubeflow"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(2.0)
        s3 = boto3.client(
            "s3",
            endpoint_url="http://127.0.0.1:9000",
            aws_access_key_id="minio",
            aws_secret_access_key="minio123",
        )
        bucket = "mlpipeline"
        prefixes = {}
        for tag in ["latest", "exp1-lat32-lr005", "exp2-lat16-lr008"]:
            resp = s3.list_objects_v2(
                Bucket=bucket,
                Prefix=f"v2/artifacts/mnist-autoencoder-pipeline/{tag}/",
            )
            keys = [o["Key"].split("/")[-1] for o in resp.get("Contents", [])]
            prefixes[tag] = keys
        return {"connected": True, "bucket": bucket, "prefixes": prefixes}
    except Exception as e:
        return {"connected": False, "error": str(e), "prefixes": {}}
    finally:
        pf.terminate()
        try:
            pf.wait(timeout=2)
        except Exception:
            pf.kill()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_str):
        body = html_str.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            local_files = sorted(
                [p.name for p in (BASE_DIR / "local_artifacts").iterdir() if p.is_file()]
            ) if (BASE_DIR / "local_artifacts").exists() else []

            model_data = read_json_safe("local_artifacts/model.json")
            model_meta = None
            if isinstance(model_data, dict):
                model_meta = {
                    k: v for k, v in model_data.items()
                    if not k.startswith(("w_", "b_"))
                }

            self._send_json({
                "runs": read_runs(),
                "local_files": local_files,
                "confusion": read_json_safe("local_artifacts/confusion.json"),
                "summary": read_json_safe("local_artifacts/run_summary.json"),
                "comparison": read_json_safe("local_artifacts/comparison_latest.json"),
                "model_meta": model_meta,
            })
            return

        if parsed.path == "/api/minio":
            self._send_json(fetch_minio_summary())
            return

        self._send_html(HTML_PAGE)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/run":
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            cfg = json.loads(raw_body or "{}")
            tag = str(cfg.get("tag") or "exp-ui")
            lr = str(cfg.get("lr") or "0.05")
            lat = str(cfg.get("latent_dim") or "32")
            bs = str(cfg.get("batch_size") or "64")
            upload = bool(cfg.get("upload_minio", True))

            cmd = [
                sys.executable,
                str(BASE_DIR / "run_pipeline.py"),
                "--tag", tag,
                "--lr", lr,
                "--latent-dim", lat,
                "--batch-size", bs,
            ]
            if upload:
                cmd.append("--upload-minio")

            proc = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True)
            self._send_json({
                "ok": proc.returncode == 0,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            })
            return

        self._send_json({"error": "Not found"}, status=404)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MNIST Autoencoder MLOps Dashboard</title>
<style>
  :root {
    --bg: #0f172a;
    --card: #1e293b;
    --card2: #0b1220;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --border: #334155;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 24px;
  }
  .container { max-width: 1180px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 1.5rem; }
  .badge {
    background: rgba(56,189,248,0.15); color: var(--accent); border: 1px solid rgba(56,189,248,0.35);
    padding: 4px 12px; border-radius: 999px; font-size: 0.85rem;
  }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 20px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 20px;
  }
  .kpi-title { color: var(--muted); font-size: 0.85rem; margin-bottom: 6px; }
  .kpi-val { font-size: 1.45rem; font-weight: 700; color: var(--accent); }
  table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 10px 8px; text-align: center; }
  th { color: var(--muted); background: var(--card2); }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: end; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 0.82rem; color: var(--muted); }
  input {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; width: 150px;
  }
  button {
    background: var(--accent); color: #062033; font-weight: 700; border: none;
    border-radius: 8px; padding: 9px 16px; cursor: pointer;
  }
  button.secondary { background: #334155; color: var(--text); }
  pre {
    background: var(--card2); padding: 12px; border-radius: 8px; overflow-x: auto;
    font-size: 0.82rem; color: #cbd5e1; max-height: 220px;
  }
  .pill {
    display: inline-block; background: var(--card2); border: 1px solid var(--border);
    padding: 4px 8px; border-radius: 6px; margin: 3px; font-size: 0.8rem;
  }
  .ok { color: var(--ok); }
  .chart-wrap { background: #f8fafc; border-radius: 10px; padding: 10px; overflow-x: auto; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>MNIST Autoencoder MLOps Dashboard</h1>
      <div style="color:var(--muted); font-size:0.9rem; margin-top:4px;">
        One-Class Focus (Digit 0) + Pipeline Graph + Parallel Coordinates + MinIO Artifacts
      </div>
    </div>
    <span class="badge">KFP v2 + Katib Style + MinIO + Local Runner</span>
  </header>

  <div class="grid" id="kpis"></div>

  <div class="card">
    <h2 style="margin-top:0; font-size:1.1rem;">Pipeline Execution Graph (load_data &rarr; preprocess &rarr; train &rarr; evaluate)</h2>
    <div class="chart-wrap" id="pipeline-graph"></div>
  </div>

  <div class="card">
    <h2 style="margin-top:0; font-size:1.1rem;">Hyperparameter Parallel Coordinates (Katib Style)</h2>
    <div class="chart-wrap" id="parallel-chart"></div>
  </div>

  <div class="card">
    <h2 style="margin-top:0; font-size:1.1rem;">Run New Experiment</h2>
    <div class="controls">
      <label>Tag
        <input id="tag" value="exp3-lat24-lr003" />
      </label>
      <label>Learning Rate (lr)
        <input id="lr" value="0.03" />
      </label>
      <label>Latent Dim
        <input id="lat" value="24" />
      </label>
      <label>Batch Size
        <input id="bs" value="64" />
      </label>
      <button onclick="runExp()">Run &amp; Upload to MinIO</button>
      <button class="secondary" onclick="loadMinio()">Refresh MinIO Status</button>
    </div>
    <pre id="run-log" style="margin-top:12px;">Ready to run...</pre>
  </div>

  <div class="card">
    <h2 style="margin-top:0; font-size:1.1rem;">Runs History</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Tag</th><th>lr</th><th>latent_dim</th><th>batch_size</th>
            <th>val_loss</th><th>recon_mse</th><th>accuracy</th><th>timestamp_utc</th>
          </tr>
        </thead>
        <tbody id="runs-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="grid" style="grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));">
    <div class="card">
      <h2 style="margin-top:0; font-size:1.1rem;">Local Artifacts (local_artifacts)</h2>
      <div id="local-files"></div>
      <h3 style="font-size:0.95rem; margin-top:14px;">Model Metadata (model.json)</h3>
      <pre id="model-meta">-</pre>
    </div>

    <div class="card">
      <h2 style="margin-top:0; font-size:1.1rem;">MinIO Storage Status (mlpipeline)</h2>
      <div id="minio-box">Click "Refresh MinIO Status" or wait for load...</div>
    </div>
  </div>

  <div class="card">
    <h2 style="margin-top:0; font-size:1.1rem;">Confusion Matrix (0..9)</h2>
    <div style="overflow-x:auto;" id="conf-box"></div>
  </div>
</div>

<script>
function renderPipelineGraph(hasArtifacts) {
  const stColor = hasArtifacts ? '#16a34a' : '#2563eb';
  const badgeMark = hasArtifacts ? '&#10003;' : '&#9679;';
  const stages = [
    { name: 'load_data', art: 'raw_data', x: 560, y: 45 },
    { name: 'preprocess', art: 'processed', x: 420, y: 125 },
    { name: 'train', art: 'model / metrics', x: 280, y: 205 },
    { name: 'evaluate', art: 'confusion / metrics', x: 140, y: 285 },
  ];

  let svg = `<svg viewBox="0 0 820 350" width="100%" height="300" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
      </marker>
    </defs>
    <line x1="560" y1="67" x2="420" y2="103" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)" />
    <line x1="420" y1="147" x2="280" y2="183" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)" />
    <line x1="280" y1="227" x2="140" y2="263" stroke="#64748b" stroke-width="1.8" marker-end="url(#arr)" />
  `;

  stages.forEach((s) => {
    svg += `
      <g transform="translate(${s.x}, ${s.y})">
        <rect x="-85" y="-18" width="170" height="36" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" />
        <rect x="-77" y="-8" width="16" height="16" rx="3" fill="#eff6ff" stroke="#3b82f6" />
        <text x="-52" y="5" font-size="12" font-weight="600" fill="#0f172a">${s.name}</text>
        <circle cx="70" cy="0" r="8" fill="${stColor}" />
        <text x="70" y="4" font-size="10" font-weight="700" fill="#ffffff" text-anchor="middle">${badgeMark}</text>
      </g>
      <g transform="translate(${s.x + 150}, ${s.y + 26})">
        <rect x="-58" y="-13" width="116" height="26" rx="5" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.2" />
        <text x="0" y="4" font-size="10.5" fill="#78350f" text-anchor="middle">${s.art}</text>
      </g>
      <line x1="${s.x + 85}" y1="${s.y}" x2="${s.x + 92}" y2="${s.y + 26}" stroke="#94a3b8" stroke-width="1.3" />
    `;
  });

  svg += `</svg>`;
  document.getElementById('pipeline-graph').innerHTML = svg;
}

function renderParallelChart(runs) {
  const container = document.getElementById('parallel-chart');
  const numericRuns = runs.map((r, idx) => ({
    tag: r.tag || `run-${idx + 1}`,
    lr: parseFloat(r.lr) || 0,
    latent_dim: parseFloat(r.latent_dim) || 0,
    batch_size: parseFloat(r.batch_size) || 0,
    val_loss: parseFloat(r.val_loss) || 0,
    recon_mse: parseFloat(r.reconstruction_mse || r.val_loss) || 0,
    acc: parseFloat(r.latent_nearest_centroid_acc) || 0,
  })).filter(r => !Number.isNaN(r.acc));

  if (!numericRuns.length) {
    container.innerHTML = '<div style="color:#475569; padding:12px;">No experiment metrics available yet.</div>';
    return;
  }

  const axes = [
    { key: 'lr', label: 'lr' },
    { key: 'latent_dim', label: 'latent_dim' },
    { key: 'batch_size', label: 'batch_size' },
    { key: 'val_loss', label: 'val_loss' },
    { key: 'recon_mse', label: 'recon_mse' },
    { key: 'acc', label: 'acc' },
  ];

  const w = 980, h = 290;
  const padL = 70, padR = 110, padT = 46, padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const ranges = {};
  axes.forEach(a => {
    const vals = numericRuns.map(r => r[a.key]);
    let min = Math.min(...vals), max = Math.max(...vals);
    if (min === max) { min -= 0.1; max += 0.1; }
    ranges[a.key] = { min, max };
  });

  const palette = ['#7c3aed', '#dc2626', '#f59e0b', '#eab308', '#16a34a', '#0284c7'];

  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="280" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="katibGrad" x1="0" y1="1" x2="0" y2="0">
        <stop offset="0%" stop-color="#311068" />
        <stop offset="45%" stop-color="#b63679" />
        <stop offset="80%" stop-color="#fb8861" />
        <stop offset="100%" stop-color="#fcfdbf" />
      </linearGradient>
    </defs>
  `;

  axes.forEach((a, idx) => {
    const x = padL + (idx * plotW) / (axes.length - 1);
    const { min, max } = ranges[a.key];
    svg += `
      <line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="#94a3b8" stroke-width="1.5" />
      <text x="${x}" y="${padT - 14}" font-size="11" font-weight="700" fill="#0f172a" text-anchor="middle">${a.label}</text>
      <text x="${x - 4}" y="${padT + 8}" font-size="9.5" fill="#475569" text-anchor="end">${max.toFixed(4)}</text>
      <text x="${x - 4}" y="${padT + plotH}" font-size="9.5" fill="#475569" text-anchor="end">${min.toFixed(4)}</text>
    `;
  });

  numericRuns.forEach((r, rIdx) => {
    const pts = axes.map((a, idx) => {
      const x = padL + (idx * plotW) / (axes.length - 1);
      const { min, max } = ranges[a.key];
      const norm = (r[a.key] - min) / (max - min);
      const y = padT + plotH - norm * plotH;
      return `${x},${y.toFixed(1)}`;
    }).join(' ');
    const color = palette[rIdx % palette.length];
    svg += `<polyline fill="none" stroke="${color}" stroke-width="2.4" opacity="0.9" points="${pts}" />`;
  });

  const barX = w - 72;
  svg += `
    <rect x="${barX}" y="${padT}" width="16" height="${plotH}" rx="3" fill="url(#katibGrad)" stroke="#cbd5e1" />
    <text x="${barX + 24}" y="${padT + 10}" font-size="10" fill="#0f172a">High</text>
    <text x="${barX + 24}" y="${padT + plotH}" font-size="10" fill="#0f172a">Low</text>
  `;

  svg += `</svg>`;
  container.innerHTML = svg;
}

async function refreshState() {
  const res = await fetch('/api/state');
  const data = await res.json();
  const runs = data.runs || [];
  const last = runs[runs.length - 1] || {};

  renderPipelineGraph((data.local_files || []).length > 0);
  renderParallelChart(runs);

  document.getElementById('kpis').innerHTML = `
    <div class="card" style="margin:0;"><div class="kpi-title">Total Runs</div><div class="kpi-val">${runs.length}</div></div>
    <div class="card" style="margin:0;"><div class="kpi-title">Latest Accuracy</div><div class="kpi-val">${last.latent_nearest_centroid_acc || '-'}</div></div>
    <div class="card" style="margin:0;"><div class="kpi-title">Latest Validation Loss</div><div class="kpi-val">${last.val_loss || '-'}</div></div>
    <div class="card" style="margin:0;"><div class="kpi-title">Latest Reconstruction MSE</div><div class="kpi-val">${last.reconstruction_mse || '-'}</div></div>
  `;

  document.getElementById('runs-tbody').innerHTML = runs.map(r => `
    <tr>
      <td><strong>${r.tag || ''}</strong></td>
      <td>${r.lr || ''}</td>
      <td>${r.latent_dim || ''}</td>
      <td>${r.batch_size || ''}</td>
      <td>${r.val_loss || ''}</td>
      <td>${r.reconstruction_mse || '-'}</td>
      <td class="ok"><strong>${r.latent_nearest_centroid_acc || ''}</strong></td>
      <td style="color:var(--muted); font-size:0.78rem;">${r.timestamp_utc || ''}</td>
    </tr>
  `).join('');

  const lf = data.local_files || [];
  document.getElementById('local-files').innerHTML = lf.length
    ? lf.map(f => `<span class="pill">${f}</span>`).join('')
    : '<span style="color:var(--muted)">No files found</span>';

  document.getElementById('model-meta').textContent = data.model_meta
    ? JSON.stringify(data.model_meta, null, 2)
    : 'Not available';

  const conf = data.confusion;
  if (conf && Array.isArray(conf.matrix)) {
    const labels = conf.labels || conf.matrix.map((_, i) => String(i));
    let html = '<table><thead><tr><th>True \\ Pred</th>' + labels.map(l => `<th>${l}</th>`).join('') + '</tr></thead><tbody>';
    conf.matrix.forEach((row, i) => {
      html += `<tr><th>${labels[i]}</th>` + row.map((v, j) => {
        const style = (i === j && v > 0) ? 'style="background:rgba(34,197,94,0.2); font-weight:700;"' : '';
        return `<td ${style}>${v}</td>`;
      }).join('') + '</tr>';
    });
    html += '</tbody></table>';
    document.getElementById('conf-box').innerHTML = html;
  } else {
    document.getElementById('conf-box').innerHTML = '<span style="color:var(--muted)">No confusion matrix available</span>';
  }
}

async function loadMinio() {
  document.getElementById('minio-box').innerHTML = 'Connecting to MinIO...';
  const res = await fetch('/api/minio');
  const m = await res.json();
  if (!m.connected) {
    document.getElementById('minio-box').innerHTML = `<div style="color:var(--warn)">Connection error: ${m.error || 'Unknown'}</div>`;
    return;
  }
  const prefixes = m.prefixes || {};
  let html = `<div class="ok" style="margin-bottom:8px;">Connected to Bucket: <strong>${m.bucket}</strong></div>`;
  for (const [k, files] of Object.entries(prefixes)) {
    html += `<div style="margin-bottom:10px;"><div><strong>${k}</strong> (${files.length}):</div>` +
      (files.length ? files.map(f => `<span class="pill">${f}</span>`).join('') : '<span style="color:var(--muted)">Empty</span>') +
      '</div>';
  }
  document.getElementById('minio-box').innerHTML = html;
}

async function runExp() {
  const logEl = document.getElementById('run-log');
  logEl.textContent = 'Running pipeline and uploading artifacts...';
  const payload = {
    tag: document.getElementById('tag').value.trim(),
    lr: parseFloat(document.getElementById('lr').value),
    latent_dim: parseInt(document.getElementById('lat').value, 10),
    batch_size: parseInt(document.getElementById('bs').value, 10),
    upload_minio: true,
  };
  const res = await fetch('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  logEl.textContent = (out.stdout || '') + (out.stderr ? '\n' + out.stderr : '');
  await refreshState();
  await loadMinio();
}

refreshState();
loadMinio();
</script>
</body>
</html>
"""


def main():
    with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"Dashboard running at http://127.0.0.1:{PORT} (and http://localhost:{PORT})")
        print("Press Ctrl+C in terminal to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard stopped.")


if __name__ == "__main__":
    main()
