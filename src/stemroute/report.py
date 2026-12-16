"""Self-contained interactive HTML report generator for StemRoute (`stemroute report`).

Produces an offline-ready web report (zero external CDN dependencies) styled in
an editorial Morandi palette with:
  - Run KPI summary cards
  - Searchable perturbation target table with Shared (S) vs. Orthogonal (S^perp) energy split
  - Interactive per-target Top Up/Down-Regulated gene bar explorer
  - Learned Conservation Gate (alpha_g) histogram & SWPC spectral gain curve gamma(k)
  - Interactive Single-Cell OT-CFM PCA cloud overlay (control x_0 vs. perturbed P_p)
"""

from __future__ import annotations

import functools
import http.server
import json
import logging
import socketserver
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger("stemroute")


def generate_html_report(
    project_dir: Path,
    out_dir: Optional[Path] = None,
    top_k: int = 10,
) -> Path:
    """Build `stemroute_report.html` from a completed StemRoute project directory."""
    project_dir = Path(project_dir)
    report_dir = Path(out_dir) if out_dir is not None else (project_dir / "stage5_report")
    report_dir.mkdir(parents=True, exist_ok=True)

    pred_npz = project_dir / "stage3_predictions" / "predicted_shifts.npz"
    if not pred_npz.exists():
        raise FileNotFoundError(f"Predictions file not found at {pred_npz}. Run `predict` or `quick-mode` first.")

    pr = np.load(pred_npz, allow_pickle=True)
    targets = [str(t) for t in pr["targets"]]
    gene_names = [str(g) for g in pr["gene_names"]]
    pred_delta = np.asarray(pr["pred_delta"], dtype=np.float32)
    pred_s = np.asarray(pr["pred_shared"], dtype=np.float32)
    pred_p = np.asarray(pr["pred_orthogonal"], dtype=np.float32)
    alpha_g = np.asarray(pr["conservation_gate"], dtype=np.float32)
    swpc_gain = np.asarray(pr["swpc_gain"], dtype=np.float32) if "swpc_gain" in pr else np.ones(16, dtype=np.float32)

    # Optional Stage 2 checkpoint metrics
    router_ckpt = project_dir / "stage2_router" / "stemroute_dsr_ogd.pt"
    val_rmse_str = "N/A"
    basis_rank = int(len(swpc_gain))
    if router_ckpt.exists():
        ck = torch.load(router_ckpt, map_location="cpu", weights_only=False)
        if ck.get("val_rmse") is not None:
            val_rmse_str = f"{float(ck['val_rmse']):.4f}"
        if "vt_shared" in ck:
            basis_rank = int(ck["vt_shared"].shape[0])

    # Optional Stage 4 single-cell OT-CFM clouds
    cloud_npz = project_dir / "stage4_flow_ot" / "sampled_singlecell_clouds.npz"
    demo_npz = project_dir / "demo_input.npz"
    prepared_npz = project_dir / "stage0_prepared" / "prepared_bundle.npz"
    ctrl_xy: List[List[float]] = []
    pert_xy_map: Dict[str, List[List[float]]] = {}
    n_cells_sampled = 0

    src_sc = prepared_npz if prepared_npz.exists() else (demo_npz if demo_npz.exists() else None)
    if src_sc is not None:
        sd = np.load(src_sc, allow_pickle=True)
        if "ctrl_pca" in sd:
            c2 = np.asarray(sd["ctrl_pca"], dtype=np.float32)[:200, :2]
            ctrl_xy = [[round(float(x), 4), round(float(y), 4)] for x, y in c2]

    if cloud_npz.exists():
        cd = np.load(cloud_npz, allow_pickle=True)
        c_tgts = [str(t) for t in cd["targets"]]
        c_pca = np.asarray(cd["perturbed_pca"], dtype=np.float32)
        n_cells_sampled = int(c_pca.shape[1])
        for ti, tgt in enumerate(c_tgts):
            pts = c_pca[ti, :200, :2]
            pert_xy_map[tgt] = [[round(float(x), 4), round(float(y), 4)] for x, y in pts]

    # Build per-target interactive JSON payload
    target_records = []
    for i, tgt in enumerate(targets):
        v = pred_delta[i]
        e_s = float(np.sum(pred_s[i] ** 2))
        e_p = float(np.sum(pred_p[i] ** 2))
        e_tot = max(e_s + e_p, 1e-12)
        up_idx = np.argsort(-v)[:top_k]
        dn_idx = np.argsort(v)[:top_k]
        target_records.append(
            {
                "target": tgt,
                "l2": round(float(np.linalg.norm(v)), 4),
                "shared_pct": round(100.0 * e_s / e_tot, 1),
                "orth_pct": round(100.0 * e_p / e_tot, 1),
                "up": [[gene_names[j], round(float(v[j]), 4)] for j in up_idx],
                "dn": [[gene_names[j], round(float(v[j]), 4)] for j in dn_idx],
            }
        )
    target_records.sort(key=lambda r: -r["l2"])

    # Histogram of learned conservation gate alpha_g
    hist_counts, hist_edges = np.histogram(alpha_g, bins=16, range=(0.0, 1.0))
    payload = {
        "project": project_dir.name,
        "n_targets": len(targets),
        "n_genes": len(gene_names),
        "basis_rank": basis_rank,
        "val_rmse": val_rmse_str,
        "n_cells": n_cells_sampled,
        "targets": target_records,
        "alpha_hist": {"counts": [int(c) for c in hist_counts], "edges": [round(float(e), 3) for e in hist_edges]},
        "swpc": [round(float(g), 4) for g in swpc_gain],
        "ctrl_xy": ctrl_xy,
        "pert_xy": pert_xy_map,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>StemRoute Report — {project_dir.name}</title>
<style>
  :root {{
    --bg: #FAF9F5;
    --card: #FFFFFF;
    --olive-bg: #F5F4EA;
    --olive-acc: #8F8760;
    --clay-bg: #F9F2EE;
    --clay-acc: #D69A84;
    --mist: #87ACD0;
    --sage: #8BBBA4;
    --border: #D9DFE6;
    --ink: #111827;
    --muted: #4B5563;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 32px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.45;
  }}
  header {{
    display: flex; align-items: baseline; justify-content: space-between;
    border-bottom: 1.5px solid var(--border); padding-bottom: 14px; margin-bottom: 22px;
  }}
  header h1 {{ margin: 0; font-size: 22px; font-weight: 600; letter-spacing: -0.01em; }}
  header span {{ font-size: 13px; color: var(--muted); }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px;
  }}
  .kpi .lbl {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 600; margin-top: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; margin-bottom: 18px; }}
  @media (max-width: 960px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px;
  }}
  .panel h2 {{ margin: 0 0 10px 0; font-size: 15px; font-weight: 600; }}
  .controls {{ display: flex; gap: 10px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }}
  input, select {{
    padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px;
    font-size: 13px; background: #fff; color: var(--ink);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid #EEF1F5; }}
  th {{ background: var(--olive-bg); font-weight: 600; }}
  tr.row-btn {{ cursor: pointer; }}
  tr.row-btn:hover {{ background: #F5F8FC; }}
  tr.row-btn.active {{ background: var(--clay-bg); }}
  .bar-track {{
    display: inline-flex; width: 110px; height: 10px; border-radius: 4px; overflow: hidden;
    background: #EAECEF; vertical-align: middle; margin-right: 6px;
  }}
  .bar-s {{ background: var(--mist); height: 100%; }}
  .bar-p {{ background: var(--clay-acc); height: 100%; }}
  .gene-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 8px; }}
  .g-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 5px; font-size: 12px; }}
  .g-name {{ width: 78px; font-weight: 500; overflow: hidden; text-overflow: ellipsis; }}
  .g-bar-wrap {{ flex: 1; background: #F1F4F8; height: 11px; border-radius: 3px; overflow: hidden; }}
  .g-bar-up {{ background: var(--clay-acc); height: 100%; }}
  .g-bar-dn {{ background: var(--mist); height: 100%; }}
  .g-val {{ width: 52px; text-align: right; font-variant-numeric: tabular-nums; }}
  canvas {{ width: 100%; height: 240px; border: 1px solid #EEF1F5; border-radius: 6px; background: #FCFDFE; }}
  .legend {{ display: flex; gap: 16px; font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}
</style>
</head>
<body>
<header>
  <h1>StemRoute Interactive Analysis Report</h1>
  <span>Project: <strong>{project_dir.name}</strong> &middot; Dual-Subspace OGD &amp; Sinkhorn OT-CFM</span>
</header>

<section class="kpis">
  <div class="kpi"><div class="lbl">Query Targets</div><div class="val" id="k-targets"></div></div>
  <div class="kpi"><div class="lbl">Readout Genes</div><div class="val" id="k-genes"></div></div>
  <div class="kpi"><div class="lbl">Shared Basis Rank</div><div class="val" id="k-rank"></div></div>
  <div class="kpi"><div class="lbl">Validation RMSE</div><div class="val" id="k-rmse"></div></div>
  <div class="kpi"><div class="lbl">OT-CFM Cells / Target</div><div class="val" id="k-cells"></div></div>
</section>

<section class="grid2">
  <div class="panel">
    <h2>Perturbation Targets (Shared S vs. Orthogonal S&perp; Energy)</h2>
    <div class="controls">
      <input id="search" type="text" placeholder="Filter targets..." />
      <span style="font-size:12px;color:#4B5563">Click a row to inspect predicted genes &amp; OT flow</span>
    </div>
    <div style="max-height:300px;overflow:auto;">
      <table>
        <thead><tr><th>Target</th><th>L2 Shift</th><th>Subspace Split (Blue: S &middot; Clay: S&perp;)</th></tr></thead>
        <tbody id="target-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2>Predicted Gene Shift Profile: <span id="sel-title"></span></h2>
    <div class="gene-cols">
      <div><strong style="font-size:12.5px">Top Upregulated</strong><div id="up-bars" style="margin-top:6px"></div></div>
      <div><strong style="font-size:12.5px">Top Downregulated</strong><div id="dn-bars" style="margin-top:6px"></div></div>
    </div>
  </div>
</section>

<section class="grid2">
  <div class="panel">
    <h2>Single-Cell OT-CFM Cloud (PC1 vs. PC2)</h2>
    <div class="controls">
      <label style="font-size:12.5px">Target:</label>
      <select id="sc-select"></select>
    </div>
    <canvas id="sc-canvas" width="540" height="250"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#87ACD0"></i>Control WT cells (x&#8320;)</span>
      <span><i class="dot" style="background:#D69A84"></i>Transported perturbed cells (P&#770;&#8346;)</span>
    </div>
  </div>

  <div class="panel">
    <h2>Learned Conservation Gate (&alpha;<sub>g</sub>) &amp; SWPC Spectral Gain (&gamma;<sub>k</sub>)</h2>
    <canvas id="diag-canvas" width="540" height="285"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#8BBBA4"></i>Per-gene conservation gate &alpha;<sub>g</sub> histogram (left)</span>
      <span><i class="dot" style="background:#8F8760"></i>SWPC mode gain &gamma;<sub>k</sub> across basis rank (right)</span>
    </div>
  </div>
</section>

<script>
const DATA = {json.dumps(payload)};
document.getElementById("k-targets").textContent = DATA.n_targets;
document.getElementById("k-genes").textContent = DATA.n_genes.toLocaleString();
document.getElementById("k-rank").textContent = DATA.basis_rank;
document.getElementById("k-rmse").textContent = DATA.val_rmse;
document.getElementById("k-cells").textContent = DATA.n_cells || "—";

let activeTarget = DATA.targets.length ? DATA.targets[0].target : null;

const scSelect = document.getElementById("sc-select");
DATA.targets.forEach(r => {{
  const opt = document.createElement("option");
  opt.value = r.target; opt.textContent = r.target;
  scSelect.appendChild(opt);
}});

function renderTable(filter = "") {{
  const tb = document.getElementById("target-tbody");
  tb.innerHTML = "";
  const q = filter.trim().toLowerCase();
  DATA.targets.filter(r => !q || r.target.toLowerCase().includes(q)).forEach(r => {{
    const tr = document.createElement("tr");
    tr.className = "row-btn" + (r.target === activeTarget ? " active" : "");
    tr.innerHTML = `<td><strong>${{r.target}}</strong></td><td>${{r.l2.toFixed(4)}}</td>` +
      `<td><span class="bar-track"><span class="bar-s" style="width:${{r.shared_pct}}%"></span><span class="bar-p" style="width:${{r.orth_pct}}%"></span></span>` +
      `<span>${{r.shared_pct}}% / ${{r.orth_pct}}%</span></td>`;
    tr.onclick = () => selectTarget(r.target);
    tb.appendChild(tr);
  }});
}}

function renderGeneBars(rec) {{
  document.getElementById("sel-title").textContent = rec ? rec.target : "—";
  const upDiv = document.getElementById("up-bars");
  const dnDiv = document.getElementById("dn-bars");
  upDiv.innerHTML = ""; dnDiv.innerHTML = "";
  if (!rec) return;
  const maxAbs = Math.max(1e-6, ...rec.up.map(x => Math.abs(x[1])), ...rec.dn.map(x => Math.abs(x[1])));
  rec.up.forEach(([g, v]) => {{
    const pct = Math.min(100, Math.abs(v) / maxAbs * 100);
    upDiv.innerHTML += `<div class="g-row"><span class="g-name">${{g}}</span><span class="g-bar-wrap"><div class="g-bar-up" style="width:${{pct}}%"></div></span><span class="g-val">${{v >= 0 ? "+" : ""}}${{v.toFixed(3)}}</span></div>`;
  }});
  rec.dn.forEach(([g, v]) => {{
    const pct = Math.min(100, Math.abs(v) / maxAbs * 100);
    dnDiv.innerHTML += `<div class="g-row"><span class="g-name">${{g}}</span><span class="g-bar-wrap"><div class="g-bar-dn" style="width:${{pct}}%"></div></span><span class="g-val">${{v >= 0 ? "+" : ""}}${{v.toFixed(3)}}</span></div>`;
  }});
}}

function drawSingleCell(tgt) {{
  const c = document.getElementById("sc-canvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const ctrl = DATA.ctrl_xy || [];
  const pert = (DATA.pert_xy && DATA.pert_xy[tgt]) ? DATA.pert_xy[tgt] : [];
  const all = ctrl.concat(pert);
  if (!all.length) {{
    ctx.fillStyle = "#4B5563"; ctx.font = "13px Arial";
    ctx.fillText("No Stage 4 OT-CFM clouds found for this run.", 24, 125);
    return;
  }}
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = 24;
  const sx = x => pad + (x - x0) / Math.max(x1 - x0, 1e-5) * (c.width - 2 * pad);
  const sy = y => c.height - pad - (y - y0) / Math.max(y1 - y0, 1e-5) * (c.height - 2 * pad);
  ctrl.forEach(([x, y]) => {{ ctx.fillStyle = "rgba(135,172,208,0.58)"; ctx.beginPath(); ctx.arc(sx(x), sy(y), 3.1, 0, 6.283); ctx.fill(); }});
  pert.forEach(([x, y]) => {{ ctx.fillStyle = "rgba(214,154,132,0.72)"; ctx.beginPath(); ctx.arc(sx(x), sy(y), 3.3, 0, 6.283); ctx.fill(); }});
}}

function drawDiagnostics() {{
  const c = document.getElementById("diag-canvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const mid = c.width / 2;
  // Left half: Conservation gate alpha_g histogram
  const counts = DATA.alpha_hist.counts;
  const maxC = Math.max(1, ...counts);
  const bw = (mid - 44) / counts.length;
  ctx.fillStyle = "#111827"; ctx.font = "12px Arial";
  ctx.fillText("Conservation gate distribution", 20, 20);
  counts.forEach((cnt, i) => {{
    const bh = (cnt / maxC) * (c.height - 64);
    ctx.fillStyle = "#8BBBA4";
    ctx.fillRect(22 + i * bw, c.height - 30 - bh, Math.max(2, bw - 2), bh);
  }});
  ctx.fillStyle = "#4B5563"; ctx.font = "11px Arial";
  ctx.fillText("0.0", 20, c.height - 12); ctx.fillText("1.0", mid - 34, c.height - 12);

  // Right half: SWPC gain curve gamma(k)
  const sw = DATA.swpc;
  ctx.fillStyle = "#111827"; ctx.font = "12px Arial";
  ctx.fillText("SWPC gain across basis rank k", mid + 20, 20);
  if (sw.length > 1) {{
    const yMin = Math.min(...sw) * 0.9, yMax = Math.max(...sw) * 1.1 + 1e-4;
    ctx.strokeStyle = "#8F8760"; ctx.lineWidth = 2.2; ctx.beginPath();
    sw.forEach((g, i) => {{
      const px = mid + 24 + (i / (sw.length - 1)) * (mid - 48);
      const py = c.height - 32 - ((g - yMin) / (yMax - yMin)) * (c.height - 68);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }});
    ctx.stroke();
  }}
}}

function selectTarget(tgt) {{
  activeTarget = tgt;
  scSelect.value = tgt;
  renderTable(document.getElementById("search").value);
  renderGeneBars(DATA.targets.find(r => r.target === tgt));
  drawSingleCell(tgt);
}}

document.getElementById("search").addEventListener("input", e => renderTable(e.target.value));
scSelect.addEventListener("change", e => selectTarget(e.target.value));
drawDiagnostics();
if (activeTarget) selectTarget(activeTarget);
</script>
</body>
</html>
"""
    out_html = report_dir / "stemroute_report.html"
    out_html.write_text(html, encoding="utf-8")
    logger.info("Stage 5 complete: generated interactive HTML report -> %s", out_html)
    return out_html


def serve_report(report_path: Path, port: int = 8765) -> None:
    """Serve a generated StemRoute HTML report directory locally (mirrors `gsmap report-view`)."""
    target = Path(report_path)
    serve_dir = target.parent if target.is_file() else target
    if not serve_dir.exists():
        raise FileNotFoundError(f"Report directory not found: {serve_dir}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    with socketserver.TCPServer(("127.0.0.1", int(port)), handler) as httpd:
        url = f"http://127.0.0.1:{port}/stemroute_report.html"
        logger.info("Serving StemRoute report at %s (Press Ctrl+C to stop)", url)
        print(f"StemRoute report available at: {url}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
