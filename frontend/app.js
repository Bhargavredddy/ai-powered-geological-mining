let currentReportId = null;
let uploadedCsvContext = null;

try {
  const savedCtx = sessionStorage.getItem("uploadedCsvContext");
  if (savedCtx) uploadedCsvContext = JSON.parse(savedCtx);
} catch (_) {}

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  loadHealthAndOverview();
  loadDatasetTable();
  updateCopilotCsvBadge();

  document.getElementById("globalSubsidiary").addEventListener("change", (e) => {
    const val = e.target.value;
    document.getElementById("repSubsidiary").value = val;
    loadHealthAndOverview();
    loadDatasetTable();
  });

  document.getElementById("reportForm").addEventListener("submit", handleGenerateReport);
  document.getElementById("gcvForm").addEventListener("submit", handleGcvPredict);
  document.getElementById("safetyForm").addEventListener("submit", handleSafetyPredict);
  document.getElementById("forecastForm").addEventListener("submit", handleForecast);
  document.getElementById("uploadForm").addEventListener("submit", handleCsvUpload);
  document.getElementById("copilotForm").addEventListener("submit", handleCopilot);
});

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || "API request failed");
  }
  return data;
}

async function loadHealthAndOverview() {
  const sub = document.getElementById("globalSubsidiary").value;
  try {
    const data = await apiJson(`/api/overview?subsidiary=${encodeURIComponent(sub)}`);
    const badge = document.getElementById("healthBadge");
    badge.textContent = `AI Models Ready | R² ${data.model_metrics.gcv_predictor.r2_score} | Safety Acc ${(data.model_metrics.safety_classifier.accuracy * 100).toFixed(0)}%`;

    document.getElementById("gcvMetricTag").textContent =
      `RF Regressor (R²=${data.model_metrics.gcv_predictor.r2_score}, MAE=${data.model_metrics.gcv_predictor.mae_kcal_kg})`;
    document.getElementById("safetyMetricTag").textContent =
      `RF Classifier (Acc=${(data.model_metrics.safety_classifier.accuracy * 100).toFixed(1)}%)`;

    renderOverviewKpis(data.kpis);
    renderProductionLineChart("prodChart", data.charts.production_trend);
    renderBarChart("gradeChart", data.charts.grade_distribution, "#f59e0b");
    renderScatterChart("scatterChart", data.charts.borehole_scatter);
    renderBarChart("riskChart", data.charts.risk_distribution, "#38bdf8");
    renderSubsidiaryCards(data.subsidiaries);
    renderAnomalies(data.model_metrics.anomaly_detector.flagged_boreholes);
  } catch (err) {
    document.getElementById("healthBadge").textContent = "Backend Error";
    console.error(err);
  }
}

function renderOverviewKpis(k) {
  const items = [
    { label: "Boreholes Logged", val: k.total_boreholes, sub: "Core & Proximate Data" },
    { label: "Mean Coal GCV", val: `${k.mean_gcv_kcal_kg}`, sub: "kcal/kg Calorific Value" },
    { label: "Mean Seam Thickness", val: `${k.mean_seam_thickness_m} m`, sub: "UNFC Resource Basis" },
    { label: `Coal Output (${k.latest_quarter})`, val: `${k.latest_coal_mt} MT`, sub: "Million Tonnes" },
    { label: "High/Critical Safety Alerts", val: k.critical_high_alerts, sub: "CMR 2017 + ML Risk" },
    { label: "Land Reclamation Rate", val: `${k.mean_reclamation_pct}%`, sub: "Eco-Restoration ESG" },
  ];
  document.getElementById("overviewKpis").innerHTML = items
    .map(
      (x) => `
      <div class="kpi-card">
        <div class="kpi-label">${x.label}</div>
        <div class="kpi-value">${x.val}</div>
        <div class="kpi-sub">${x.sub}</div>
      </div>`
    )
    .join("");
}

function renderSubsidiaryCards(subs) {
  const box = document.getElementById("subsidiaryCards");
  box.innerHTML = Object.entries(subs)
    .map(
      ([code, info]) => `
      <div class="sub-card" onclick="selectSubsidiary('${code}')">
        <h4>${code} — ${info.primary_coalfield}</h4>
        <p><strong>${info.name}</strong></p>
        <p>${info.hq} • ${info.role}</p>
      </div>`
    )
    .join("");
}

function selectSubsidiary(code) {
  document.getElementById("globalSubsidiary").value = code;
  document.getElementById("repSubsidiary").value = code;
  loadHealthAndOverview();
  loadDatasetTable();
}

/* Pure Offline SVG Chart Renderers */
function renderBarChart(containerId, countsObj, color) {
  const el = document.getElementById(containerId);
  const entries = Object.entries(countsObj);
  if (!entries.length) {
    el.innerHTML = `<p class="muted">No records available.</p>`;
    return;
  }
  const w = 520, h = 230, padL = 42, padB = 34, padT = 18, padR = 16;
  const maxVal = Math.max(...entries.map((e) => e[1]), 1);
  const bw = (w - padL - padR) / entries.length;

  const bars = entries
    .map(([label, val], i) => {
      const barH = ((h - padT - padB) * val) / maxVal;
      const x = padL + i * bw + bw * 0.16;
      const y = h - padB - barH;
      const rectW = Math.max(10, bw * 0.68);
      return `
        <rect x="${x}" y="${y}" width="${rectW}" height="${barH}" rx="4" fill="${color}" opacity="0.88" />
        <text x="${x + rectW / 2}" y="${y - 5}" text-anchor="middle" fill="#f1f5f9" font-size="11">${val}</text>
        <text x="${x + rectW / 2}" y="${h - 14}" text-anchor="middle" fill="#94a3b8" font-size="10">${label}</text>`;
    })
    .join("");

  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="230">${bars}</svg>`;
}

function renderProductionLineChart(containerId, rows) {
  const el = document.getElementById(containerId);
  if (!rows.length) {
    el.innerHTML = `<p class="muted">No operational records.</p>`;
    return;
  }
  const w = 540, h = 230, padL = 44, padB = 34, padT = 20, padR = 16;
  const maxVal = Math.max(...rows.map((r) => Math.max(r.coal_production_mt, r.overburden_mm3)), 1);
  const stepX = (w - padL - padR) / Math.max(1, rows.length - 1);

  const ptsCoal = rows
    .map((r, i) => `${padL + i * stepX},${h - padB - ((h - padT - padB) * r.coal_production_mt) / maxVal}`)
    .join(" ");
  const ptsOb = rows
    .map((r, i) => `${padL + i * stepX},${h - padB - ((h - padT - padB) * r.overburden_mm3) / maxVal}`)
    .join(" ");

  const labels = rows
    .map((r, i) =>
      i % 2 === 0
        ? `<text x="${padL + i * stepX}" y="${h - 12}" text-anchor="middle" fill="#94a3b8" font-size="10">${r.quarter}</text>`
        : ""
    )
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="230">
      <polyline fill="none" stroke="#10b981" stroke-width="2.5" points="${ptsCoal}" />
      <polyline fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="5,3" points="${ptsOb}" />
      ${labels}
      <text x="${padL}" y="14" fill="#10b981" font-size="11">● Coal (MT)</text>
      <text x="${padL + 95}" y="14" fill="#f59e0b" font-size="11">--- Overburden (Mm³)</text>
    </svg>`;
}

function renderScatterChart(containerId, rows) {
  const el = document.getElementById(containerId);
  if (!rows.length) {
    el.innerHTML = `<p class="muted">No borehole records.</p>`;
    return;
  }
  const w = 520, h = 230, padL = 48, padB = 32, padT = 16, padR = 16;
  const minAsh = 5, maxAsh = 60, minGcv = 2000, maxGcv = 7600;

  const dots = rows
    .map((r) => {
      const cx = padL + ((r.ash_pct - minAsh) / (maxAsh - minAsh)) * (w - padL - padR);
      const cy = h - padB - ((r.gcv_kcal_kg - minGcv) / (maxGcv - minGcv)) * (h - padT - padB);
      return `<circle cx="${cx}" cy="${cy}" r="3.6" fill="#38bdf8" opacity="0.75"><title>${r.borehole_id} (${r.subsidiary}): Ash ${r.ash_pct}%, GCV ${r.gcv_kcal_kg}</title></circle>`;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="230">
      <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#334155" />
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="#334155" />
      ${dots}
      <text x="${w / 2}" y="${h - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">Ash Content (%)</text>
      <text x="12" y="${h / 2}" transform="rotate(-90 12,${h / 2})" text-anchor="middle" fill="#94a3b8" font-size="10">GCV (kcal/kg)</text>
    </svg>`;
}

/* Report Generation */
async function handleGenerateReport(e) {
  e.preventDefault();
  const payload = {
    report_type: document.getElementById("repType").value,
    subsidiary: document.getElementById("repSubsidiary").value,
    prepared_by: document.getElementById("repAuthor").value,
    include_ai_forecast: document.getElementById("repIncludeAI").checked,
    custom_notes: document.getElementById("repNotes").value || null,
    llm_api_key: document.getElementById("repApiKey").value || null,
  };
  const preview = document.getElementById("reportPreview");
  preview.innerHTML = `<p class="muted">Compiling CMPDI/CIL data, running ML analytics, and generating report...</p>`;
  try {
    const rep = await apiJson("/api/reports/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    currentReportId = rep.report_id;
    document.getElementById("exportActions").style.display = "flex";
    renderReportPreview(rep);
  } catch (err) {
    preview.innerHTML = `<p style="color:#ef4444">Error: ${err.message}</p>`;
  }
}

function renderReportPreview(rep) {
  const kpiHtml = Object.entries(rep.kpis)
    .map(([k, v]) => `<div class="kpi-card"><div class="kpi-label">${k}</div><div class="kpi-value" style="font-size:1.15rem">${v}</div></div>`)
    .join("");

  const sectionsHtml = rep.sections
    .map((sec) => {
      const tbl = sec.table && sec.table.length ? renderHtmlTable(sec.table) : "";
      return `
        <div class="report-section">
          <h4>${sec.heading}</h4>
          <p>${sec.narrative || ""}</p>
          ${tbl}
        </div>`;
    })
    .join("");

  const recsHtml = rep.recommendations.map((r) => `<li>${r}</li>`).join("");

  document.getElementById("reportPreview").innerHTML = `
    <div class="report-doc-header">
      <h2>${rep.title}</h2>
      <div class="report-meta">ID: ${rep.report_id} • Prepared By: ${rep.prepared_by} • ${rep.generated_at} • Engine: ${rep.narrative_source}</div>
    </div>
    <h4>Executive Summary</h4>
    <p style="margin-bottom:14px">${rep.executive_summary}</p>
    <div class="kpi-grid">${kpiHtml}</div>
    ${sectionsHtml}
    <div class="report-section">
      <h4>Actionable Engineering &amp; Compliance Recommendations</h4>
      <ul style="padding-left:20px;margin-top:6px">${recsHtml}</ul>
    </div>`;
}

function downloadReport(fmt) {
  if (!currentReportId) return;
  window.location.href = `/api/reports/${currentReportId}/download/${fmt}`;
}

/* ML Lab Handlers */
async function handleGcvPredict(e) {
  e.preventDefault();
  const payload = {
    moisture_pct: parseFloat(document.getElementById("gcvMoist").value),
    ash_pct: parseFloat(document.getElementById("gcvAsh").value),
    volatile_matter_pct: parseFloat(document.getElementById("gcvVM").value),
    depth_m: parseFloat(document.getElementById("gcvDepth").value),
    seam_thickness_m: parseFloat(document.getElementById("gcvThick").value),
  };
  const res = await apiJson("/api/predict/gcv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  document.getElementById("gcvResult").innerHTML = `
    <strong>Predicted GCV (RandomForest):</strong> ${res.predicted_gcv_kcal_kg} kcal/kg
    &nbsp;|&nbsp; <strong>Grade:</strong> <span class="badge badge-Medium">${res.coal_grade}</span> (${res.grade_band})<br/>
    <strong>Mazumdar Empirical GCV:</strong> ${res.mazumdar_empirical_gcv} kcal/kg
    &nbsp;|&nbsp; <strong>Fixed Carbon:</strong> ${res.fixed_carbon_pct}%<br/>
    <strong>Recommended Utilization:</strong> ${res.recommended_usage}`;
}

async function handleSafetyPredict(e) {
  e.preventDefault();
  const payload = {
    rmr_score: parseFloat(document.getElementById("sfRmr").value),
    methane_pct: parseFloat(document.getElementById("sfCh4").value),
    co_ppm: parseFloat(document.getElementById("sfCo").value),
    depth_m: parseFloat(document.getElementById("sfDepth").value),
    water_seepage_lpm: parseFloat(document.getElementById("sfSeep").value),
    slope_angle_deg: parseFloat(document.getElementById("sfSlope").value),
  };
  const res = await apiJson("/api/predict/safety", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const alerts = res.dgms_alerts.length
    ? res.dgms_alerts.map((a) => `<li>${a}</li>`).join("")
    : "<li>All parameters within CMR 2017 statutory limits.</li>";
  const probs = Object.entries(res.class_probabilities_pct)
    .map(([k, v]) => `${k}: ${v}%`)
    .join(" | ");
  document.getElementById("safetyResult").innerHTML = `
    <strong>AI Risk Tier:</strong> <span class="badge badge-${res.predicted_risk_level}">${res.predicted_risk_level}</span>
    &nbsp;|&nbsp; <strong>DGMS Compliant:</strong> ${res.dgms_compliant ? "YES" : "NO (Action Required)"}<br/>
    <span class="small muted">Class Probabilities: ${probs}</span>
    <ul style="padding-left:18px;margin-top:6px">${alerts}</ul>`;
}

async function handleForecast(e) {
  e.preventDefault();
  const payload = {
    subsidiary: document.getElementById("fcSub").value,
    quarters_ahead: parseInt(document.getElementById("fcQuarters").value, 10),
  };
  const res = await apiJson("/api/predict/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  document.getElementById("forecastResult").innerHTML =
    `<strong>${res.subsidiary} Forecast</strong> (Quarterly Trend Slope: ${res.trend_slope_mt_per_quarter >= 0 ? "+" : ""}${res.trend_slope_mt_per_quarter} MT/qtr)` +
    renderHtmlTable(res.forecasts);
}

function renderAnomalies(rows) {
  const box = document.getElementById("anomalyTableBox");
  box.innerHTML = rows.length ? renderHtmlTable(rows) : `<p class="muted">No anomalies flagged.</p>`;
}

/* Data Explorer & CSV Upload */
async function loadDatasetTable() {
  const ds = document.getElementById("dataViewSelect").value;
  const sub = document.getElementById("globalSubsidiary").value;
  const data = await apiJson(`/api/datasets/${ds}?subsidiary=${encodeURIComponent(sub)}&limit=60`);
  document.getElementById("datasetTableBox").innerHTML =
    `<p class="small muted">Showing ${Math.min(60, data.total_rows)} of ${data.total_rows} rows</p>` +
    renderHtmlTable(data.rows);
}

async function handleCsvUpload(e) {
  e.preventDefault();
  const fileInput = document.getElementById("uploadFile");
  if (!fileInput.files.length) return;
  const targetDs = document.getElementById("uploadType").value;
  const fd = new FormData();
  fd.append("dataset_type", targetDs);
  fd.append("file", fileInput.files[0]);

  const status = document.getElementById("uploadStatus");
  try {
    const res = await apiJson("/api/datasets/upload", { method: "POST", body: fd });
    const ad = res.adaptation || {};
    const mappedList = Object.entries(ad.mapped_columns || {}).map(([k, v]) => `${k} → ${v}`).join(", ") || "None needed";
    const derivedList = (ad.derived_columns || []).join(", ") || "None";
    const defaultedList = (ad.defaulted_columns || []).join(", ") || "None";
    status.innerHTML = `
      <strong>Success:</strong> ${res.message}<br/>
      <span class="small muted"><strong>Mapped aliases:</strong> ${mappedList}</span><br/>
      <span class="small muted"><strong>Auto-computed:</strong> ${derivedList}</span><br/>
      <span class="small muted"><strong>Safe defaults applied:</strong> ${defaultedList}</span>`;
    document.getElementById("dataViewSelect").value = targetDs;
    if (res.uploaded_context) {
      uploadedCsvContext = res.uploaded_context;
      try {
        sessionStorage.setItem("uploadedCsvContext", JSON.stringify(uploadedCsvContext));
      } catch (_) {}
      updateCopilotCsvBadge();
    }
    loadHealthAndOverview();
    loadDatasetTable();
  } catch (err) {
    status.innerHTML = `<span style="color:#ef4444">${err.message}</span>`;
  }
}

async function resetDefaultData() {
  const status = document.getElementById("uploadStatus");
  const res = await apiJson("/api/datasets/reset", { method: "POST" });
  uploadedCsvContext = null;
  try {
    sessionStorage.removeItem("uploadedCsvContext");
  } catch (_) {}
  updateCopilotCsvBadge();
  status.innerHTML = `<strong>Restored:</strong> ${res.message}`;
  loadHealthAndOverview();
  loadDatasetTable();
}

function updateCopilotCsvBadge() {
  const badge = document.getElementById("copilotCsvBadge");
  if (!badge) return;
  if (uploadedCsvContext && uploadedCsvContext.filename) {
    badge.textContent = `Adapted to: ${uploadedCsvContext.filename}`;
  } else {
    badge.textContent = "Using Default CIL Data";
  }
}

function toggleArchitecture() {
  const body = document.getElementById("archBody");
  const badge = document.getElementById("archToggleBadge");
  const isHidden = body.style.display === "none";
  body.style.display = isHidden ? "flex" : "none";
  badge.textContent = isHidden ? "Click to Close ▾" : "Click to Open ▸";
}

/* Copilot */
function askPreset(q) {
  document.getElementById("copilotQuestion").value = q;
  document.getElementById("copilotForm").dispatchEvent(new Event("submit"));
}

async function handleCopilot(e) {
  e.preventDefault();
  const q = document.getElementById("copilotQuestion").value.trim();
  if (!q) return;
  const sub = document.getElementById("globalSubsidiary").value;
  const key = document.getElementById("copilotApiKey").value || null;
  const box = document.getElementById("copilotAnswer");
  box.innerHTML = `<p class="muted">Querying RAG knowledge base...</p>`;

  const res = await apiJson("/api/copilot/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: q,
      subsidiary: sub,
      llm_api_key: key,
      uploaded_context: uploadedCsvContext,
    }),
  });

  const formatted = res.answer.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>").replace(/\n/g, "<br/>");
  const kws = (res.keywords_used || []).slice(0, 8).join(", ") || "none";
  const srcs = (res.sources || [])
    .map((s) => `<li><strong>${s.topic}</strong> (relevance: ${(s.relevance * 100).toFixed(0)}%)</li>`)
    .join("");
  box.innerHTML = `
    <div class="small muted" style="margin-bottom:6px">Engine: ${res.mode} &nbsp;|&nbsp; Keywords: ${kws}</div>
    <div>${formatted}</div>
    ${srcs ? `<div class="small muted" style="margin-top:10px;border-top:1px solid #2b384e;padding-top:8px;"><strong>Retrieved RAG Sources:</strong><ul style="padding-left:18px;margin-top:4px">${srcs}</ul></div>` : ""}`;
}

function renderHtmlTable(rows) {
  if (!rows || !rows.length) return "";
  const cols = Object.keys(rows[0]);
  const ths = cols.map((c) => `<th>${c}</th>`).join("");
  const trs = rows
    .map((r) => `<tr>${cols.map((c) => `<td>${r[c] ?? ""}</td>`).join("")}</tr>`)
    .join("");
  return `<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
}
