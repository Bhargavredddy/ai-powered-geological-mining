"""Automated CMPDI/CIL report builder with structured JSON, DOCX, and XLSX exports."""

from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional
import uuid

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd
import requests

from backend.domain_logic import CIL_SUBSIDIARIES, estimate_unfc_tonnage_mt
from backend.ml_engine import MiningMLEngine


REPORT_TITLES = {
    "geological": "Geological Exploration & Resource Assessment Report (GR)",
    "operations": "Mining Operations, Production & Stripping Ratio Report",
    "safety": "Mine Safety, Geotechnical & DGMS Compliance Report",
    "environmental": "Environmental Monitoring & Land Reclamation (ESG) Report",
}


def _filter_sub(df: pd.DataFrame, subsidiary: str) -> pd.DataFrame:
    if subsidiary and subsidiary != "ALL" and "subsidiary" in df.columns:
        return df[df["subsidiary"] == subsidiary].copy()
    return df.copy()


def _polish_summary_with_llm(summary: str, report_title: str, api_key: Optional[str]) -> tuple[str, str]:
    if not api_key or not api_key.strip():
        return summary, "CMPDI Deterministic NLG + Scikit-Learn Analytics"
    try:
        prompt = (
            f"Rewrite this {report_title} executive summary into crisp, formal Coal India Limited / CMPDI "
            f"technical prose while preserving all exact numbers:\n\n{summary}"
        )
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key.strip()}",
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=12,
        )
        if resp.status_code == 200:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return text.strip(), "Gemini LLM NLG + Scikit-Learn Analytics"
    except Exception:
        pass
    return summary, "CMPDI Deterministic NLG + Scikit-Learn Analytics"


def generate_structured_report(
    report_type: str,
    subsidiary: str,
    datasets: Dict[str, pd.DataFrame],
    ml_engine: MiningMLEngine,
    block_name: Optional[str] = None,
    prepared_by: str = "CMPDI AI Reporting Engine",
    include_ai_forecast: bool = True,
    custom_notes: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile KPIs, tables, AI insights, and narrative sections for any report type."""
    rtype = report_type.lower().strip()
    if rtype not in REPORT_TITLES:
        raise ValueError(f"Unsupported report_type: {report_type}")

    sub_label = subsidiary if subsidiary != "ALL" else "All CIL Subsidiaries"
    sub_meta = CIL_SUBSIDIARIES.get(subsidiary, {"name": "Coal India Limited (Consolidated)", "primary_coalfield": "Pan-India Coalfields"})
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M IST")
    report_id = f"CMPDI-{rtype[:3].upper()}-{uuid.uuid4().hex[:6].upper()}"

    sections: List[Dict[str, Any]] = []
    recommendations: List[str] = []
    kpis: Dict[str, Any] = {}

    if rtype == "geological":
        df = _filter_sub(datasets["boreholes"], subsidiary)
        if block_name and "block_name" in df.columns:
            filtered = df[df["block_name"] == block_name]
            if not filtered.empty:
                df = filtered

        n_bh = len(df)
        avg_gcv = round(float(df["gcv_kcal_kg"].mean()), 1) if n_bh else 0.0
        avg_ash = round(float(df["ash_pct"].mean()), 2) if n_bh else 0.0
        avg_moist = round(float(df["moisture_pct"].mean()), 2) if n_bh else 0.0
        avg_thick = round(float(df["seam_thickness_m"].mean()), 2) if n_bh else 0.0
        avg_rec = round(float(df["core_recovery_pct"].mean()), 1) if n_bh else 0.0
        # Assume representative exploration block footprint of 0.35 km^2 per borehole
        est_area_km2 = round(max(1.2, n_bh * 0.35), 2)
        est_reserves_mt = estimate_unfc_tonnage_mt(est_area_km2, avg_thick, avg_ash) if n_bh else 0.0

        grade_counts = df["coal_grade"].value_counts().to_dict() if n_bh else {}
        top_grade = max(grade_counts, key=grade_counts.get) if grade_counts else "N/A"

        kpis = {
            "Boreholes Analyzed": n_bh,
            "Mean GCV (kcal/kg)": avg_gcv,
            "Mean Ash (%)": avg_ash,
            "Mean Seam Thickness (m)": avg_thick,
            "Core Recovery (%)": avg_rec,
            "Est. UNFC Resource (MT)": est_reserves_mt,
            "Dominant Coal Grade": top_grade,
        }

        raw_summary = (
            f"This Geological Exploration Report evaluates {n_bh} exploratory boreholes across {sub_label} "
            f"({sub_meta.get('primary_coalfield', 'Coalfields')}). Mean coal seam thickness is {avg_thick} m with "
            f"{avg_rec}% average core recovery. Proximate analysis shows {avg_moist}% moisture and {avg_ash}% ash, "
            f"yielding a mean Gross Calorific Value (GCV) of {avg_gcv} kcal/kg (dominant grade: {top_grade}). "
            f"Based on an estimated {est_area_km2} km² mineralized footprint, total in-situ coal resource is "
            f"estimated at {est_reserves_mt} Million Tonnes (MT) under UNFC norms."
        )

        grade_rows = [
            {"Coal Grade": g, "Borehole Count": int(c), "Share (%)": round((c / n_bh) * 100, 1)}
            for g, c in sorted(grade_counts.items())
        ] if n_bh else []

        sections.append(
            {
                "heading": "1. Proximate Analysis & Coal Grade Distribution (G1–G17)",
                "narrative": (
                    f"Laboratory proximate analysis across {n_bh} core samples indicates a mean Fixed Carbon "
                    f"of {round(float(df['fixed_carbon_pct'].mean()), 2) if n_bh else 0}% and Volatile Matter of "
                    f"{round(float(df['volatile_matter_pct'].mean()), 2) if n_bh else 0}%. "
                    f"The RandomForestRegressor GCV model achieves R² = {ml_engine.model_metrics['gcv_predictor']['r2_score']} "
                    f"for rapid field estimation."
                ),
                "table": grade_rows,
            }
        )

        sample_bh = df.sort_values("gcv_kcal_kg", ascending=False).head(8)[
            ["borehole_id", "subsidiary", "block_name", "seam_name", "seam_thickness_m", "ash_pct", "gcv_kcal_kg", "coal_grade", "unfc_category"]
        ].to_dict(orient="records") if n_bh else []

        sections.append(
            {
                "heading": "2. High-Calorific Seam Intersections & UNFC Classification",
                "narrative": "Top intersected coal seams ranked by Gross Calorific Value (kcal/kg):",
                "table": sample_bh,
            }
        )

        anomalies = ml_engine.model_metrics["anomaly_detector"]["flagged_boreholes"]
        if subsidiary != "ALL":
            anomalies = [a for a in anomalies if a["subsidiary"] == subsidiary]
        if include_ai_forecast:
            sections.append(
                {
                    "heading": "3. AI Anomaly Detection (IsolationForest Core Audit)",
                    "narrative": (
                        f"Unsupervised IsolationForest flagged {len(anomalies)} anomalous borehole logs "
                        f"exhibiting unusual ash/GCV/core-recovery combinations requiring geologist verification."
                    ),
                    "table": anomalies,
                }
            )

        recommendations = [
            f"Prioritize infill drilling (G1 Proved spacing) around blocks averaging >= {avg_thick} m seam thickness.",
            "Re-assay boreholes flagged by IsolationForest or showing < 80% core recovery before UNFC finalization.",
            "Integrate selective mining / coal washing plans where Ash % exceeds 35% to improve dispatch grade.",
        ]

    elif rtype == "operations":
        df = _filter_sub(datasets["operations"], subsidiary)
        latest_q = df["quarter"].max() if not df.empty else "N/A"
        latest_df = df[df["quarter"] == latest_q] if not df.empty else df

        total_coal = round(float(df["coal_production_mt"].sum()), 2) if not df.empty else 0.0
        latest_coal = round(float(latest_df["coal_production_mt"].sum()), 2) if not latest_df.empty else 0.0
        avg_sr = round(float(df["stripping_ratio"].mean()), 2) if not df.empty else 0.0
        avg_util = round(float(df["hems_utilization_pct"].mean()), 1) if not df.empty else 0.0
        avg_oms = round(float(df["oms_tonnes"].mean()), 2) if not df.empty else 0.0

        kpis = {
            "Cumulative Coal (MT)": total_coal,
            f"Latest Quarter ({latest_q}) MT": latest_coal,
            "Mean Stripping Ratio": avg_sr,
            "HEMM Utilization (%)": avg_util,
            "Mean OMS (Tonnes)": avg_oms,
        }

        raw_summary = (
            f"Operational review for {sub_label} covers 12 quarters up to {latest_q}. Cumulative coal output "
            f"reached {total_coal} MT, with {latest_coal} MT produced in {latest_q}. Average Stripping Ratio stands at "
            f"{avg_sr} m³/tonne, HEMM (Heavy Earth Moving Machinery) fleet utilization averages {avg_util}%, and "
            f"Output per Manshift (OMS) is {avg_oms} tonnes."
        )

        sub_summary = (
            latest_df[["subsidiary", "coal_production_mt", "overburden_mm3", "stripping_ratio", "dispatch_mt", "hems_utilization_pct", "oms_tonnes"]]
            .sort_values("coal_production_mt", ascending=False)
            .to_dict(orient="records")
            if not latest_df.empty
            else []
        )
        sections.append(
            {
                "heading": f"1. Production & Overburden Summary ({latest_q})",
                "narrative": "Subsidiary-wise coal production, overburden removal, and equipment productivity metrics:",
                "table": sub_summary,
            }
        )

        if include_ai_forecast:
            target_subs = [subsidiary] if subsidiary != "ALL" else ["MCL", "SECL", "NCL", "CCL", "BCCL"]
            forecast_rows = []
            for s in target_subs:
                fc = ml_engine.forecast_production(s, quarters_ahead=2)
                for item in fc["forecasts"]:
                    forecast_rows.append(
                        {
                            "Subsidiary": s,
                            "Quarter": item["quarter"],
                            "Forecast Coal (MT)": item["predicted_coal_mt"],
                            "Forecast Stripping Ratio": item["predicted_stripping_ratio"],
                            "Forecast OB (Mm3)": item["predicted_overburden_mm3"],
                        }
                    )
            sections.append(
                {
                    "heading": "2. AI Production & Stripping Ratio Forecast (Ridge Seasonal Model)",
                    "narrative": "Next-2-quarter production forecast accounting for Q3 monsoon dip and multi-year trend:",
                    "table": forecast_rows,
                }
            )

        recommendations = [
            "Pre-strip overburden benches in Q1/Q2 ahead of Q3 monsoon dewatering constraints.",
            f"Target HEMM availability/utilization >= 85% (current average: {avg_util}%) via predictive maintenance.",
            "Optimize haul-road gradients and shovel-dumper matching where stripping ratio exceeds 3.5.",
        ]

    elif rtype == "safety":
        df = _filter_sub(datasets["safety"], subsidiary)
        total_sensors = len(df)
        crit_count = int((df["risk_level"] == "Critical").sum()) if total_sensors else 0
        high_count = int((df["risk_level"] == "High").sum()) if total_sensors else 0
        avg_rmr = round(float(df["rmr_score"].mean()), 1) if total_sensors else 0.0
        max_ch4 = round(float(df["methane_pct"].max()), 2) if total_sensors else 0.0
        max_co = round(float(df["co_ppm"].max()), 1) if total_sensors else 0.0

        kpis = {
            "Sensors Monitored": total_sensors,
            "Critical Alerts": crit_count,
            "High Risk Zones": high_count,
            "Mean RMR Score": avg_rmr,
            "Peak Methane (%)": max_ch4,
            "Peak CO (ppm)": max_co,
        }

        raw_summary = (
            f"Geotechnical and atmospheric safety audit for {sub_label} analyzed {total_sensors} active sensor nodes. "
            f"The AI Safety Classifier (accuracy: {ml_engine.model_metrics['safety_classifier']['accuracy']*100:.1f}%) "
            f"and CMR 2017 rule engine identified {crit_count} Critical and {high_count} High-risk zones. "
            f"Mean Rock Mass Rating (RMR) is {avg_rmr}, peak Methane recorded is {max_ch4}%, and peak CO is {max_co} ppm."
        )

        hotspots = (
            df[df["risk_level"].isin(["Critical", "High"])]
            .sort_values(["methane_pct", "co_ppm"], ascending=False)
            .head(10)[
                ["sensor_id", "subsidiary", "block_name", "mine_type", "rmr_score", "methane_pct", "co_ppm", "water_seepage_lpm", "risk_level"]
            ]
            .to_dict(orient="records")
            if total_sensors
            else []
        )
        sections.append(
            {
                "heading": "1. Critical & High-Risk Geotechnical / Gas Hotspots",
                "narrative": "Sensors exceeding CMR 2017 gas limits or showing weak RMR strata conditions:",
                "table": hotspots,
            }
        )

        risk_dist = df["risk_level"].value_counts().to_dict() if total_sensors else {}
        sections.append(
            {
                "heading": "2. Risk Tier Breakdown & Model Feature Drivers",
                "narrative": (
                    "Primary AI risk drivers (RandomForest feature importances): "
                    + ", ".join(
                        f"{k} ({v})"
                        for k, v in ml_engine.model_metrics["safety_classifier"]["feature_importances"].items()
                    )
                ),
                "table": [{"Risk Level": k, "Node Count": int(v)} for k, v in risk_dist.items()],
            }
        )

        recommendations = [
            "Enforce immediate power trip & ventilation boost in all zones with CH4 >= 1.25% per CMR 2017.",
            "Deploy resin-grouted roof bolts and tell-tale extensometers where RMR < 40.",
            "Inspect isolation stoppings and conduct thermal scanning where CO exceeds 25 ppm.",
        ]

    else:  # environmental
        df = _filter_sub(datasets["environmental"], subsidiary)
        avg_pm10 = round(float(df["pm10_ug_m3"].mean()), 1) if not df.empty else 0.0
        avg_water = round(float(df["mine_water_treated_pct"].mean()), 1) if not df.empty else 0.0
        total_recl = round(float(df["reclaimed_area_ha"].sum()), 1) if not df.empty else 0.0
        avg_recl_pct = round(float(df["reclamation_pct"].mean()), 1) if not df.empty else 0.0
        total_trees = round(float(df["saplings_planted_thousands"].sum()), 1) if not df.empty else 0.0

        kpis = {
            "Mean PM10 (ug/m3)": avg_pm10,
            "CPCB Limit (ug/m3)": 100.0,
            "Water Treated (%)": avg_water,
            "Reclaimed Land (ha)": total_recl,
            "Mean Reclamation (%)": avg_recl_pct,
            "Saplings Planted (k)": total_trees,
        }

        raw_summary = (
            f"Environmental & Sustainability Assessment for {sub_label} records a mean ambient PM10 of {avg_pm10} µg/m³ "
            f"(CPCB limit: 100 µg/m³), {avg_water}% mine-water treatment efficiency, and {total_recl} hectares of "
            f"biologically reclaimed overburden/mined-out land ({avg_recl_pct}% reclamation rate) with {total_trees}k saplings planted."
        )

        sections.append(
            {
                "heading": "1. Subsidiary-wise Environmental & Reclamation Scorecard",
                "narrative": "Ambient dust (PM10), effluent treatment, and ecological restoration tracking:",
                "table": df.to_dict(orient="records"),
            }
        )

        recommendations = [
            "Deploy mist cannons, automated wheel-washing, and tarpaulin-covered coal transport where PM10 > 90 µg/m³.",
            "Expand solar-powered ETP/mine-water filtration to achieve > 95% community water reuse.",
            "Accelerate native species eco-restoration on stabilized external overburden dumps.",
        ]

    if custom_notes and custom_notes.strip():
        sections.append(
            {
                "heading": "Field Officer / Geologist Observations",
                "narrative": custom_notes.strip(),
                "table": [],
            }
        )

    final_summary, narrative_source = _polish_summary_with_llm(
        raw_summary, REPORT_TITLES[rtype], llm_api_key
    )

    return {
        "report_id": report_id,
        "title": f"{REPORT_TITLES[rtype]} — {sub_label}",
        "report_type": rtype,
        "subsidiary": subsidiary,
        "prepared_by": prepared_by,
        "generated_at": generated_at,
        "executive_summary": final_summary,
        "kpis": kpis,
        "sections": sections,
        "recommendations": recommendations,
        "narrative_source": narrative_source,
    }


def export_report_to_docx(report: Dict[str, Any]) -> BytesIO:
    """Render structured report dictionary into a formatted Word (.docx) document."""
    doc = Document()

    # Title Banner
    title_p = doc.add_heading(report["title"], level=0)
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    meta = doc.add_paragraph()
    run = meta.add_run(
        f"Report ID: {report['report_id']}  |  Prepared By: {report['prepared_by']}  |  "
        f"Generated: {report['generated_at']}\nAI Engine: {report['narrative_source']}"
    )
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(90, 100, 115)

    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(report["executive_summary"])

    # KPIs Table
    doc.add_heading("Key Performance Indicators (KPIs)", level=1)
    kpi_items = list(report["kpis"].items())
    if kpi_items:
        table = doc.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        hdr = table.rows[0].cells
        hdr[0].text = "Metric"
        hdr[1].text = "Value"
        for k, v in kpi_items:
            row = table.add_row().cells
            row[0].text = str(k)
            row[1].text = str(v)

    # Narrative & Data Sections
    for sec in report["sections"]:
        doc.add_heading(sec["heading"], level=1)
        if sec.get("narrative"):
            doc.add_paragraph(sec["narrative"])
        rows = sec.get("table") or []
        if rows:
            cols = list(rows[0].keys())
            t = doc.add_table(rows=1, cols=len(cols))
            t.style = "Table Grid"
            for c_idx, col_name in enumerate(cols):
                t.rows[0].cells[c_idx].text = str(col_name)
            for item in rows[:20]:
                r_cells = t.add_row().cells
                for c_idx, col_name in enumerate(cols):
                    r_cells[c_idx].text = str(item.get(col_name, ""))

    # Recommendations
    doc.add_heading("Actionable Recommendations", level=1)
    for rec in report["recommendations"]:
        doc.add_paragraph(rec, style="List Bullet")

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


def export_report_to_xlsx(report: Dict[str, Any]) -> BytesIO:
    """Render structured report KPIs and data tables into an Excel (.xlsx) workbook."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Executive Summary"

    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)

    ws["A1"] = report["title"]
    ws["A1"].font = Font(size=14, bold=True)
    ws["A2"] = f"Report ID: {report['report_id']} | Generated: {report['generated_at']}"
    ws["A4"] = "Executive Summary"
    ws["A4"].font = Font(bold=True)
    ws["A5"] = report["executive_summary"]

    ws["A7"] = "KPI Metric"
    ws["B7"] = "Value"
    ws["A7"].fill = header_fill
    ws["B7"].fill = header_fill
    ws["A7"].font = header_font
    ws["B7"].font = header_font

    row_idx = 8
    for k, v in report["kpis"].items():
        ws.cell(row=row_idx, column=1, value=str(k))
        ws.cell(row=row_idx, column=2, value=v)
        row_idx += 1

    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 28

    for idx, sec in enumerate(report["sections"], start=1):
        rows = sec.get("table") or []
        if not rows:
            continue
        sheet_title = f"Section_{idx}"
        s_ws = wb.create_sheet(title=sheet_title)
        cols = list(rows[0].keys())
        for c_idx, col in enumerate(cols, start=1):
            cell = s_ws.cell(row=1, column=c_idx, value=str(col))
            cell.fill = header_fill
            cell.font = header_font
            s_ws.column_dimensions[openpyxl.utils.get_column_letter(c_idx)].width = 18
        for r_idx, item in enumerate(rows, start=2):
            for c_idx, col in enumerate(cols, start=1):
                s_ws.cell(row=r_idx, column=c_idx, value=item.get(col, ""))

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf
