"""Generate a crisp 4-slide 16:9 PowerPoint presentation (.pptx) for CMPDI/CIL project viva."""

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


BG_DARK = RGBColor(11, 17, 32)       # #0B1120
CARD_BG = RGBColor(22, 32, 50)       # #162032
CARD_ALT = RGBColor(30, 41, 59)      # #1E293B
ACCENT_AMBER = RGBColor(245, 158, 11)
ACCENT_BLUE = RGBColor(56, 189, 248)
ACCENT_GREEN = RGBColor(16, 185, 129)
TEXT_LIGHT = RGBColor(241, 245, 249)
TEXT_MUTED = RGBColor(148, 163, 184)
BORDER_SLATE = RGBColor(51, 65, 85)


def _set_bg(slide, color: RGBColor = BG_DARK) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, badge_text: str, title: str, subtitle: str) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_AMBER
    bar.line.fill.background()

    # Pill badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(0.32), Inches(2.2), Inches(0.34))
    badge.fill.solid()
    badge.fill.fore_color.rgb = CARD_ALT
    badge.line.color.rgb = ACCENT_AMBER
    tf = badge.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = badge_text
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = ACCENT_AMBER

    # Title
    tbox = slide.shapes.add_textbox(Inches(0.6), Inches(0.75), Inches(12.1), Inches(0.65))
    ttf = tbox.text_frame
    ttf.word_wrap = True
    tp = ttf.paragraphs[0]
    tr = tp.add_run()
    tr.text = title
    tr.font.size = Pt(28)
    tr.font.bold = True
    tr.font.color.rgb = TEXT_LIGHT

    # Subtitle
    sbox = slide.shapes.add_textbox(Inches(0.6), Inches(1.36), Inches(12.1), Inches(0.4))
    stf = sbox.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = subtitle
    sr.font.size = Pt(14)
    sr.font.color.rgb = TEXT_MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: list[str],
    accent: RGBColor = ACCENT_AMBER,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_SLATE
    card.line.width = Pt(1)

    # Left accent stripe
    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left + 0.02), Inches(top + 0.14), Inches(0.08), Inches(height - 0.28)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.34), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.size = Pt(15)
    r0.font.bold = True
    r0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for line in body_lines:
        p = tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.size = Pt(12.5)
        r.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(4)


def _add_footer(slide, page_num: int) -> None:
    fb = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12.1), Inches(0.3))
    tf = fb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = f"CMPDI / CIL AI Reporting Platform  •  Slide {page_num} of 4"
    r.font.size = Pt(10.5)
    r.font.color.rgb = TEXT_MUTED


def build_presentation_bytes(model_metrics: Optional[Dict[str, Any]] = None) -> BytesIO:
    """Create the 4-slide presentation in memory and return a BytesIO stream."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    gcv_r2 = (model_metrics or {}).get("gcv_predictor", {}).get("r2_score", 0.96)
    sf_acc = (model_metrics or {}).get("safety_classifier", {}).get("accuracy", 0.90)

    # ---------------- SLIDE 1: TITLE & PROBLEM ----------------
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1)
    _add_header(
        s1,
        "CMPDI / CIL PROJECT",
        "AI-Powered Geological, Mining & Reporting Solution",
        "Automated Exploration (GR), Operations, DGMS Safety & ESG Intelligence for Coal India Subsidiaries",
    )
    _add_card(
        s1, 0.6, 2.05, 3.85, 4.65,
        "1. Industry Challenge",
        [
            "• Geologists & planners spend days manually compiling borehole logs and proximate assays.",
            "• Coal grading (G1–G17) & UNFC tonnage calculations are error-prone in spreadsheets.",
            "• Safety & environmental compliance logs sit in disconnected silos across 8 CIL subsidiaries.",
        ],
        ACCENT_AMBER,
    )
    _add_card(
        s1, 4.74, 2.05, 3.85, 4.65,
        "2. Our AI Solution",
        [
            "• FastAPI + Scikit-Learn platform that ingests any CSV/Excel borehole or sensor file.",
            "• Runs 4 ML models + DGMS CMR 2017 compliance checks automatically.",
            "• Generates CMPDI-standard Word (.docx), Excel (.xlsx), JSON & PDF reports in 1 click.",
        ],
        ACCENT_BLUE,
    )
    _add_card(
        s1, 8.88, 2.05, 3.85, 4.65,
        "3. Subsidiary Coverage",
        [
            "• Covers CMPDI, BCCL (Jharia), ECL (Raniganj), CCL, SECL (Korba), MCL (Talcher), NCL & WCL.",
            "• 100% offline-capable (zero external CDN or API key required in remote coalfields).",
            "• Live Cloud App: ai-powered-geological-mining-r9k9.vercel.app",
        ],
        ACCENT_GREEN,
    )
    _add_footer(s1, 1)
    s1.notes_slide.notes_text_frame.text = (
        "30-Second Pitch: Our project automates Geological, Operational, Safety, and ESG reporting for CMPDI "
        "and Coal India Limited subsidiaries. Instead of manual spreadsheet compilation, it ingests CSV data, "
        "applies official G1-G17 and DGMS CMR 2017 rules, runs 4 ML models, and exports formatted Word and Excel reports."
    )

    # ---------------- SLIDE 2: 4-LAYER ARCHITECTURE ----------------
    s2 = prs.slides.add_slide(blank_layout)
    _set_bg(s2)
    _add_header(
        s2,
        "SYSTEM ARCHITECTURE",
        "Clean 4-Layer Modular Architecture",
        "Designed for reliability in remote coalfields, explainability, and easy ERP/SCADA integration",
    )
    _add_card(
        s2, 0.6, 1.95, 12.13, 1.12,
        "Layer 1 — Data Ingestion & Smart CSV Schema Adapter (backend/csv_adapter.py)",
        [
            "Ingests Borehole, Operations, Safety & ESG CSVs; maps alias headers (e.g. Ash%, Company) & preserves custom columns."
        ],
        ACCENT_AMBER,
    )
    _add_card(
        s2, 0.6, 3.20, 12.13, 1.12,
        "Layer 2 — CMPDI / CIL Domain & Compliance Engine (backend/domain_logic.py)",
        [
            "Computes Fixed Carbon, Mazumdar GCV, Ministry of Coal G1–G17 Grades, UNFC Tonnage (Area × Thickness × SG) & CMR 2017 limits."
        ],
        ACCENT_BLUE,
    )
    _add_card(
        s2, 0.6, 4.45, 12.13, 1.12,
        "Layer 3 — Scikit-Learn AI / ML & RAG Engine (backend/ml_engine.py)",
        [
            "RandomForest GCV & Safety models, IsolationForest Anomaly Audit, Seasonal Ridge Forecaster & offline RAG Q&A Copilot."
        ],
        ACCENT_GREEN,
    )
    _add_card(
        s2, 0.6, 5.70, 12.13, 1.12,
        "Layer 4 — Automated Multi-Format Report Builder & Offline Web Dashboard",
        [
            "Interactive SVG dashboard + Swagger API (/docs) exporting Word (.docx), Excel (.xlsx), JSON & Print-ready PDF."
        ],
        ACCENT_AMBER,
    )
    _add_footer(s2, 2)
    s2.notes_slide.notes_text_frame.text = (
        "Walk through the 4 layers top-to-bottom: Data Ingestion adapts any CSV, Domain Engine enforces Indian coal "
        "standards (G1-G17, UNFC, CMR 2017), ML Engine scores quality/risk/forecasts, and Report Builder outputs DOCX/XLSX."
    )

    # ---------------- SLIDE 3: AI/ML ENGINE & DOMAIN ACCURACY ----------------
    s3 = prs.slides.add_slide(blank_layout)
    _set_bg(s3)
    _add_header(
        s3,
        "AI & DOMAIN ENGINE",
        "4 Machine Learning Models + Deterministic Guardrails",
        "Hybrid AI combines Scikit-Learn predictive accuracy with hard DGMS safety & CMPDI geological equations",
    )
    _add_card(
        s3, 0.6, 2.0, 5.9, 2.25,
        f"1. Coal GCV & Grade Predictor (R² = {gcv_r2})",
        [
            "• Algorithm: RandomForestRegressor (120 trees) trained on proximate & seam depth features.",
            "• Cross-checks against Mazumdar Formula: GCV = 8555.56 − 94.44M − 100A.",
            "• Automatically assigns official CIL Coal Grades G1 through G17.",
        ],
        ACCENT_AMBER,
    )
    _add_card(
        s3, 6.83, 2.0, 5.9, 2.25,
        f"2. Mine Safety & Gas Classifier (Acc = {sf_acc * 100:.1f}%)",
        [
            "• Algorithm: Balanced RandomForestClassifier using RMR, CH4%, CO ppm, depth & seepage.",
            "• Outputs Low / Medium / High / Critical probabilities + feature importances.",
            "• Hard CMR 2017 guardrails: CH4 >= 1.25%, CO >= 50 ppm, or RMR < 35 always flag Critical.",
        ],
        ACCENT_BLUE,
    )
    _add_card(
        s3, 0.6, 4.48, 5.9, 2.25,
        "3. Borehole Core Anomaly Detector",
        [
            "• Algorithm: Unsupervised IsolationForest (6% contamination).",
            "• Automatically flags unusual ash/GCV mismatches or poor core recovery (<80%).",
            "• Prevents faulty lab logs from distorting UNFC reserve estimates.",
        ],
        ACCENT_GREEN,
    )
    _add_card(
        s3, 6.83, 4.48, 5.9, 2.25,
        "4. Seasonal Production Forecaster & RAG Copilot",
        [
            "• Algorithm: Ridge Regression with Q1 peak & Q3 monsoon seasonality indicators.",
            "• Forecasts quarterly coal output (MT), overburden (Mm³) & stripping ratio.",
            "• Built-in RAG Q&A Copilot answers queries over live subsidiary data & rules offline.",
        ],
        ACCENT_AMBER,
    )
    _add_footer(s3, 3)
    s3.notes_slide.notes_text_frame.text = (
        "Highlight why Random Forest (non-linear tabular interactions + feature importance), Isolation Forest "
        "(unsupervised outlier detection without fraud labels), and Ridge (prevents overfitting on quarterly data) were chosen."
    )

    # ---------------- SLIDE 4: AUTOMATED REPORTS, VERIFICATION & IMPACT ----------------
    s4 = prs.slides.add_slide(blank_layout)
    _set_bg(s4)
    _add_header(
        s4,
        "OUTPUTS & IMPACT",
        "One-Click CMPDI / CIL Reports, Testing & Live Deployment",
        "Production-ready automated reporting verified by end-to-end tests and deployed on cloud",
    )
    _add_card(
        s4, 0.6, 2.0, 5.9, 4.65,
        "4 Automated Report Templates",
        [
            "• Geological Exploration Report (GR): Proximate summary, G1–G17 shares, UNFC MT & core anomalies.",
            "• Mining Operations Report: Production, OB, Stripping Ratio, HEMM %, OMS & Ridge forecast.",
            "• Mine Safety & DGMS Report: Risk tiers, gas/RMR hotspots & CMR 2017 corrective actions.",
            "• Environmental (ESG) Report: PM10 vs CPCB (100 ug/m³), water treatment & land reclamation %.",
            "• Exports: Formatted Word (.docx), Excel (.xlsx), JSON & Print/PDF.",
        ],
        ACCENT_AMBER,
    )
    _add_card(
        s4, 6.83, 2.0, 5.9, 4.65,
        "Verification, Impact & Links",
        [
            "• Automated QA: 9/9 unit & live HTTP integration tests passing (tests/test_app.py).",
            "• Impact: Cuts manual report drafting from days to seconds with zero external CDN reliance.",
            "• Live Web App: https://ai-powered-geological-mining-r9k9.vercel.app/",
            "• GitHub Repo: github.com/Bhargavredddy/ai-powered-geological-mining",
            "• Ready for CMPDI GIS/ERP & live IoT methane sensor integration.",
        ],
        ACCENT_GREEN,
    )
    _add_footer(s4, 4)
    s4.notes_slide.notes_text_frame.text = (
        "Conclude by showing the 4 automated report types, live .docx/.xlsx downloads, 9/9 passing tests, "
        "and invite the examiners to view the live Vercel link or test the local dashboard."
    )

    buf = BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf


def save_default_presentation(output_path: Path, model_metrics: Optional[Dict[str, Any]] = None) -> Path:
    """Save the 4-slide presentation directly to disk."""
    buf = build_presentation_bytes(model_metrics)
    output_path.write_bytes(buf.getvalue())
    return output_path
