"""FastAPI backend serving CMPDI/CIL datasets, ML inference, RAG Copilot, and reports."""

from io import StringIO
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd

from backend.csv_adapter import adapt_uploaded_csv
from backend.data_generator import ensure_sample_datasets
from backend.domain_logic import CIL_SUBSIDIARIES
from backend.ml_engine import MiningMLEngine
from backend.models import (
    CopilotQueryRequest,
    GCVPredictionRequest,
    ProductionForecastRequest,
    ReportGenerationRequest,
    SafetyPredictionRequest,
)
from backend.report_builder import (
    export_report_to_docx,
    export_report_to_xlsx,
    generate_structured_report,
)
from backend.ppt_builder import build_presentation_bytes

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="CMPDI / CIL AI-Powered Geological & Mining Reporting Solution",
    version="1.0.0",
    description="Automated Geological, Operational, Safety & ESG Reporting with ML & RAG Copilot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize datasets & train ML models on startup
DATASETS: Dict[str, pd.DataFrame] = ensure_sample_datasets()
ML_ENGINE = MiningMLEngine(DATASETS)
LAST_REPORT_CACHE: Dict[str, Dict[str, Any]] = {}


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "datasets_loaded": {k: len(v) for k, v in DATASETS.items()},
        "model_metrics": ML_ENGINE.model_metrics,
    }


@app.get("/api/overview")
def get_overview(subsidiary: str = "ALL") -> Dict[str, Any]:
    """Return executive KPIs, chart data, and subsidiary summary."""
    bh = DATASETS["boreholes"]
    ops = DATASETS["operations"]
    sf = DATASETS["safety"]
    env = DATASETS["environmental"]

    if subsidiary != "ALL":
        bh = bh[bh["subsidiary"] == subsidiary]
        ops = ops[ops["subsidiary"] == subsidiary]
        sf = sf[sf["subsidiary"] == subsidiary]
        env = env[env["subsidiary"] == subsidiary]

    latest_q = ops["quarter"].max() if not ops.empty else "N/A"
    latest_ops = ops[ops["quarter"] == latest_q] if not ops.empty else ops

    grade_dist = bh["coal_grade"].value_counts().to_dict() if not bh.empty else {}
    risk_dist = sf["risk_level"].value_counts().to_dict() if not sf.empty else {}

    prod_trend = (
        ops.groupby("quarter", as_index=False)[["coal_production_mt", "overburden_mm3"]]
        .sum()
        .to_dict(orient="records")
        if not ops.empty
        else []
    )

    sub_prod = (
        latest_ops.groupby("subsidiary", as_index=False)[["coal_production_mt", "stripping_ratio"]]
        .mean()
        .to_dict(orient="records")
        if not latest_ops.empty
        else []
    )

    return {
        "subsidiaries": CIL_SUBSIDIARIES,
        "selected_subsidiary": subsidiary,
        "kpis": {
            "total_boreholes": int(len(bh)),
            "mean_gcv_kcal_kg": round(float(bh["gcv_kcal_kg"].mean()), 1) if not bh.empty else 0.0,
            "mean_seam_thickness_m": round(float(bh["seam_thickness_m"].mean()), 2) if not bh.empty else 0.0,
            "latest_quarter": latest_q,
            "latest_coal_mt": round(float(latest_ops["coal_production_mt"].sum()), 2) if not latest_ops.empty else 0.0,
            "critical_high_alerts": int(sf["risk_level"].isin(["Critical", "High"]).sum()) if not sf.empty else 0,
            "mean_reclamation_pct": round(float(env["reclamation_pct"].mean()), 1) if not env.empty else 0.0,
        },
        "charts": {
            "grade_distribution": grade_dist,
            "risk_distribution": risk_dist,
            "production_trend": prod_trend,
            "subsidiary_latest": sub_prod,
            "borehole_scatter": bh.head(120)[
                ["borehole_id", "subsidiary", "ash_pct", "gcv_kcal_kg", "seam_thickness_m", "coal_grade"]
            ].to_dict(orient="records"),
        },
        "model_metrics": ML_ENGINE.model_metrics,
    }


@app.get("/api/datasets/{dataset_name}")
def get_dataset(dataset_name: str, subsidiary: str = "ALL", limit: int = 100) -> Dict[str, Any]:
    if dataset_name not in DATASETS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_name}' not found")
    df = DATASETS[dataset_name]
    if subsidiary != "ALL" and "subsidiary" in df.columns:
        df = df[df["subsidiary"] == subsidiary]
    return {
        "dataset": dataset_name,
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "rows": df.head(limit).to_dict(orient="records"),
    }


@app.post("/api/datasets/upload")
async def upload_borehole_csv(
    dataset_type: str = Form("boreholes"),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    """Ingest user CSV data, auto-compute derived geological fields, and retrain ML models."""
    if dataset_type not in DATASETS:
        raise HTTPException(status_code=400, detail="dataset_type must be boreholes, operations, safety, or environmental")

    content = await file.read()
    decoded = None
    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            decoded = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise HTTPException(status_code=400, detail="Could not decode CSV text encoding")

    try:
        raw_df = pd.read_csv(StringIO(decoded))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    if raw_df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty")

    df, adaptation = adapt_uploaded_csv(raw_df, dataset_type)

    DATASETS[dataset_type] = df
    metrics = ML_ENGINE.retrain_all(DATASETS)
    return {
        "message": f"Adapted and ingested {len(df)} rows into '{dataset_type}' and retrained AI models.",
        "rows": int(len(df)),
        "adaptation": adaptation,
        "model_metrics": metrics,
    }


@app.post("/api/datasets/reset")
def reset_datasets() -> Dict[str, Any]:
    """Reload default CMPDI/CIL sample datasets and retrain all ML models."""
    reloaded = ensure_sample_datasets()
    DATASETS.clear()
    DATASETS.update(reloaded)
    metrics = ML_ENGINE.retrain_all(DATASETS)
    return {
        "message": "Restored default CMPDI/CIL datasets and retrained AI models.",
        "datasets_loaded": {k: len(v) for k, v in DATASETS.items()},
        "model_metrics": metrics,
    }


@app.post("/api/predict/gcv")
def predict_gcv(req: GCVPredictionRequest) -> Dict[str, Any]:
    return ML_ENGINE.predict_gcv(
        moisture_pct=req.moisture_pct,
        ash_pct=req.ash_pct,
        volatile_matter_pct=req.volatile_matter_pct,
        depth_m=req.depth_m,
        seam_thickness_m=req.seam_thickness_m,
    )


@app.post("/api/predict/safety")
def predict_safety(req: SafetyPredictionRequest) -> Dict[str, Any]:
    return ML_ENGINE.predict_safety_risk(
        rmr_score=req.rmr_score,
        methane_pct=req.methane_pct,
        co_ppm=req.co_ppm,
        depth_m=req.depth_m,
        water_seepage_lpm=req.water_seepage_lpm,
        slope_angle_deg=req.slope_angle_deg,
    )


@app.post("/api/predict/forecast")
def predict_forecast(req: ProductionForecastRequest) -> Dict[str, Any]:
    try:
        return ML_ENGINE.forecast_production(req.subsidiary, req.quarters_ahead)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/copilot/query")
def query_copilot(req: CopilotQueryRequest) -> Dict[str, Any]:
    return ML_ENGINE.answer_copilot_query(
        question=req.question,
        subsidiary=req.subsidiary,
        llm_api_key=req.llm_api_key,
    )


@app.post("/api/reports/generate")
def generate_report(req: ReportGenerationRequest) -> Dict[str, Any]:
    try:
        report = generate_structured_report(
            report_type=req.report_type,
            subsidiary=req.subsidiary,
            datasets=DATASETS,
            ml_engine=ML_ENGINE,
            block_name=req.block_name,
            prepared_by=req.prepared_by,
            include_ai_forecast=req.include_ai_forecast,
            custom_notes=req.custom_notes,
            llm_api_key=req.llm_api_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    LAST_REPORT_CACHE[report["report_id"]] = report
    return report


@app.get("/api/reports/{report_id}/download/{fmt}")
def download_report(report_id: str, fmt: str):
    report = LAST_REPORT_CACHE.get(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report ID not found. Generate a report first.")

    fmt_lower = fmt.lower()
    if fmt_lower == "docx":
        buf = export_report_to_docx(report)
        return StreamingResponse(
            buf,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{report_id}.docx"'},
        )
    if fmt_lower == "xlsx":
        buf = export_report_to_xlsx(report)
        return StreamingResponse(
            buf,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{report_id}.xlsx"'},
        )
    if fmt_lower == "json":
        return JSONResponse(
            content=report,
            headers={"Content-Disposition": f'attachment; filename="{report_id}.json"'},
        )
    raise HTTPException(status_code=400, detail="Supported formats: docx, xlsx, json")


@app.get("/api/presentation/download")
def download_presentation():
    """Generate and download the 4-slide CMPDI/CIL executive PPTX deck."""
    buf = build_presentation_bytes(ML_ENGINE.model_metrics)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": 'attachment; filename="CMPDI_CIL_AI_Presentation.pptx"'},
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_home():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "CMPDI/CIL AI Reporting API running. Visit /docs for Swagger UI."}
