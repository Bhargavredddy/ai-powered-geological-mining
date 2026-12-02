"""Pydantic schemas for request and response payloads."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class GCVPredictionRequest(BaseModel):
    moisture_pct: float = Field(..., ge=0.0, le=50.0, description="Moisture %")
    ash_pct: float = Field(..., ge=0.0, le=85.0, description="Ash %")
    volatile_matter_pct: float = Field(..., ge=0.0, le=60.0, description="Volatile Matter %")
    depth_m: float = Field(150.0, ge=5.0, le=1200.0, description="Seam Depth (m)")
    seam_thickness_m: float = Field(4.5, ge=0.3, le=80.0, description="Coal Seam Thickness (m)")


class SafetyPredictionRequest(BaseModel):
    rmr_score: float = Field(..., ge=0.0, le=100.0, description="Rock Mass Rating (0-100)")
    methane_pct: float = Field(..., ge=0.0, le=5.0, description="Methane concentration %")
    co_ppm: float = Field(..., ge=0.0, le=500.0, description="Carbon Monoxide (ppm)")
    depth_m: float = Field(..., ge=5.0, le=1200.0, description="Working depth (m)")
    water_seepage_lpm: float = Field(..., ge=0.0, le=5000.0, description="Water seepage (L/min)")
    slope_angle_deg: float = Field(38.0, ge=10.0, le=85.0, description="Bench/Slope angle (deg)")


class ProductionForecastRequest(BaseModel):
    subsidiary: str = Field(..., description="CIL Subsidiary code, e.g., SECL, MCL, BCCL")
    quarters_ahead: int = Field(2, ge=1, le=8, description="Number of quarters to forecast")


class CopilotQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Natural language question")
    subsidiary: Optional[str] = Field(None, description="Optional subsidiary filter")
    llm_api_key: Optional[str] = Field(None, description="Optional Gemini/OpenAI API key")
    uploaded_context: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional client-persisted uploaded CSV context for stateless serverless environments",
    )


class ReportGenerationRequest(BaseModel):
    report_type: str = Field(
        ...,
        description="geological | operations | safety | environmental",
    )
    subsidiary: str = Field("ALL", description="Subsidiary filter or ALL")
    block_name: Optional[str] = Field(None, description="Specific coalfield/block")
    prepared_by: str = Field("CMPDI AI Reporting Engine", description="Author/Officer name")
    include_ai_forecast: bool = Field(True, description="Include ML forecasts & risk analysis")
    custom_notes: Optional[str] = Field(None, description="Additional field observations")
    llm_api_key: Optional[str] = Field(None, description="Optional API key for narrative polish")


class ReportResponse(BaseModel):
    report_id: str
    title: str
    report_type: str
    subsidiary: str
    generated_at: str
    executive_summary: str
    kpis: Dict[str, Any]
    sections: List[Dict[str, Any]]
    recommendations: List[str]
    narrative_source: str
