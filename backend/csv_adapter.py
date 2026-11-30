"""Flexible CSV schema adapter so any user-uploaded CSV works seamlessly."""

import re
from typing import Any, Dict, List, Tuple
import pandas as pd

from backend.domain_logic import (
    calculate_fixed_carbon,
    classify_coal_grade,
    mazumdar_gcv_estimate,
)


def _norm(name: str) -> str:
    """Normalize a column header to lowercase alphanumeric + underscore."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
    return cleaned.strip("_")


BOREHOLE_ALIASES: Dict[str, List[str]] = {
    "borehole_id": ["borehole_id", "borehole", "bh_id", "bhid", "bh", "hole_id", "well_id", "sample_id", "id"],
    "subsidiary": ["subsidiary", "company", "cil_subsidiary", "sub", "org", "organization", "division", "area"],
    "coalfield": ["coalfield", "coal_field", "field", "basin", "region"],
    "block_name": ["block_name", "block", "mine_name", "mine", "sector", "project"],
    "seam_name": ["seam_name", "seam", "coal_seam", "horizon", "layer"],
    "depth_m": ["depth_m", "depth", "total_depth", "hole_depth", "depth_meters", "from_m"],
    "seam_thickness_m": ["seam_thickness_m", "seam_thickness", "thickness_m", "thickness", "thick"],
    "lithology": ["lithology", "rock_type", "strata", "coal_type", "type"],
    "moisture_pct": ["moisture_pct", "moisture", "moist_pct", "moist", "m_pct", "m", "inherent_moisture", "moisture_content"],
    "ash_pct": ["ash_pct", "ash", "ash_content", "a_pct", "a"],
    "volatile_matter_pct": ["volatile_matter_pct", "volatile_matter", "vm_pct", "vm", "volatiles", "volatile"],
    "fixed_carbon_pct": ["fixed_carbon_pct", "fixed_carbon", "fc_pct", "fc"],
    "gcv_kcal_kg": ["gcv_kcal_kg", "gcv", "calorific_value", "gross_calorific_value", "kcal_kg", "calorific"],
    "coal_grade": ["coal_grade", "grade", "cil_grade"],
    "core_recovery_pct": ["core_recovery_pct", "core_recovery", "recovery_pct", "recovery"],
    "unfc_category": ["unfc_category", "unfc", "reserve_category", "category"],
}

OPERATIONS_ALIASES: Dict[str, List[str]] = {
    "quarter": ["quarter", "qtr", "period", "date", "month"],
    "quarter_index": ["quarter_index", "q_index", "idx"],
    "subsidiary": ["subsidiary", "company", "unit", "mine", "area"],
    "coal_production_mt": ["coal_production_mt", "coal_production", "production_mt", "production", "coal_mt", "output_mt", "output"],
    "overburden_mm3": ["overburden_mm3", "overburden", "ob_mm3", "ob", "waste_mm3"],
    "stripping_ratio": ["stripping_ratio", "sr", "strip_ratio"],
    "dispatch_mt": ["dispatch_mt", "dispatch", "offtake_mt", "offtake"],
    "hems_utilization_pct": ["hems_utilization_pct", "hemm_utilization", "utilization_pct", "utilization"],
    "oms_tonnes": ["oms_tonnes", "oms", "productivity"],
}

SAFETY_ALIASES: Dict[str, List[str]] = {
    "sensor_id": ["sensor_id", "sensor", "node_id", "id"],
    "subsidiary": ["subsidiary", "company", "mine", "area"],
    "block_name": ["block_name", "block", "mine_name", "sector"],
    "mine_type": ["mine_type", "type", "method"],
    "rmr_score": ["rmr_score", "rmr", "rock_mass_rating"],
    "methane_pct": ["methane_pct", "methane", "ch4_pct", "ch4"],
    "co_ppm": ["co_ppm", "co", "carbon_monoxide"],
    "depth_m": ["depth_m", "depth"],
    "water_seepage_lpm": ["water_seepage_lpm", "water_seepage", "seepage_lpm", "seepage", "water_lpm"],
    "slope_angle_deg": ["slope_angle_deg", "slope_angle", "slope", "bench_angle"],
    "risk_level": ["risk_level", "risk", "hazard_level", "status"],
}

ENV_ALIASES: Dict[str, List[str]] = {
    "subsidiary": ["subsidiary", "company", "mine", "area"],
    "pm10_ug_m3": ["pm10_ug_m3", "pm10", "dust_ug_m3", "dust"],
    "cpcb_limit_ug_m3": ["cpcb_limit_ug_m3", "cpcb_limit", "limit"],
    "mine_water_treated_pct": ["mine_water_treated_pct", "water_treated_pct", "water_treated"],
    "reclaimed_area_ha": ["reclaimed_area_ha", "reclaimed_ha", "reclaimed_area"],
    "excavated_area_ha": ["excavated_area_ha", "excavated_ha", "excavated_area"],
    "reclamation_pct": ["reclamation_pct", "reclamation"],
    "saplings_planted_thousands": ["saplings_planted_thousands", "saplings", "trees_planted"],
}

ALIAS_TABLES = {
    "boreholes": BOREHOLE_ALIASES,
    "operations": OPERATIONS_ALIASES,
    "safety": SAFETY_ALIASES,
    "environmental": ENV_ALIASES,
}


def _apply_alias_mapping(df: pd.DataFrame, aliases: Dict[str, List[str]]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Map matching CSV columns to canonical schema names while preserving extra columns."""
    out = df.copy()
    norm_to_orig = {_norm(c): c for c in out.columns}
    mapped: Dict[str, str] = {}

    for canonical, candidate_list in aliases.items():
        if canonical in out.columns:
            continue
        for cand in candidate_list:
            if cand in norm_to_orig:
                orig_col = norm_to_orig[cand]
                out[canonical] = out[orig_col]
                mapped[orig_col] = canonical
                break
    return out, mapped


def _to_numeric_col(series: pd.Series, default_val: float) -> pd.Series:
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    nums = pd.to_numeric(cleaned, errors="coerce")
    return nums.fillna(default_val)


def adapt_uploaded_csv(df: pd.DataFrame, dataset_type: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Adapt any uploaded CSV into the canonical CMPDI/CIL dataset schema.
    Never fails on missing optional/required columns; instead maps aliases,
    computes derived domain fields, and fills safe defaults where needed.
    """
    aliases = ALIAS_TABLES[dataset_type]
    adapted, mapped_cols = _apply_alias_mapping(df, aliases)
    defaulted_cols: List[str] = []
    derived_cols: List[str] = []
    n = len(adapted)

    if dataset_type == "boreholes":
        if "borehole_id" not in adapted.columns:
            adapted["borehole_id"] = [f"BH-CSV-{i + 1:03d}" for i in range(n)]
            defaulted_cols.append("borehole_id")
        if "subsidiary" not in adapted.columns:
            adapted["subsidiary"] = "CMPDI"
            defaulted_cols.append("subsidiary")
        else:
            adapted["subsidiary"] = adapted["subsidiary"].fillna("CMPDI").astype(str).str.strip()

        numeric_defaults = {
            "moisture_pct": 4.5,
            "ash_pct": 28.0,
            "volatile_matter_pct": 26.0,
            "depth_m": 150.0,
            "seam_thickness_m": 5.5,
            "core_recovery_pct": 90.0,
        }
        for col, dval in numeric_defaults.items():
            if col not in adapted.columns:
                adapted[col] = dval
                defaulted_cols.append(col)
            else:
                adapted[col] = _to_numeric_col(adapted[col], dval)

        if "fixed_carbon_pct" not in adapted.columns:
            adapted["fixed_carbon_pct"] = [
                calculate_fixed_carbon(m, a, v)
                for m, a, v in zip(adapted["moisture_pct"], adapted["ash_pct"], adapted["volatile_matter_pct"])
            ]
            derived_cols.append("fixed_carbon_pct")
        else:
            adapted["fixed_carbon_pct"] = _to_numeric_col(adapted["fixed_carbon_pct"], 40.0)

        if "gcv_kcal_kg" not in adapted.columns:
            adapted["gcv_kcal_kg"] = [
                mazumdar_gcv_estimate(m, a) for m, a in zip(adapted["moisture_pct"], adapted["ash_pct"])
            ]
            derived_cols.append("gcv_kcal_kg")
        else:
            adapted["gcv_kcal_kg"] = _to_numeric_col(adapted["gcv_kcal_kg"], 4800.0)

        if "coal_grade" not in adapted.columns:
            adapted["coal_grade"] = [classify_coal_grade(g)["grade"] for g in adapted["gcv_kcal_kg"]]
            derived_cols.append("coal_grade")

        for col, dval in [
            ("coalfield", "Uploaded Coalfield"),
            ("block_name", "Uploaded Block"),
            ("seam_name", "Seam-I"),
            ("lithology", "Bituminous Coal"),
            ("unfc_category", "G2 (Indicated)"),
        ]:
            if col not in adapted.columns:
                adapted[col] = dval
                defaulted_cols.append(col)

    elif dataset_type == "operations":
        if "subsidiary" not in adapted.columns:
            adapted["subsidiary"] = "CMPDI"
            defaulted_cols.append("subsidiary")
        if "quarter" not in adapted.columns:
            adapted["quarter"] = [f"2026-Q{(i % 4) + 1}" for i in range(n)]
            defaulted_cols.append("quarter")
        if "quarter_index" not in adapted.columns:
            adapted["quarter_index"] = list(range(1, n + 1))
            derived_cols.append("quarter_index")
        else:
            adapted["quarter_index"] = _to_numeric_col(adapted["quarter_index"], 1.0).astype(int)

        if "coal_production_mt" not in adapted.columns:
            adapted["coal_production_mt"] = 12.5
            defaulted_cols.append("coal_production_mt")
        else:
            adapted["coal_production_mt"] = _to_numeric_col(adapted["coal_production_mt"], 12.5)

        if "overburden_mm3" not in adapted.columns:
            adapted["overburden_mm3"] = (adapted["coal_production_mt"] * 2.5).round(2)
            derived_cols.append("overburden_mm3")
        else:
            adapted["overburden_mm3"] = _to_numeric_col(adapted["overburden_mm3"], 30.0)

        if "stripping_ratio" not in adapted.columns:
            adapted["stripping_ratio"] = [
                round(ob / max(coal, 0.1), 2)
                for ob, coal in zip(adapted["overburden_mm3"], adapted["coal_production_mt"])
            ]
            derived_cols.append("stripping_ratio")
        else:
            adapted["stripping_ratio"] = _to_numeric_col(adapted["stripping_ratio"], 2.5)

        if "dispatch_mt" not in adapted.columns:
            adapted["dispatch_mt"] = (adapted["coal_production_mt"] * 0.96).round(2)
            derived_cols.append("dispatch_mt")
        else:
            adapted["dispatch_mt"] = _to_numeric_col(adapted["dispatch_mt"], 12.0)

        for col, dval in [("hems_utilization_pct", 80.0), ("oms_tonnes", 10.5)]:
            if col not in adapted.columns:
                adapted[col] = dval
                defaulted_cols.append(col)
            else:
                adapted[col] = _to_numeric_col(adapted[col], dval)

    elif dataset_type == "safety":
        if "sensor_id" not in adapted.columns:
            adapted["sensor_id"] = [f"SNS-CSV-{i + 1:03d}" for i in range(n)]
            defaulted_cols.append("sensor_id")
        if "subsidiary" not in adapted.columns:
            adapted["subsidiary"] = "CMPDI"
            defaulted_cols.append("subsidiary")
        for col, dval in [("block_name", "Uploaded Block"), ("mine_type", "Opencast")]:
            if col not in adapted.columns:
                adapted[col] = dval
                defaulted_cols.append(col)

        for col, dval in [
            ("rmr_score", 52.0),
            ("methane_pct", 0.25),
            ("co_ppm", 12.0),
            ("depth_m", 180.0),
            ("water_seepage_lpm", 250.0),
            ("slope_angle_deg", 38.0),
        ]:
            if col not in adapted.columns:
                adapted[col] = dval
                defaulted_cols.append(col)
            else:
                adapted[col] = _to_numeric_col(adapted[col], dval)

        if "risk_level" not in adapted.columns:
            risks = []
            for rmr, ch4, co in zip(adapted["rmr_score"], adapted["methane_pct"], adapted["co_ppm"]):
                if ch4 >= 1.25 or rmr < 30 or co >= 50:
                    risks.append("Critical")
                elif ch4 >= 0.75 or rmr < 42 or co >= 25:
                    risks.append("High")
                elif rmr < 55:
                    risks.append("Medium")
                else:
                    risks.append("Low")
            adapted["risk_level"] = risks
            derived_cols.append("risk_level")

    elif dataset_type == "environmental":
        if "subsidiary" not in adapted.columns:
            adapted["subsidiary"] = "CMPDI"
            defaulted_cols.append("subsidiary")
        for col, dval in [
            ("pm10_ug_m3", 78.0),
            ("cpcb_limit_ug_m3", 100.0),
            ("mine_water_treated_pct", 90.0),
            ("reclaimed_area_ha", 250.0),
            ("excavated_area_ha", 350.0),
            ("saplings_planted_thousands", 450.0),
        ]:
            if col not in adapted.columns:
                adapted[col] = dval
                defaulted_cols.append(col)
            else:
                adapted[col] = _to_numeric_col(adapted[col], dval)

        if "reclamation_pct" not in adapted.columns:
            adapted["reclamation_pct"] = [
                round((rec / max(exc, 1.0)) * 100.0, 1)
                for rec, exc in zip(adapted["reclaimed_area_ha"], adapted["excavated_area_ha"])
            ]
            derived_cols.append("reclamation_pct")
        else:
            adapted["reclamation_pct"] = _to_numeric_col(adapted["reclamation_pct"], 70.0)

    info = {
        "original_columns": list(df.columns),
        "mapped_columns": mapped_cols,
        "derived_columns": derived_cols,
        "defaulted_columns": defaulted_cols,
    }
    return adapted, info
