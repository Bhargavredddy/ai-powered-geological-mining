"""Domain-accurate geological, mining, and CIL/CMPDI compliance calculations."""

from typing import Dict, List, Tuple


CIL_SUBSIDIARIES: Dict[str, Dict[str, str]] = {
    "CMPDI": {
        "name": "Central Mine Planning & Design Institute Ltd.",
        "hq": "Ranchi, Jharkhand",
        "primary_coalfield": "Pan-India Exploration & Planning",
        "role": "Exploration, Resource Estimation & Mine Planning",
    },
    "BCCL": {
        "name": "Bharat Coking Coal Limited",
        "hq": "Dhanbad, Jharkhand",
        "primary_coalfield": "Jharia Coalfield",
        "role": "Prime Coking Coal Production",
    },
    "ECL": {
        "name": "Eastern Coalfields Limited",
        "hq": "Sanctoria, West Bengal",
        "primary_coalfield": "Raniganj & Rajmahal Coalfields",
        "role": "High-Grade Non-Coking & Semi-Coking Coal",
    },
    "CCL": {
        "name": "Central Coalfields Limited",
        "hq": "Ranchi, Jharkhand",
        "primary_coalfield": "North & South Karanpura, Bokaro",
        "role": "Coking & Thermal Coal Operations",
    },
    "SECL": {
        "name": "South Eastern Coalfields Limited",
        "hq": "Bilaspur, Chhattisgarh",
        "primary_coalfield": "Korba, Gevra & Dipka Coalfields",
        "role": "Mega Opencast Thermal Coal Production",
    },
    "MCL": {
        "name": "Mahanadi Coalfields Limited",
        "hq": "Sambalpur, Odisha",
        "primary_coalfield": "Talcher & Ib Valley Coalfields",
        "role": "Highest Volume Thermal Coal Subsidiary",
    },
    "NCL": {
        "name": "Northern Coalfields Limited",
        "hq": "Singrauli, Madhya Pradesh",
        "primary_coalfield": "Singrauli Coalfield",
        "role": "Mechanized Opencast Power-Grade Coal",
    },
    "WCL": {
        "name": "Western Coalfields Limited",
        "hq": "Nagpur, Maharashtra",
        "primary_coalfield": "Wardha Valley & Pench-Kanhan",
        "role": "Underground & Opencast Coal Supply",
    },
}

# Official Ministry of Coal / CIL G1-G17 Non-Coking Coal Grading Bands (GCV in kcal/kg)
COAL_GRADE_BANDS: List[Tuple[str, float, float, str]] = [
    ("G1", 7001, 10000, "Superior Power / Industrial Grade"),
    ("G2", 6701, 7000, "Superior Thermal / Sponge Iron"),
    ("G3", 6401, 6700, "High-Calorific Thermal"),
    ("G4", 6101, 6400, "High-Calorific Thermal"),
    ("G5", 5801, 6100, "Premium Power Generation"),
    ("G6", 5501, 5800, "Standard Blended Power Grade"),
    ("G7", 5201, 5500, "Utility Power Grade"),
    ("G8", 4901, 5200, "Utility Power Grade"),
    ("G9", 4601, 4900, "Thermal Power Station Feed"),
    ("G10", 4301, 4600, "Thermal Power Station Feed"),
    ("G11", 4001, 4300, "Bulk Thermal Power Grade"),
    ("G12", 3701, 4000, "Bulk Thermal Power Grade"),
    ("G13", 3401, 3700, "Lower Thermal / FBC Boilers"),
    ("G14", 3101, 3400, "Lower Thermal / FBC Boilers"),
    ("G15", 2801, 3100, "Low-Grade Washery Reject/FBC"),
    ("G16", 2501, 2800, "Low-Grade Industrial"),
    ("G17", 2200, 2500, "Minimum Commercial Grade"),
]


def classify_coal_grade(gcv_kcal_kg: float) -> Dict[str, str]:
    """Map Gross Calorific Value (kcal/kg) to official CIL G1-G17 coal grade."""
    for grade, low, high, usage in COAL_GRADE_BANDS:
        if low <= gcv_kcal_kg <= high:
            return {"grade": grade, "band": f"{int(low)}-{int(high)} kcal/kg", "usage": usage}
    if gcv_kcal_kg > 7000:
        return {"grade": "G1", "band": ">7000 kcal/kg", "usage": "Superior Power / Industrial Grade"}
    return {"grade": "Ungraded", "band": "<2200 kcal/kg", "usage": "Carbonaceous Shale / Sub-grade"}


def calculate_fixed_carbon(moisture_pct: float, ash_pct: float, volatile_matter_pct: float) -> float:
    """Compute Fixed Carbon % = 100 - (M + A + VM), floored at 0."""
    fc = 100.0 - (moisture_pct + ash_pct + volatile_matter_pct)
    return round(max(0.0, fc), 2)


def mazumdar_gcv_estimate(moisture_pct: float, ash_pct: float) -> float:
    """
    CFRI / CMPDI Mazumdar empirical formula for Indian coal Gross Calorific Value (kcal/kg).
    GCV = 8555.56 - (94.44 * Moisture%) - (100.0 * Ash%)
    """
    gcv = 8555.56 - (94.44 * moisture_pct) - (100.0 * ash_pct)
    return round(max(1200.0, min(8200.0, gcv)), 1)


def estimate_specific_gravity(ash_pct: float) -> float:
    """Estimate coal specific gravity (t/m^3) from ash content using standard Indian coal correlation."""
    # Pure coal ~1.28 t/m^3; each 10% ash increases SG by ~0.085
    return round(1.28 + (ash_pct / 100.0) * 0.85, 3)


def estimate_unfc_tonnage_mt(area_sq_km: float, avg_thickness_m: float, avg_ash_pct: float) -> float:
    """
    Estimate coal reserve/resource tonnage in Million Tonnes (MT).
    Tonnage (MT) = Area (km^2) * Thickness (m) * Specific Gravity (t/m^3).
    """
    sg = estimate_specific_gravity(avg_ash_pct)
    return round(area_sq_km * avg_thickness_m * sg, 2)


def evaluate_dgms_safety_rules(
    rmr_score: float,
    methane_pct: float,
    co_ppm: float,
    water_seepage_lpm: float,
    slope_angle_deg: float,
) -> Dict[str, object]:
    """Evaluate deterministic DGMS / Coal Mines Regulations (CMR 2017) compliance triggers."""
    alerts: List[str] = []
    if methane_pct >= 1.25:
        alerts.append("CRITICAL: Methane >= 1.25% (CMR 2017 evacuation & power cut-off threshold).")
    elif methane_pct >= 0.75:
        alerts.append("WARNING: Elevated Methane (0.75%-1.24%) - increase auxiliary ventilation.")

    if co_ppm >= 50:
        alerts.append("CRITICAL: Carbon Monoxide >= 50 ppm - potential spontaneous heating / fire.")
    elif co_ppm >= 20:
        alerts.append("WARNING: Elevated CO (>= 20 ppm) - inspect goaf / sealing stoppings.")

    if rmr_score < 35:
        alerts.append("CRITICAL: Very Poor Rock Mass Rating (RMR < 35) - high roof fall hazard.")
    elif rmr_score < 50:
        alerts.append("WARNING: Fair/Weak Roof (RMR < 50) - denser roof bolting & cable supports advised.")

    if water_seepage_lpm >= 800:
        alerts.append("WARNING: Heavy strata seepage (>= 800 L/min) - check sump & dewatering pumps.")

    if slope_angle_deg > 52 and rmr_score < 55:
        alerts.append("WARNING: Steep bench slope with moderate RMR - monitor highwall stability.")

    return {
        "compliant": len([a for a in alerts if a.startswith("CRITICAL")]) == 0,
        "alerts": alerts,
    }
