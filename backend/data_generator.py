"""Generate realistic CMPDI/CIL datasets for boreholes, mining operations, safety, and ESG."""

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

from backend.domain_logic import (
    calculate_fixed_carbon,
    classify_coal_grade,
    mazumdar_gcv_estimate,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SUBSIDIARY_BLOCKS = {
    "BCCL": [("Jharia Block-II", "Jharia"), ("Moonidih Sector-A", "Jharia")],
    "ECL": [("Sonepur Bazari", "Raniganj"), ("Rajmahal Exp-III", "Rajmahal")],
    "CCL": [("Magadh-Sanghmitra", "North Karanpura"), ("Amrapali Block", "North Karanpura")],
    "SECL": [("Gevra Mega Block", "Korba"), ("Kusmunda East", "Korba")],
    "MCL": [("Bhubaneswari Block", "Talcher"), ("Lakhanpur Sector", "Ib Valley")],
    "NCL": [("Jayant Expansion", "Singrauli"), ("Nigahi West", "Singrauli")],
    "WCL": [("Penganga Block", "Wardha Valley"), ("Umrer Sector-B", "Nagpur")],
    "CMPDI": [("Mand-Raigarh Regional", "Mand-Raigarh"), ("Hasdeo-Arand Survey", "Hasdeo")],
}


def generate_borehole_dataset(n_rows: int = 160, seed: int = 42) -> pd.DataFrame:
    """Create realistic coal exploration borehole log records across CIL subsidiaries."""
    rng = np.random.default_rng(seed)
    rows = []
    subs = list(SUBSIDIARY_BLOCKS.keys())
    lithologies = ["Shaly Coal", "Banded Bituminous Coal", "Bright Coal", "Carb. Shale-Coal", "Coking Coal"]
    seams = ["Seam-I (Top)", "Seam-II (Middle)", "Seam-III (Main)", "Seam-IV (Bottom)"]

    for idx in range(1, n_rows + 1):
        sub = subs[idx % len(subs)]
        block, coalfield = SUBSIDIARY_BLOCKS[sub][idx % 2]
        bh_id = f"BH-{sub}-{idx:03d}"

        # BCCL/ECL tend to have higher-rank lower-ash coal; MCL/SECL/NCL thicker thermal seams
        if sub in ("BCCL", "ECL"):
            moisture = float(np.clip(rng.normal(2.2, 0.8), 0.8, 6.0))
            ash = float(np.clip(rng.normal(22.0, 5.5), 11.0, 42.0))
            vm = float(np.clip(rng.normal(25.0, 3.5), 16.0, 34.0))
            thickness = float(np.clip(rng.normal(3.8, 1.8), 1.0, 12.0))
            lith = rng.choice(["Coking Coal", "Bright Coal", "Banded Bituminous Coal"], p=[0.45, 0.35, 0.20])
        elif sub in ("SECL", "MCL", "NCL"):
            moisture = float(np.clip(rng.normal(5.8, 1.5), 2.5, 11.0))
            ash = float(np.clip(rng.normal(34.5, 6.5), 18.0, 52.0))
            vm = float(np.clip(rng.normal(27.5, 3.0), 19.0, 36.0))
            thickness = float(np.clip(rng.normal(14.5, 6.5), 3.0, 38.0))
            lith = rng.choice(["Banded Bituminous Coal", "Shaly Coal", "Carb. Shale-Coal"], p=[0.5, 0.35, 0.15])
        else:
            moisture = float(np.clip(rng.normal(4.5, 1.3), 1.5, 9.5))
            ash = float(np.clip(rng.normal(29.0, 6.0), 15.0, 48.0))
            vm = float(np.clip(rng.normal(26.0, 3.2), 18.0, 35.0))
            thickness = float(np.clip(rng.normal(6.5, 3.2), 1.2, 20.0))
            lith = rng.choice(lithologies)

        depth = float(np.clip(rng.normal(165.0, 75.0), 22.0, 480.0))
        fc = calculate_fixed_carbon(moisture, ash, vm)
        # Base Mazumdar GCV + slight geological rank & VM adjustment + realistic noise
        gcv = mazumdar_gcv_estimate(moisture, ash) + (vm - 26.0) * 14.0 + rng.normal(0.0, 95.0)
        gcv = round(float(np.clip(gcv, 2100.0, 7500.0)), 1)
        grade_info = classify_coal_grade(gcv)

        rows.append(
            {
                "borehole_id": bh_id,
                "subsidiary": sub,
                "coalfield": coalfield,
                "block_name": block,
                "seam_name": rng.choice(seams),
                "depth_m": round(depth, 1),
                "seam_thickness_m": round(thickness, 2),
                "lithology": str(lith),
                "moisture_pct": round(moisture, 2),
                "ash_pct": round(ash, 2),
                "volatile_matter_pct": round(vm, 2),
                "fixed_carbon_pct": fc,
                "gcv_kcal_kg": gcv,
                "coal_grade": grade_info["grade"],
                "core_recovery_pct": round(float(np.clip(rng.normal(91.5, 5.0), 68.0, 99.5)), 1),
                "unfc_category": str(rng.choice(["G1 (Proved)", "G2 (Indicated)", "G3 (Inferred)"], p=[0.55, 0.30, 0.15])),
            }
        )
    return pd.DataFrame(rows)


def generate_operations_dataset(seed: int = 42) -> pd.DataFrame:
    """Create 12 quarters of production, overburden, stripping ratio, and dispatch logs."""
    rng = np.random.default_rng(seed)
    base_coal_mt = {
        "MCL": 48.5,
        "SECL": 44.0,
        "NCL": 33.5,
        "CCL": 21.0,
        "WCL": 16.5,
        "BCCL": 9.8,
        "ECL": 12.2,
        "CMPDI": 0.4,  # Exploration / pilot bulk sample
    }
    quarters = [
        "2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4",
        "2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4",
        "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4",
    ]
    rows = []
    for sub, base in base_coal_mt.items():
        for q_idx, q_label in enumerate(quarters):
            # Realistic seasonal monsoon dip in Q3 (Jul-Sep) & steady annual YoY growth
            seasonal = 0.86 if q_label.endswith("Q3") else (1.08 if q_label.endswith("Q1") else 1.0)
            growth = 1.0 + 0.018 * q_idx
            coal_mt = round(float(base * seasonal * growth * rng.uniform(0.95, 1.05)), 2)
            strip_ratio = round(float(rng.uniform(1.6, 3.8) if sub != "BCCL" else rng.uniform(3.2, 5.1)), 2)
            ob_m3 = round(coal_mt * strip_ratio, 2)
            dispatch_mt = round(coal_mt * float(rng.uniform(0.94, 1.02)), 2)
            equip_util = round(float(np.clip(rng.normal(79.0, 5.5), 62.0, 93.0)), 1)
            oms = round(float(np.clip(rng.normal(14.5 if sub in ("MCL", "SECL", "NCL") else 6.8, 1.4), 2.5, 22.0)), 2)

            rows.append(
                {
                    "quarter": q_label,
                    "quarter_index": q_idx + 1,
                    "subsidiary": sub,
                    "coal_production_mt": coal_mt,
                    "overburden_mm3": ob_m3,
                    "stripping_ratio": strip_ratio,
                    "dispatch_mt": dispatch_mt,
                    "hems_utilization_pct": equip_util,
                    "oms_tonnes": oms,
                }
            )
    return pd.DataFrame(rows)


def generate_safety_dataset(n_rows: int = 200, seed: int = 42) -> pd.DataFrame:
    """Create geotechnical & gas-sensor monitoring logs for AI safety classification."""
    rng = np.random.default_rng(seed)
    subs = [s for s in SUBSIDIARY_BLOCKS.keys() if s != "CMPDI"]
    rows = []

    for idx in range(1, n_rows + 1):
        sub = subs[idx % len(subs)]
        block, _ = SUBSIDIARY_BLOCKS[sub][idx % 2]
        mine_type = "Underground" if sub in ("BCCL", "ECL", "WCL") and idx % 2 == 0 else "Opencast"

        rmr = float(np.clip(rng.normal(54.0, 15.0), 18.0, 88.0))
        ch4 = float(np.clip(rng.exponential(0.32 if mine_type == "Underground" else 0.08), 0.01, 2.3))
        co_ppm = float(np.clip(rng.exponential(11.0), 1.0, 85.0))
        depth = float(np.clip(rng.normal(240.0 if mine_type == "Underground" else 110.0, 75.0), 20.0, 520.0))
        seepage = float(np.clip(rng.normal(320.0, 240.0), 10.0, 1450.0))
        slope_deg = float(np.clip(rng.normal(40.0 if mine_type == "Opencast" else 28.0, 8.5), 15.0, 68.0))

        # Ground-truth risk score combining domain mechanics
        risk_score = (
            max(0.0, (55.0 - rmr) * 1.4)
            + (ch4 * 36.0)
            + (co_ppm * 0.65)
            + (seepage * 0.022)
            + max(0.0, (slope_deg - 45.0) * 1.5)
            + (depth * 0.04)
        )
        if risk_score >= 88 or ch4 >= 1.25 or rmr < 30 or co_ppm >= 50:
            risk_level = "Critical"
        elif risk_score >= 60 or ch4 >= 0.75 or rmr < 42:
            risk_level = "High"
        elif risk_score >= 38:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        rows.append(
            {
                "sensor_id": f"SNS-{sub}-{idx:03d}",
                "subsidiary": sub,
                "block_name": block,
                "mine_type": mine_type,
                "rmr_score": round(rmr, 1),
                "methane_pct": round(ch4, 2),
                "co_ppm": round(co_ppm, 1),
                "depth_m": round(depth, 1),
                "water_seepage_lpm": round(seepage, 1),
                "slope_angle_deg": round(slope_deg, 1),
                "risk_level": risk_level,
            }
        )
    return pd.DataFrame(rows)


def generate_environmental_dataset(seed: int = 42) -> pd.DataFrame:
    """Create environmental, air quality (PM10), mine water, and land reclamation metrics."""
    rng = np.random.default_rng(seed)
    subs = list(SUBSIDIARY_BLOCKS.keys())
    rows = []
    for sub in subs:
        pm10 = round(float(np.clip(rng.normal(78.0, 16.0), 42.0, 128.0)), 1)
        water_treated_pct = round(float(np.clip(rng.normal(89.5, 5.5), 72.0, 99.0)), 1)
        reclaimed_ha = round(float(rng.uniform(120.0, 680.0)), 1)
        total_excavated_ha = round(reclaimed_ha * float(rng.uniform(1.2, 1.7)), 1)
        trees_planted_k = round(reclaimed_ha * float(rng.uniform(1.8, 2.4)), 1)
        rows.append(
            {
                "subsidiary": sub,
                "pm10_ug_m3": pm10,
                "cpcb_limit_ug_m3": 100.0,
                "mine_water_treated_pct": water_treated_pct,
                "reclaimed_area_ha": reclaimed_ha,
                "excavated_area_ha": total_excavated_ha,
                "reclamation_pct": round((reclaimed_ha / total_excavated_ha) * 100.0, 1),
                "saplings_planted_thousands": trees_planted_k,
            }
        )
    return pd.DataFrame(rows)


def ensure_sample_datasets() -> Dict[str, pd.DataFrame]:
    """Ensure CSV files exist under data/ and load them as DataFrames."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    paths = {
        "boreholes": DATA_DIR / "borehole_logs.csv",
        "operations": DATA_DIR / "mining_operations.csv",
        "safety": DATA_DIR / "safety_sensor_logs.csv",
        "environmental": DATA_DIR / "environmental_logs.csv",
    }
    generators = {
        "boreholes": generate_borehole_dataset,
        "operations": generate_operations_dataset,
        "safety": generate_safety_dataset,
        "environmental": generate_environmental_dataset,
    }
    datasets: Dict[str, pd.DataFrame] = {}
    for key, path in paths.items():
        if not path.exists():
            df = generators[key]()
            try:
                df.to_csv(path, index=False)
            except OSError:
                pass
        else:
            df = pd.read_csv(path)
        datasets[key] = df
    return datasets
