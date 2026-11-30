"""Real scikit-learn ML models, anomaly detection, forecasting, and RAG Copilot."""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from backend.domain_logic import (
    CIL_SUBSIDIARIES,
    calculate_fixed_carbon,
    classify_coal_grade,
    evaluate_dgms_safety_rules,
    mazumdar_gcv_estimate,
)


class MiningMLEngine:
    """Trains and serves all AI/ML models on CMPDI/CIL datasets."""

    def __init__(self, datasets: Dict[str, pd.DataFrame]) -> None:
        self.datasets = datasets
        self.gcv_model: Optional[RandomForestRegressor] = None
        self.safety_model: Optional[RandomForestClassifier] = None
        self.anomaly_model: Optional[IsolationForest] = None
        self.model_metrics: Dict[str, Any] = {}
        self.knowledge_docs: List[Dict[str, str]] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_matrix = None
        self.retrain_all(datasets)

    def retrain_all(self, datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Train/retrain all ML models and rebuild the RAG index."""
        self.datasets = datasets
        self._train_gcv_predictor(datasets["boreholes"])
        self._train_safety_classifier(datasets["safety"])
        self._train_anomaly_detector(datasets["boreholes"])
        self._build_rag_index(datasets)
        return self.model_metrics

    def _train_gcv_predictor(self, df: pd.DataFrame) -> None:
        features = [
            "moisture_pct",
            "ash_pct",
            "volatile_matter_pct",
            "fixed_carbon_pct",
            "depth_m",
            "seam_thickness_m",
        ]
        X = df[features].astype(float)
        y = df["gcv_kcal_kg"].astype(float)

        model = RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42)
        if len(df) >= 8:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            r2_val = r2_score(y_test, preds) if len(y_test) >= 2 else 1.0
            mae_val = mean_absolute_error(y_test, preds)
        else:
            model.fit(X, y)
            preds = model.predict(X)
            r2_val = r2_score(y, preds) if len(y) >= 2 else 1.0
            mae_val = mean_absolute_error(y, preds)

        self.gcv_model = model
        self.gcv_features = features
        self.model_metrics["gcv_predictor"] = {
            "algorithm": "RandomForestRegressor (120 trees)",
            "r2_score": round(float(r2_val), 3),
            "mae_kcal_kg": round(float(mae_val), 1),
            "training_samples": int(len(df)),
            "feature_importances": {
                col: round(float(imp), 3)
                for col, imp in zip(features, model.feature_importances_)
            },
        }

    def _train_safety_classifier(self, df: pd.DataFrame) -> None:
        features = [
            "rmr_score",
            "methane_pct",
            "co_ppm",
            "depth_m",
            "water_seepage_lpm",
            "slope_angle_deg",
        ]
        X = df[features].astype(float)
        y = df["risk_level"].astype(str)

        model = RandomForestClassifier(
            n_estimators=140, max_depth=10, class_weight="balanced", random_state=42
        )
        can_stratify = len(df) >= 10 and int(y.value_counts().min()) >= 2 and y.nunique() >= 2
        if len(df) >= 8:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y if can_stratify else None
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc_val = accuracy_score(y_test, preds)
        else:
            model.fit(X, y)
            preds = model.predict(X)
            acc_val = accuracy_score(y, preds)

        self.safety_model = model
        self.safety_features = features
        self.model_metrics["safety_classifier"] = {
            "algorithm": "RandomForestClassifier (140 trees, balanced)",
            "accuracy": round(float(acc_val), 3),
            "classes": list(model.classes_),
            "training_samples": int(len(df)),
            "feature_importances": {
                col: round(float(imp), 3)
                for col, imp in zip(features, model.feature_importances_)
            },
        }

    def _train_anomaly_detector(self, df: pd.DataFrame) -> None:
        features = [
            "moisture_pct",
            "ash_pct",
            "volatile_matter_pct",
            "gcv_kcal_kg",
            "core_recovery_pct",
        ]
        if len(df) < 3:
            self.anomaly_model = None
            self.anomaly_features = features
            self.model_metrics["anomaly_detector"] = {
                "algorithm": "IsolationForest (contamination=6%)",
                "flagged_count": 0,
                "total_scanned": int(len(df)),
                "flagged_boreholes": [],
            }
            return
        X = df[features].astype(float)
        iso = IsolationForest(contamination=0.06, random_state=42)
        labels = iso.fit_predict(X)
        scores = iso.decision_function(X)
        self.anomaly_model = iso
        self.anomaly_features = features

        anomaly_indices = np.where(labels == -1)[0]
        flagged = []
        for idx in anomaly_indices[:10]:
            row = df.iloc[int(idx)]
            flagged.append(
                {
                    "borehole_id": str(row["borehole_id"]),
                    "subsidiary": str(row["subsidiary"]),
                    "block_name": str(row["block_name"]),
                    "ash_pct": float(row["ash_pct"]),
                    "gcv_kcal_kg": float(row["gcv_kcal_kg"]),
                    "core_recovery_pct": float(row["core_recovery_pct"]),
                    "anomaly_score": round(float(scores[int(idx)]), 4),
                }
            )
        self.model_metrics["anomaly_detector"] = {
            "algorithm": "IsolationForest (contamination=6%)",
            "flagged_count": int(len(anomaly_indices)),
            "total_scanned": int(len(df)),
            "flagged_boreholes": flagged,
        }

    def predict_gcv(
        self,
        moisture_pct: float,
        ash_pct: float,
        volatile_matter_pct: float,
        depth_m: float,
        seam_thickness_m: float,
    ) -> Dict[str, Any]:
        """Predict GCV using RandomForestRegressor and compare with Mazumdar formula."""
        fc = calculate_fixed_carbon(moisture_pct, ash_pct, volatile_matter_pct)
        row = pd.DataFrame(
            [
                {
                    "moisture_pct": moisture_pct,
                    "ash_pct": ash_pct,
                    "volatile_matter_pct": volatile_matter_pct,
                    "fixed_carbon_pct": fc,
                    "depth_m": depth_m,
                    "seam_thickness_m": seam_thickness_m,
                }
            ]
        )
        ml_gcv = round(float(self.gcv_model.predict(row)[0]), 1)
        empirical_gcv = mazumdar_gcv_estimate(moisture_pct, ash_pct)
        grade_info = classify_coal_grade(ml_gcv)

        return {
            "predicted_gcv_kcal_kg": ml_gcv,
            "mazumdar_empirical_gcv": empirical_gcv,
            "fixed_carbon_pct": fc,
            "coal_grade": grade_info["grade"],
            "grade_band": grade_info["band"],
            "recommended_usage": grade_info["usage"],
            "model_r2": self.model_metrics["gcv_predictor"]["r2_score"],
            "feature_importances": self.model_metrics["gcv_predictor"]["feature_importances"],
        }

    def predict_safety_risk(
        self,
        rmr_score: float,
        methane_pct: float,
        co_ppm: float,
        depth_m: float,
        water_seepage_lpm: float,
        slope_angle_deg: float,
    ) -> Dict[str, Any]:
        """Predict geotechnical/gas hazard class and evaluate DGMS rules."""
        row = pd.DataFrame(
            [
                {
                    "rmr_score": rmr_score,
                    "methane_pct": methane_pct,
                    "co_ppm": co_ppm,
                    "depth_m": depth_m,
                    "water_seepage_lpm": water_seepage_lpm,
                    "slope_angle_deg": slope_angle_deg,
                }
            ]
        )
        pred_class = str(self.safety_model.predict(row)[0])
        probs = {
            str(cls): round(float(p) * 100.0, 1)
            for cls, p in zip(self.safety_model.classes_, self.safety_model.predict_proba(row)[0])
        }
        dgms = evaluate_dgms_safety_rules(
            rmr_score, methane_pct, co_ppm, water_seepage_lpm, slope_angle_deg
        )
        return {
            "predicted_risk_level": pred_class,
            "class_probabilities_pct": probs,
            "dgms_compliant": dgms["compliant"],
            "dgms_alerts": dgms["alerts"],
            "model_accuracy": self.model_metrics["safety_classifier"]["accuracy"],
            "feature_importances": self.model_metrics["safety_classifier"]["feature_importances"],
        }

    def forecast_production(self, subsidiary: str, quarters_ahead: int = 2) -> Dict[str, Any]:
        """Forecast quarterly coal production & stripping ratio with Ridge Regression + seasonality."""
        ops = self.datasets["operations"]
        sub_df = ops[ops["subsidiary"] == subsidiary].sort_values("quarter_index").copy()
        if sub_df.empty:
            raise ValueError(f"Unknown subsidiary '{subsidiary}'")

        sub_df["is_q3"] = sub_df["quarter"].str.endswith("Q3").astype(float)
        sub_df["is_q1"] = sub_df["quarter"].str.endswith("Q1").astype(float)

        X = sub_df[["quarter_index", "is_q3", "is_q1"]].values
        y_prod = sub_df["coal_production_mt"].values
        y_sr = sub_df["stripping_ratio"].values

        prod_reg = Ridge(alpha=1.0).fit(X, y_prod)
        sr_reg = Ridge(alpha=2.0).fit(X, y_sr)

        last_idx = int(sub_df["quarter_index"].max())
        last_q = str(sub_df.iloc[-1]["quarter"])
        if "-Q" in last_q:
            parts = last_q.split("-Q")
            try:
                year, q_num = int(parts[0]), int(parts[1])
            except ValueError:
                year, q_num = 2026, 4
        else:
            year, q_num = 2026, 4

        forecasts = []
        for step in range(1, quarters_ahead + 1):
            q_num += 1
            if q_num > 4:
                q_num = 1
                year += 1
            q_label = f"{year}-Q{q_num}"
            idx = last_idx + step
            x_next = np.array([[idx, 1.0 if q_num == 3 else 0.0, 1.0 if q_num == 1 else 0.0]])
            pred_prod = round(float(max(0.1, prod_reg.predict(x_next)[0])), 2)
            pred_sr = round(float(max(0.5, sr_reg.predict(x_next)[0])), 2)
            forecasts.append(
                {
                    "quarter": q_label,
                    "predicted_coal_mt": pred_prod,
                    "predicted_stripping_ratio": pred_sr,
                    "predicted_overburden_mm3": round(pred_prod * pred_sr, 2),
                }
            )

        return {
            "subsidiary": subsidiary,
            "historical": sub_df[["quarter", "coal_production_mt", "stripping_ratio"]].to_dict(
                orient="records"
            ),
            "forecasts": forecasts,
            "trend_slope_mt_per_quarter": round(float(prod_reg.coef_[0]), 3),
        }

    def _build_rag_index(self, datasets: Dict[str, pd.DataFrame]) -> None:
        """Build a TF-IDF knowledge base combining CMPDI/DGMS domain rules + live data stats."""
        docs: List[Dict[str, str]] = [
            {
                "topic": "Indian Coal Grading System (G1-G17)",
                "text": (
                    "Ministry of Coal and CIL classify non-coking coal into 17 grades from G1 to G17 "
                    "based on Gross Calorific Value (GCV) in kcal/kg. G1 exceeds 7000 kcal/kg, "
                    "G5 is 5801-6100 kcal/kg, G10 is 4301-4600 kcal/kg, and G17 is 2200-2500 kcal/kg. "
                    "Mazumdar empirical formula estimates GCV = 8555.56 - 94.44*Moisture - 100*Ash."
                ),
            },
            {
                "topic": "UNFC Geological Resource Classification",
                "text": (
                    "CMPDI prepares Geological Reports (GR) following UNFC and ISP norms. "
                    "Borehole grid spacing defines G1 (Proved), G2 (Indicated), and G3 (Inferred) reserves. "
                    "Resource Tonnage (MT) equals Area (km2) * Seam Thickness (m) * Specific Gravity (t/m3)."
                ),
            },
            {
                "topic": "DGMS & Coal Mines Regulations (CMR 2017) Safety",
                "text": (
                    "Under CMR 2017, Methane (CH4) at or above 1.25% requires immediate evacuation and "
                    "electrical power isolation. Carbon Monoxide (CO) >= 50 ppm signals spontaneous heating. "
                    "Rock Mass Rating (RMR) below 35 indicates poor roof stability requiring dense roof bolting."
                ),
            },
            {
                "topic": "Opencast Stripping Ratio & Production Seasonality",
                "text": (
                    "Stripping Ratio is Overburden removed (Mm3) divided by Coal produced (MT). "
                    "Lower stripping ratio means higher cost efficiency. Q3 (Jul-Sep) typically sees a "
                    "monsoon dip in coal excavation across SECL, MCL, and WCL, while Q1 and Q4 peak."
                ),
            },
        ]

        for code, info in CIL_SUBSIDIARIES.items():
            bh_sub = datasets["boreholes"][datasets["boreholes"]["subsidiary"] == code]
            op_sub = datasets["operations"][datasets["operations"]["subsidiary"] == code]
            sf_sub = datasets["safety"][datasets["safety"]["subsidiary"] == code]
            env_sub = datasets["environmental"][datasets["environmental"]["subsidiary"] == code]

            avg_gcv = round(float(bh_sub["gcv_kcal_kg"].mean()), 1) if not bh_sub.empty else 0.0
            avg_ash = round(float(bh_sub["ash_pct"].mean()), 1) if not bh_sub.empty else 0.0
            avg_thick = round(float(bh_sub["seam_thickness_m"].mean()), 1) if not bh_sub.empty else 0.0
            total_prod = round(float(op_sub["coal_production_mt"].sum()), 1) if not op_sub.empty else 0.0
            avg_sr = round(float(op_sub["stripping_ratio"].mean()), 2) if not op_sub.empty else 0.0
            high_crit = (
                int(sf_sub["risk_level"].isin(["High", "Critical"]).sum())
                if not sf_sub.empty
                else 0
            )
            pm10 = round(float(env_sub["pm10_ug_m3"].mean()), 1) if not env_sub.empty else 0.0

            docs.append(
                {
                    "topic": f"{code} - {info['name']}",
                    "text": (
                        f"{code} ({info['name']}) is headquartered in {info['hq']} covering {info['primary_coalfield']}. "
                        f"Role: {info['role']}. "
                        f"Borehole metrics: {len(bh_sub)} boreholes, average GCV {avg_gcv} kcal/kg, "
                        f"average Ash {avg_ash}%, average seam thickness {avg_thick} m. "
                        f"Operations: total logged production {total_prod} MT across 12 quarters, "
                        f"average stripping ratio {avg_sr}. Safety: {high_crit} High/Critical sensor alerts. "
                        f"Environment: mean PM10 is {pm10} ug/m3."
                    ),
                }
            )

        self.knowledge_docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform([d["topic"] + " " + d["text"] for d in docs])

    def answer_copilot_query(
        self,
        question: str,
        subsidiary: Optional[str] = None,
        llm_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve relevant facts via TF-IDF RAG and synthesize a clear answer."""
        enriched_q = f"{subsidiary} {question}" if subsidiary and subsidiary != "ALL" else question
        q_vec = self.vectorizer.transform([enriched_q])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(sims)[::-1][:3]

        retrieved = [
            {
                "topic": self.knowledge_docs[int(i)]["topic"],
                "excerpt": self.knowledge_docs[int(i)]["text"],
                "relevance": round(float(sims[int(i)]), 3),
            }
            for i in top_indices
        ]

        # Optional live Gemini API call if user supplies an API key
        if llm_api_key and llm_api_key.strip():
            context_block = "\n".join([f"- {r['topic']}: {r['excerpt']}" for r in retrieved])
            prompt = (
                "You are a CMPDI/Coal India Limited Geological & Mining AI Copilot. "
                "Answer concisely using only the verified data below.\n\n"
                f"Context:\n{context_block}\n\nQuestion: {question}"
            )
            try:
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={llm_api_key.strip()}",
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=12,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return {
                        "answer": text,
                        "mode": "Gemini Live LLM + TF-IDF RAG",
                        "sources": retrieved,
                    }
            except Exception:
                pass  # Fallback cleanly to deterministic RAG synthesis

        # Offline deterministic synthesis from top retrieved facts + live analytics
        bullet_facts = "\n".join([f"• **{r['topic']}**: {r['excerpt']}" for r in retrieved])
        answer = (
            f"Based on the CMPDI/CIL live dataset and DGMS/UNFC knowledge base:\n\n"
            f"{bullet_facts}"
        )
        return {
            "answer": answer,
            "mode": "Offline TF-IDF RAG Engine",
            "sources": retrieved,
        }
