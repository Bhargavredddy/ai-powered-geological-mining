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
        """Build a granular TF-IDF knowledge base combining CMPDI/DGMS rules + live stats."""
        docs: List[Dict[str, str]] = [
            {
                "topic": "Indian Coal Grading System (G1-G17)",
                "domain": "geology",
                "text": (
                    "Ministry of Coal and CIL classify non-coking coal into 17 grades from G1 to G17 "
                    "based on Gross Calorific Value (GCV) in kcal/kg. G1 exceeds 7000 kcal/kg, "
                    "G5 is 5801-6100 kcal/kg, G10 is 4301-4600 kcal/kg, and G17 is 2200-2500 kcal/kg."
                ),
            },
            {
                "topic": "Mazumdar Formula & Proximate Coal Analysis",
                "domain": "geology",
                "text": (
                    "Mazumdar empirical formula estimates Gross Calorific Value: "
                    "GCV = 8555.56 - 94.44 * Moisture% - 100 * Ash%. "
                    "Fixed Carbon% equals 100 - (Moisture% + Ash% + Volatile Matter%)."
                ),
            },
            {
                "topic": "UNFC Geological Resource Estimation",
                "domain": "geology",
                "text": (
                    "CMPDI Geological Reports (GR) follow UNFC norms with G1 (Proved), G2 (Indicated), and G3 (Inferred) categories. "
                    "In-situ Resource Tonnage (MT) = Area (km2) * Seam Thickness (m) * Specific Gravity (t/m3)."
                ),
            },
            {
                "topic": "DGMS & Coal Mines Regulations (CMR 2017) Safety Thresholds",
                "domain": "safety",
                "text": (
                    "Under DGMS CMR 2017, Methane (CH4) at or above 1.25% requires immediate evacuation and power cut-off. "
                    "Carbon Monoxide (CO) >= 50 ppm indicates potential spontaneous heating or underground fire. "
                    "Rock Mass Rating (RMR) below 35 indicates very poor roof stability requiring dense roof bolting."
                ),
            },
            {
                "topic": "Opencast Stripping Ratio & Q3 Monsoon Seasonality",
                "domain": "operations",
                "text": (
                    "Stripping Ratio is Overburden removed (Mm3) divided by Coal produced (MT); lower ratios mean better efficiency. "
                    "Q3 (Jul-Sep) experiences a seasonal monsoon dip across SECL, MCL, and WCL, while Q1 and Q4 peak."
                ),
            },
            {
                "topic": "Environmental CPCB PM10 & Land Reclamation ESG Norms",
                "domain": "environmental",
                "text": (
                    "CPCB ambient air quality PM10 limit is 100 ug/m3. ESG monitoring tracks mine water treatment %, "
                    "biological land reclamation % of excavated area, and native sapling afforestation."
                ),
            },
        ]

        anomalies = self.model_metrics.get("anomaly_detector", {}).get("flagged_boreholes", [])
        if anomalies:
            top_anom = ", ".join(f"{a['borehole_id']} ({a['subsidiary']}, Ash {a['ash_pct']}%, GCV {a['gcv_kcal_kg']})" for a in anomalies[:4])
            docs.append(
                {
                    "topic": "IsolationForest Core Log Anomaly Audit",
                    "domain": "geology",
                    "text": (
                        f"Unsupervised IsolationForest flagged {self.model_metrics['anomaly_detector']['flagged_count']} "
                        f"anomalous boreholes out of {self.model_metrics['anomaly_detector']['total_scanned']}. "
                        f"Examples requiring geologist audit: {top_anom}."
                    ),
                }
            )

        all_subs = sorted(set(CIL_SUBSIDIARIES.keys()) | set(datasets["boreholes"]["subsidiary"].astype(str).unique()))
        for code in all_subs:
            info = CIL_SUBSIDIARIES.get(
                code,
                {"name": code, "hq": "Regional Block", "primary_coalfield": "Uploaded Coalfield", "role": "Coal Operations"},
            )
            bh_sub = datasets["boreholes"][datasets["boreholes"]["subsidiary"] == code]
            op_sub = datasets["operations"][datasets["operations"]["subsidiary"] == code]
            sf_sub = datasets["safety"][datasets["safety"]["subsidiary"] == code]
            env_sub = datasets["environmental"][datasets["environmental"]["subsidiary"] == code]

            if not bh_sub.empty:
                avg_gcv = round(float(bh_sub["gcv_kcal_kg"].mean()), 1)
                avg_ash = round(float(bh_sub["ash_pct"].mean()), 1)
                avg_moist = round(float(bh_sub["moisture_pct"].mean()), 1)
                avg_thick = round(float(bh_sub["seam_thickness_m"].mean()), 1)
                top_grade = bh_sub["coal_grade"].mode().iloc[0] if not bh_sub["coal_grade"].empty else "N/A"
                docs.append(
                    {
                        "topic": f"{code} Coal Quality & Borehole Geology",
                        "domain": "geology",
                        "text": (
                            f"{code} ({info['primary_coalfield']}) has {len(bh_sub)} logged boreholes. "
                            f"Mean GCV is {avg_gcv} kcal/kg (dominant grade {top_grade}), mean Ash is {avg_ash}%, "
                            f"Moisture is {avg_moist}%, and mean seam thickness is {avg_thick} m."
                        ),
                    }
                )

            if not op_sub.empty:
                total_prod = round(float(op_sub["coal_production_mt"].sum()), 1)
                latest_q = op_sub["quarter"].max()
                latest_prod = round(float(op_sub[op_sub["quarter"] == latest_q]["coal_production_mt"].sum()), 1)
                avg_sr = round(float(op_sub["stripping_ratio"].mean()), 2)
                avg_util = round(float(op_sub["hems_utilization_pct"].mean()), 1)
                docs.append(
                    {
                        "topic": f"{code} Mining Production & Operations",
                        "domain": "operations",
                        "text": (
                            f"{code} ({info['name']}) produced {total_prod} MT cumulative coal ({latest_prod} MT in {latest_q}). "
                            f"Mean stripping ratio is {avg_sr}, with {avg_util}% HEMM equipment utilization."
                        ),
                    }
                )

            if not sf_sub.empty:
                crit = int((sf_sub["risk_level"] == "Critical").sum())
                high = int((sf_sub["risk_level"] == "High").sum())
                avg_rmr = round(float(sf_sub["rmr_score"].mean()), 1)
                max_ch4 = round(float(sf_sub["methane_pct"].max()), 2)
                docs.append(
                    {
                        "topic": f"{code} Mine Safety & Gas Monitoring",
                        "domain": "safety",
                        "text": (
                            f"{code} safety network monitors {len(sf_sub)} sensor nodes: {crit} Critical and {high} High-risk alerts. "
                            f"Mean Rock Mass Rating (RMR) is {avg_rmr} and peak recorded methane (CH4) is {max_ch4}%."
                        ),
                    }
                )

            if not env_sub.empty:
                pm10 = round(float(env_sub["pm10_ug_m3"].mean()), 1)
                recl = round(float(env_sub["reclamation_pct"].mean()), 1)
                water = round(float(env_sub["mine_water_treated_pct"].mean()), 1)
                trees = round(float(env_sub["saplings_planted_thousands"].sum()), 1)
                docs.append(
                    {
                        "topic": f"{code} Environmental & ESG Metrics",
                        "domain": "environmental",
                        "text": (
                            f"{code} environmental scorecard: mean PM10 dust is {pm10} ug/m3 (CPCB limit 100), "
                            f"mine water treatment is {water}%, land reclamation is {recl}%, and {trees}k saplings planted."
                        ),
                    }
                )

        self.knowledge_docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.doc_matrix = self.vectorizer.fit_transform([d["topic"] + " " + d["text"] for d in docs])

    def _extract_query_signals(self, question: str, subsidiary: Optional[str]) -> Dict[str, Any]:
        """Extract normalized keywords, mentioned subsidiaries, and user intent."""
        import re

        q_lower = question.lower()
        tokens = re.findall(r"[a-z0-9]+", q_lower)
        stopwords = {
            "the", "is", "are", "was", "were", "what", "which", "who", "how", "why", "when", "where",
            "and", "or", "for", "with", "about", "into", "from", "that", "this", "these", "those",
            "in", "on", "at", "to", "of", "by", "as", "an", "a", "can", "you", "tell", "me", "give",
            "show", "summarize", "summary", "explain", "describe", "please", "using", "based",
        }
        keywords = [t for t in tokens if t not in stopwords and len(t) > 1]

        synonym_map = {
            "calorific": "gcv calorific",
            "heat": "gcv calorific",
            "quality": "gcv ash grade coal",
            "gas": "methane ch4 co safety",
            "danger": "critical high safety risk cmr",
            "hazard": "critical high safety risk cmr",
            "roof": "rmr roof safety",
            "output": "production coal_production_mt mt",
            "monsoon": "q3 monsoon seasonal production",
            "rain": "q3 monsoon seasonal production",
            "dust": "pm10 environmental cpcb",
            "green": "reclamation saplings environmental",
            "trees": "saplings reclamation environmental",
            "water": "water seepage treated",
            "outlier": "anomaly isolationforest core",
            "anomalies": "anomaly isolationforest core",
            "reserve": "unfc tonnage resource",
            "reserves": "unfc tonnage resource",
        }
        expanded_terms = list(keywords)
        for kw in keywords:
            if kw in synonym_map:
                expanded_terms.append(synonym_map[kw])

        all_subs = set(CIL_SUBSIDIARIES.keys()) | set(self.datasets["boreholes"]["subsidiary"].astype(str).unique())
        mentioned_subs = [code for code in sorted(all_subs) if re.search(rf"\b{re.escape(code.lower())}\b", q_lower)]
        if not mentioned_subs and subsidiary and subsidiary != "ALL":
            mentioned_subs = [subsidiary]

        return {
            "keywords": list(dict.fromkeys(keywords)),
            "expanded_query": " ".join(expanded_terms) if expanded_terms else question,
            "mentioned_subs": mentioned_subs,
            "is_compare": any(w in q_lower for w in ("compare", "vs", "versus", "difference", "between")),
            "is_ranking": any(w in q_lower for w in ("highest", "top", "best", "most", "maximum", "largest", "lowest", "worst", "least", "minimum")),
            "want_lowest": any(w in q_lower for w in ("lowest", "worst", "least", "minimum")),
        }

    def _summarize_live_analytics(self, question: str, signals: Dict[str, Any]) -> Optional[str]:
        """Generate a direct, keyword-focused summary from live DataFrames when applicable."""
        q_lower = question.lower()
        subs = signals["mentioned_subs"]
        bh = self.datasets["boreholes"]
        ops = self.datasets["operations"]
        sf = self.datasets["safety"]
        env = self.datasets["environmental"]

        # 1. Multi-subsidiary comparison
        if signals["is_compare"] and len(subs) >= 2:
            lines = [f"**Comparison ({' vs '.join(subs)})** based on live CMPDI/CIL records:"]
            for s in subs:
                bh_s = bh[bh["subsidiary"] == s]
                op_s = ops[ops["subsidiary"] == s]
                sf_s = sf[sf["subsidiary"] == s]
                parts = []
                if not bh_s.empty:
                    parts.append(
                        f"Boreholes: {len(bh_s)}, Mean GCV **{bh_s['gcv_kcal_kg'].mean():.1f} kcal/kg**, "
                        f"Ash **{bh_s['ash_pct'].mean():.1f}%**, Thickness **{bh_s['seam_thickness_m'].mean():.1f} m**"
                    )
                if not op_s.empty:
                    parts.append(
                        f"Output: **{op_s['coal_production_mt'].sum():.1f} MT**, "
                        f"Stripping Ratio **{op_s['stripping_ratio'].mean():.2f}**"
                    )
                if not sf_s.empty:
                    crit_hi = int(sf_s["risk_level"].isin(["Critical", "High"]).sum())
                    parts.append(f"Safety: **{crit_hi} High/Critical alerts**, Mean RMR **{sf_s['rmr_score'].mean():.1f}**")
                lines.append(f"• **{s}**: " + (" | ".join(parts) if parts else "No records available."))

            # Highlight key winner by query keywords
            if any(k in q_lower for k in ("gcv", "quality", "calorific", "grade", "ash")):
                gcv_means = {s: bh[bh["subsidiary"] == s]["gcv_kcal_kg"].mean() for s in subs if not bh[bh["subsidiary"] == s].empty}
                if len(gcv_means) >= 2:
                    best = max(gcv_means, key=gcv_means.get)
                    lines.append(f"\n**Keyword Summary (Coal Quality):** **{best}** has higher average calorific value (**{gcv_means[best]:.1f} kcal/kg**) and lower thermal dilution.")
            elif any(k in q_lower for k in ("production", "output", "coal", "stripping")):
                prod_sums = {s: ops[ops["subsidiary"] == s]["coal_production_mt"].sum() for s in subs if not ops[ops["subsidiary"] == s].empty}
                if len(prod_sums) >= 2:
                    top_p = max(prod_sums, key=prod_sums.get)
                    lines.append(f"\n**Keyword Summary (Production):** **{top_p}** leads output with **{prod_sums[top_p]:.1f} MT** logged.")
            return "\n".join(lines)

        # 2. Ranking / Top / Lowest queries
        if signals["is_ranking"]:
            asc = signals["want_lowest"]
            direction = "Lowest" if asc else "Highest"
            if any(k in q_lower for k in ("production", "output", "coal", "produce", "tonnage", "mt")) and not any(k in q_lower for k in ("gcv", "ash", "grade")):
                ranked = ops.groupby("subsidiary")["coal_production_mt"].sum().sort_values(ascending=asc)
                top3 = ", ".join(f"**{k}** ({v:.1f} MT)" for k, v in ranked.head(3).items())
                return (
                    f"**{direction} Coal Production Ranking (12 Quarters):** {top3}.\n"
                    f"• **Seasonal Note:** Across major opencast subsidiaries, **Q3 (Jul–Sep)** sees a ~14% monsoon dip while **Q1** peaks."
                )
            if any(k in q_lower for k in ("gcv", "calorific", "quality", "grade")):
                ranked = bh.groupby("subsidiary")["gcv_kcal_kg"].mean().sort_values(ascending=asc)
                top3 = ", ".join(f"**{k}** ({v:.1f} kcal/kg)" for k, v in ranked.head(3).items())
                return f"**{direction} Coal Quality (Mean GCV):** {top3}."
            if any(k in q_lower for k in ("ash",)):
                ranked = bh.groupby("subsidiary")["ash_pct"].mean().sort_values(ascending=asc)
                top3 = ", ".join(f"**{k}** ({v:.1f}%)" for k, v in ranked.head(3).items())
                return f"**{direction} Mean Ash Content:** {top3}."
            if any(k in q_lower for k in ("safety", "risk", "alert", "critical", "methane", "ch4")):
                counts = sf[sf["risk_level"].isin(["Critical", "High"])].groupby("subsidiary").size().sort_values(ascending=asc)
                top3 = ", ".join(f"**{k}** ({int(v)} alerts)" for k, v in counts.head(3).items())
                return f"**{direction} High/Critical Safety Alerts:** {top3}."
            if any(k in q_lower for k in ("pm10", "dust", "reclamation", "environment", "esg")):
                col = "reclamation_pct" if "reclam" in q_lower else "pm10_ug_m3"
                label = "Land Reclamation (%)" if col == "reclamation_pct" else "PM10 Dust (ug/m3)"
                ranked = env.set_index("subsidiary")[col].sort_values(ascending=asc)
                top3 = ", ".join(f"**{k}** ({v:.1f})" for k, v in ranked.head(3).items())
                return f"**{direction} {label}:** {top3}."

        # 3. Anomaly queries
        if any(k in q_lower for k in ("anomaly", "anomalies", "outlier", "core recovery", "audit", "suspicious")):
            anom_info = self.model_metrics.get("anomaly_detector", {})
            flagged = anom_info.get("flagged_boreholes", [])
            if subs:
                flagged = [a for a in flagged if a["subsidiary"] in subs]
            if flagged:
                items = "\n".join(
                    f"• **{a['borehole_id']}** ({a['subsidiary']} — {a['block_name']}): Ash **{a['ash_pct']}%**, "
                    f"GCV **{a['gcv_kcal_kg']} kcal/kg**, Core Recovery **{a['core_recovery_pct']}%**"
                    for a in flagged[:5]
                )
                return f"**IsolationForest Anomaly Summary ({len(flagged)} shown):**\n{items}"

        return None

    def answer_copilot_query(
        self,
        question: str,
        subsidiary: Optional[str] = None,
        llm_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve relevant facts via keyword-expanded TF-IDF RAG and synthesize a focused summary."""
        import re

        signals = self._extract_query_signals(question, subsidiary)
        rag_query = signals["expanded_query"]
        if signals["mentioned_subs"]:
            rag_query = " ".join(signals["mentioned_subs"]) + " " + rag_query

        q_vec = self.vectorizer.transform([rag_query])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()

        # Boost exact subsidiary matches so questions about a subsidiary prioritize its chunks
        for idx, doc in enumerate(self.knowledge_docs):
            for s in signals["mentioned_subs"]:
                if doc["topic"].startswith(f"{s} "):
                    sims[idx] += 0.18

        ranked_indices = np.argsort(sims)[::-1]
        relevant_indices = [int(i) for i in ranked_indices if sims[int(i)] > 0.04][:4]
        if not relevant_indices:
            relevant_indices = [int(i) for i in ranked_indices[:3]]

        retrieved = [
            {
                "topic": self.knowledge_docs[i]["topic"],
                "excerpt": self.knowledge_docs[i]["text"],
                "relevance": round(float(min(1.0, sims[i])), 3),
            }
            for i in relevant_indices
        ]

        # Optional live Gemini API call if user supplies an API key
        if llm_api_key and llm_api_key.strip():
            context_block = "\n".join([f"- {r['topic']}: {r['excerpt']}" for r in retrieved])
            prompt = (
                "You are a CMPDI/Coal India Limited Geological & Mining AI Copilot. "
                "Summarize concisely using the user's keywords and only the verified context below.\n\n"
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
                        "keywords_used": signals["keywords"],
                        "mode": "Live LLM + Keyword RAG",
                        "sources": retrieved,
                    }
            except Exception:
                pass

        # 1) Try structured keyword-driven live analytics summary first
        live_summary = self._summarize_live_analytics(question, signals)

        # 2) Sentence-level keyword-extractive summarization over retrieved RAG chunks
        kw_set = set(signals["keywords"]) | set(re.findall(r"[a-z0-9]+", signals["expanded_query"].lower()))
        scored_sentences: List[tuple[float, str, str]] = []
        seen_sents = set()
        for r in retrieved:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r["excerpt"]) if s.strip()]
            for sent in sents:
                if sent in seen_sents:
                    continue
                seen_sents.add(sent)
                sent_tokens = set(re.findall(r"[a-z0-9]+", sent.lower()))
                overlap = len(kw_set & sent_tokens)
                score = overlap * 1.5 + r["relevance"]
                scored_sentences.append((score, r["topic"], sent))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        max_rel = max((r["relevance"] for r in retrieved), default=0.0)

        if live_summary:
            extra_highlights = [
                f"• **{topic}**: {sent}"
                for score, topic, sent in scored_sentences[:2]
                if score > 0.2
            ]
            answer = live_summary + ("\n\n**Supporting Knowledge Highlights:**\n" + "\n".join(extra_highlights) if extra_highlights else "")
        elif max_rel > 0.05 and scored_sentences:
            top_bullets = [f"• **{topic}**: {sent}" for _, topic, sent in scored_sentences[:4]]
            kw_label = ", ".join(signals["keywords"][:6]) or "general"
            answer = f"**Keyword Summary ({kw_label}):**\n" + "\n".join(top_bullets)
        else:
            answer = (
                "No exact match found for those keywords in the current dataset. "
                "Try keywords like **GCV**, **Ash**, **G1-G17**, **Mazumdar**, **UNFC**, **CMR 2017**, "
                "**Methane**, **RMR**, **Stripping Ratio**, **Monsoon Q3**, **Anomaly**, **PM10**, "
                "or subsidiary names (**SECL**, **BCCL**, **MCL**, **NCL**, **ECL**, **CCL**, **WCL**)."
            )

        return {
            "answer": answer,
            "keywords_used": signals["keywords"],
            "mode": "Offline Keyword-RAG Summarizer",
            "sources": retrieved,
        }
