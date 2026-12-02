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
from backend.llm_client import call_llm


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
        self.upload_meta: Optional[Dict[str, Any]] = None
        self.retrain_all(datasets)

    def retrain_all(
        self,
        datasets: Dict[str, pd.DataFrame],
        upload_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Train/retrain all ML models and rebuild the adaptive RAG index."""
        self.datasets = datasets
        self.upload_meta = upload_meta
        self._train_gcv_predictor(datasets["boreholes"])
        self._train_safety_classifier(datasets["safety"])
        self._train_anomaly_detector(datasets["boreholes"])
        self._build_rag_index(datasets, upload_meta=upload_meta)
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

    def _build_rag_index(
        self,
        datasets: Dict[str, pd.DataFrame],
        upload_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Build an adaptive TF-IDF index over domain rules, live column stats, and CSV rows."""
        docs, vectorizer, doc_matrix = self._compile_rag_corpus(datasets, upload_meta)
        self.knowledge_docs = docs
        self.vectorizer = vectorizer
        self.doc_matrix = doc_matrix

    def _compile_rag_corpus(
        self,
        datasets: Dict[str, pd.DataFrame],
        upload_meta: Optional[Dict[str, Any]] = None,
    ):
        """Compile rules + live column stats + row-level CSV records into TF-IDF vectors."""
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

        # Index uploaded CSV metadata & all column statistics dynamically
        if upload_meta and upload_meta.get("dataset_type") in datasets:
            utype = upload_meta["dataset_type"]
            udf = datasets[utype]
            orig_cols = upload_meta.get("original_columns") or list(udf.columns)
            docs.append(
                {
                    "topic": f"Uploaded CSV Overview ({upload_meta.get('filename', utype)})",
                    "domain": utype,
                    "text": (
                        f"Active uploaded CSV '{upload_meta.get('filename', 'uploaded.csv')}' in '{utype}' "
                        f"has {len(udf)} rows and original columns: {', '.join(map(str, orig_cols))}."
                    ),
                }
            )

        for ds_name, df in datasets.items():
            if df.empty:
                continue
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    if not s.empty:
                        docs.append(
                            {
                                "topic": f"{ds_name} column '{col}' statistics",
                                "domain": ds_name,
                                "text": (
                                    f"In {ds_name} CSV, numeric column '{col}' has mean {s.mean():.2f}, "
                                    f"min {s.min():.2f}, max {s.max():.2f}, total {s.sum():.2f} across {len(s)} records."
                                ),
                            }
                        )
                else:
                    vc = df[col].dropna().astype(str).value_counts().head(5)
                    if not vc.empty:
                        top_vals = ", ".join(f"{k} ({v})" for k, v in vc.items())
                        docs.append(
                            {
                                "topic": f"{ds_name} column '{col}' categories",
                                "domain": ds_name,
                                "text": f"In {ds_name} CSV, column '{col}' top values are: {top_vals}.",
                            }
                        )

            # Row-level indexing (prioritize full rows for uploaded CSV, up to 250; cap others at 80)
            is_uploaded = bool(upload_meta and upload_meta.get("dataset_type") == ds_name)
            row_limit = 250 if is_uploaded else 80
            cols_to_include = list(df.columns)
            for r_idx, (_, row) in enumerate(df.head(row_limit).iterrows()):
                kv_pairs = [f"{c}: {row[c]}" for c in cols_to_include if pd.notna(row[c]) and str(row[c]).strip() != ""]
                id_val = row[cols_to_include[0]] if cols_to_include else r_idx + 1
                docs.append(
                    {
                        "topic": f"{ds_name} CSV Record ({id_val})",
                        "domain": ds_name,
                        "text": " | ".join(kv_pairs),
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

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        doc_matrix = vectorizer.fit_transform([d["topic"] + " " + d["text"] for d in docs])
        return docs, vectorizer, doc_matrix

    def _extract_query_signals(
        self,
        question: str,
        subsidiary: Optional[str],
        datasets: Dict[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """Extract normalized keywords, mentioned subsidiaries, and user intent."""
        import re

        q_lower = question.lower()
        tokens = re.findall(r"[a-z0-9_]+", q_lower)
        stopwords = {
            "the", "is", "are", "was", "were", "what", "which", "who", "how", "why", "when", "where",
            "and", "or", "for", "with", "about", "into", "from", "that", "this", "these", "those",
            "in", "on", "at", "to", "of", "by", "as", "an", "a", "can", "you", "tell", "me", "give",
            "show", "summarize", "summary", "explain", "describe", "please", "using", "based", "all",
            "data", "csv", "file", "result", "results", "answer", "question", "average", "mean", "avg",
            "total", "sum", "count", "find", "list", "get", "value", "values", "has", "have", "had",
            "do", "does", "did", "will", "would", "should", "could", "there", "their", "any",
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

        all_subs = set(CIL_SUBSIDIARIES.keys()) | set(datasets["boreholes"]["subsidiary"].astype(str).unique())
        mentioned_subs = [code for code in sorted(all_subs) if re.search(rf"\b{re.escape(code.lower())}\b", q_lower)]
        if not mentioned_subs and subsidiary and subsidiary != "ALL":
            mentioned_subs = [subsidiary]

        return {
            "keywords": list(dict.fromkeys(keywords)),
            "all_tokens": list(dict.fromkeys([t for t in tokens if len(t) > 1])),
            "expanded_query": " ".join(expanded_terms) if expanded_terms else question,
            "mentioned_subs": mentioned_subs,
            "is_compare": any(w in q_lower for w in ("compare", "vs", "versus", "difference", "between")),
            "is_ranking": any(w in q_lower for w in ("highest", "top", "best", "most", "maximum", "max", "largest", "lowest", "worst", "least", "minimum", "min")),
            "want_lowest": any(w in q_lower for w in ("lowest", "worst", "least", "minimum", "min")),
            "is_aggregate": any(w in q_lower for w in ("average", "avg", "mean", "total", "sum", "count", "range", "min", "max")),
            "is_csv_summary": any(w in q_lower for w in ("summarize", "summary", "overview", "uploaded", "csv", "explain this", "what is in")),
        }

    def _answer_from_csv_dynamically(
        self,
        question: str,
        signals: Dict[str, Any],
        datasets: Dict[str, pd.DataFrame],
        upload_meta: Optional[Dict[str, Any]],
    ) -> Optional[str]:
        """Adaptively compute answers directly from loaded or user-uploaded CSV DataFrames."""
        import re

        q_lower = question.lower()
        target_order = list(datasets.keys())
        if upload_meta and upload_meta.get("dataset_type") in target_order:
            utype = upload_meta["dataset_type"]
            target_order.remove(utype)
            target_order.insert(0, utype)

        # 0. Count / "how many" or Safety Yes/No natural-language queries
        if any(p in q_lower for p in ("how many", "number of", "total rows", "total records")):
            target_ds = upload_meta["dataset_type"] if upload_meta else (
                "safety" if any(k in q_lower for k in ("sensor", "alert", "critical", "safety", "methane")) else
                "operations" if any(k in q_lower for k in ("quarter", "operation")) else
                "boreholes"
            )
            df_t = datasets[target_ds]
            if signals["mentioned_subs"] and "subsidiary" in df_t.columns:
                df_t = df_t[df_t["subsidiary"].isin(signals["mentioned_subs"])]
            if "critical" in q_lower and "risk_level" in df_t.columns:
                cnt = int((df_t["risk_level"] == "Critical").sum())
                return f"There are **{cnt} Critical** risk records in `{target_ds}` (out of {len(df_t)} rows checked)."
            if "high" in q_lower and "risk_level" in df_t.columns:
                cnt = int(df_t["risk_level"].isin(["High", "Critical"]).sum())
                return f"There are **{cnt} High/Critical** risk records in `{target_ds}` (out of {len(df_t)} rows checked)."
            return f"There are **{len(df_t)} rows** in `{target_ds}`" + (f" for {', '.join(signals['mentioned_subs'])}." if signals["mentioned_subs"] else ".")

        if any(p in q_lower for p in ("is it safe", "safe or", "mine safe", "any danger", "any risk", "is safe")) or (
            "safe" in signals["all_tokens"] and signals["mentioned_subs"]
        ):
            sf_df = datasets["safety"]
            if signals["mentioned_subs"]:
                sf_df = sf_df[sf_df["subsidiary"].isin(signals["mentioned_subs"])]
            if not sf_df.empty:
                crit = int((sf_df["risk_level"] == "Critical").sum())
                high = int((sf_df["risk_level"] == "High").sum())
                max_ch4 = float(sf_df["methane_pct"].max())
                min_rmr = float(sf_df["rmr_score"].min())
                status_word = "Caution / Action Required" if (crit + high) > 0 else "Safe (Within Limits)"
                return (
                    f"**Safety Status — {status_word}:** Across {len(sf_df)} monitored nodes, "
                    f"there are **{crit} Critical** and **{high} High** risk alerts "
                    f"(peak Methane **CH4 = {max_ch4}%**, lowest **RMR = {min_rmr}**)."
                )

        # 1. Uploaded / Active CSV Overview Summary
        if signals["is_csv_summary"] and (upload_meta or "csv" in q_lower or "uploaded" in q_lower):
            ds_name = upload_meta["dataset_type"] if upload_meta else target_order[0]
            df = datasets[ds_name]
            label = upload_meta.get("filename", ds_name) if upload_meta else ds_name
            cols_to_show = upload_meta.get("original_columns", list(df.columns)) if upload_meta else list(df.columns)
            lines = [
                f"**Adaptive CSV Summary — `{label}` ({len(df)} rows, dataset: `{ds_name}`):**",
                f"• **Columns ({len(cols_to_show)}):** {', '.join(map(str, cols_to_show))}",
            ]
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            # Prioritize original uploaded columns first
            prioritized_nums = [c for c in cols_to_show if c in num_cols] + [c for c in num_cols if c not in cols_to_show]
            for c in prioritized_nums[:6]:
                s = pd.to_numeric(df[c], errors="coerce").dropna()
                if not s.empty:
                    lines.append(f"• **{c}**: mean **{s.mean():.2f}** (min {s.min():.2f}, max {s.max():.2f}, total {s.sum():.2f})")

            cat_cols = [c for c in cols_to_show if not pd.api.types.is_numeric_dtype(df[c])]
            for c in cat_cols[:3]:
                vc = df[c].dropna().astype(str).value_counts().head(4)
                if not vc.empty:
                    lines.append(f"• **{c} breakdown**: " + ", ".join(f"{k} ({v})" for k, v in vc.items()))
            return "\n".join(lines)

        # 2. Exact Row / Entity Value Lookup across ALL string columns (word-boundary match)
        skip_entity = {
            s.lower() for s in CIL_SUBSIDIARIES
        } | {
            "highest", "lowest", "top", "best", "worst", "most", "least", "compare", "versus",
            "subsidiary", "subsidiaries", "coal", "production", "output", "quality", "grade",
            "safety", "methane", "threshold", "thresholds", "monsoon", "stripping", "ratio",
            "anomaly", "anomalies", "average", "mean", "total", "summary", "summarize",
        }
        kw_tokens = [k for k in signals["keywords"] if k not in skip_entity and len(k) >= 3]
        if kw_tokens and not signals["is_compare"]:
            for ds_name in target_order:
                df = datasets[ds_name]
                if df.empty:
                    continue
                str_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
                matched_mask = pd.Series(False, index=df.index)
                matched_terms = []
                for col in str_cols:
                    col_vals = df[col].astype(str).str.lower()
                    for kw in kw_tokens:
                        hits = col_vals.str.contains(rf"\b{re.escape(kw)}\b", regex=True, na=False)
                        if hits.any() and int(hits.sum()) < len(df):
                            matched_mask = matched_mask | hits
                            matched_terms.append(kw)
                if matched_mask.any():
                    sub_df = df[matched_mask]
                    # Also apply subsidiary filter if user mentioned one
                    if signals["mentioned_subs"] and "subsidiary" in sub_df.columns:
                        sub_filtered = sub_df[sub_df["subsidiary"].isin(signals["mentioned_subs"])]
                        if not sub_filtered.empty:
                            sub_df = sub_filtered

                    lines = [
                        f"**Live CSV Match in `{ds_name}`** for **{', '.join(dict.fromkeys(matched_terms))}** ({len(sub_df)} matching rows):"
                    ]
                    pref_cols = (upload_meta.get("original_columns") if upload_meta and upload_meta.get("dataset_type") == ds_name else None) or list(df.columns)
                    show_cols = list(dict.fromkeys([c for c in pref_cols if c in df.columns] + [c for c in ("gcv_kcal_kg", "coal_grade", "risk_level") if c in df.columns]))[:7]
                    for _, r in sub_df.head(5).iterrows():
                        lines.append("• " + " | ".join(f"**{c}**: {r[c]}" for c in show_cols))
                    num_cols = [c for c in show_cols if pd.api.types.is_numeric_dtype(sub_df[c])]
                    if num_cols and len(sub_df) > 1:
                        avg_parts = [f"{c} mean={sub_df[c].mean():.2f}" for c in num_cols[:4]]
                        lines.append("• **Matched Subset Averages:** " + ", ".join(avg_parts))
                    return "\n".join(lines)

        # 3. Dynamic Column Matching (works on ANY custom uploaded column or existing column!)
        col_matches: List[tuple[int, str, str]] = []
        for ds_name in target_order:
            df = datasets[ds_name]
            for col in df.columns:
                col_tokens = set(re.findall(r"[a-z0-9]+", str(col).lower())) - {"pct", "m", "mt", "mm3", "ppm", "lpm", "ug", "m3", "kcal", "kg", "deg"}
                score = len(col_tokens & set(signals["all_tokens"]))
                if str(col).lower() in q_lower:
                    score += 3
                if score > 0:
                    # Slight priority boost if this dataset was just uploaded
                    priority = score * 10 + (5 if upload_meta and upload_meta.get("dataset_type") == ds_name else 0)
                    col_matches.append((priority, ds_name, col))

        if col_matches and (signals["is_aggregate"] or signals["is_ranking"] or upload_meta is not None):
            col_matches.sort(key=lambda x: x[0], reverse=True)
            _, ds_name, matched_col = col_matches[0]
            df = datasets[ds_name]
            if signals["mentioned_subs"] and "subsidiary" in df.columns:
                filtered = df[df["subsidiary"].isin(signals["mentioned_subs"])]
                if not filtered.empty:
                    df = filtered

            if pd.api.types.is_numeric_dtype(df[matched_col]) and not df.empty:
                s = pd.to_numeric(df[matched_col], errors="coerce").dropna()
                if not s.empty:
                    label_col = next((c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])), df.columns[0])
                    asc = signals["want_lowest"]
                    top_rows = df.sort_values(matched_col, ascending=asc).head(3)
                    top_str = ", ".join(f"**{r[label_col]}** ({r[matched_col]})" for _, r in top_rows.iterrows())
                    return (
                        f"**Adaptive CSV Result for `{matched_col}` (from `{ds_name}`, {len(s)} rows):**\n"
                        f"• **Mean:** {s.mean():.2f} | **Min:** {s.min():.2f} | **Max:** {s.max():.2f} | **Total:** {s.sum():.2f}\n"
                        f"• **{'Lowest' if asc else 'Top'} Records:** {top_str}"
                    )
            elif not df.empty:
                vc = df[matched_col].dropna().astype(str).value_counts().head(6)
                dist = ", ".join(f"**{k}** ({v})" for k, v in vc.items())
                return f"**Adaptive CSV Category Breakdown for `{matched_col}` (from `{ds_name}`):** {dist}."

        return None

    def _summarize_live_analytics(
        self,
        question: str,
        signals: Dict[str, Any],
        datasets: Dict[str, pd.DataFrame],
    ) -> Optional[str]:
        """Generate a direct, keyword-focused summary from live DataFrames when applicable."""
        q_lower = question.lower()
        subs = signals["mentioned_subs"]
        bh = datasets["boreholes"]
        ops = datasets["operations"]
        sf = datasets["safety"]
        env = datasets["environmental"]

        # 1. Multi-subsidiary comparison
        if signals["is_compare"] and len(subs) >= 2:
            lines = [f"**Comparison ({' vs '.join(subs)})** based on live CSV records:"]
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

            if any(k in q_lower for k in ("gcv", "quality", "calorific", "grade", "ash")):
                gcv_means = {s: bh[bh["subsidiary"] == s]["gcv_kcal_kg"].mean() for s in subs if not bh[bh["subsidiary"] == s].empty}
                if len(gcv_means) >= 2:
                    best = max(gcv_means, key=gcv_means.get)
                    lines.append(f"\n**Keyword Summary (Coal Quality):** **{best}** has higher average calorific value (**{gcv_means[best]:.1f} kcal/kg**).")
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
                    f"**{direction} Coal Production Ranking:** {top3}.\n"
                    f"• **Seasonal Note:** Across major opencast subsidiaries, **Q3 (Jul–Sep)** sees a monsoon dip while **Q1** peaks."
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
        uploaded_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Adaptively retrieve and synthesize answers directly from active/uploaded CSV data and RAG."""
        import re

        active_datasets = dict(self.datasets)
        active_upload_meta = self.upload_meta
        docs, vectorizer, doc_matrix = self.knowledge_docs, self.vectorizer, self.doc_matrix

        # Support stateless serverless requests (e.g., Vercel) where browser passes the active uploaded CSV
        if uploaded_context and uploaded_context.get("rows") and uploaded_context.get("dataset_type") in active_datasets:
            utype = uploaded_context["dataset_type"]
            active_datasets[utype] = pd.DataFrame(uploaded_context["rows"])
            active_upload_meta = {
                "dataset_type": utype,
                "filename": uploaded_context.get("filename", "uploaded.csv"),
                "original_columns": uploaded_context.get("original_columns", list(active_datasets[utype].columns)),
            }
            docs, vectorizer, doc_matrix = self._compile_rag_corpus(active_datasets, active_upload_meta)

        signals = self._extract_query_signals(question, subsidiary, active_datasets)
        rag_query = signals["expanded_query"]
        if signals["mentioned_subs"]:
            rag_query = " ".join(signals["mentioned_subs"]) + " " + rag_query

        q_vec = vectorizer.transform([rag_query])
        sims = cosine_similarity(q_vec, doc_matrix).flatten()

        # Prioritize matching subsidiary & uploaded CSV records
        for idx, doc in enumerate(docs):
            for s in signals["mentioned_subs"]:
                if doc["topic"].startswith(f"{s} "):
                    sims[idx] += 0.18
            if active_upload_meta and doc.get("domain") == active_upload_meta.get("dataset_type"):
                sims[idx] += 0.08

        ranked_indices = np.argsort(sims)[::-1]
        relevant_indices = [int(i) for i in ranked_indices if sims[int(i)] > 0.04][:5]
        if not relevant_indices:
            relevant_indices = [int(i) for i in ranked_indices[:3]]

        retrieved = [
            {
                "topic": docs[i]["topic"],
                "excerpt": docs[i]["text"],
                "relevance": round(float(min(1.0, sims[i])), 3),
            }
            for i in relevant_indices
        ]

        # Compute adaptive CSV-driven answer (comparison/ranking first when multiple/all subsidiaries are compared, else dynamic CSV lookup)
        if signals["is_compare"] or (signals["is_ranking"] and not active_upload_meta):
            live_summary = self._summarize_live_analytics(question, signals, active_datasets)
            if not live_summary:
                live_summary = self._answer_from_csv_dynamically(question, signals, active_datasets, active_upload_meta)
        else:
            csv_answer = self._answer_from_csv_dynamically(question, signals, active_datasets, active_upload_meta)
            live_summary = csv_answer or self._summarize_live_analytics(question, signals, active_datasets)

        # Build rich CSV-grounded context packet and call LLM API if configured (UI key or env var)
        target_ds_name = active_upload_meta["dataset_type"] if active_upload_meta else (
            "safety" if any(k in question.lower() for k in ("safe", "methane", "ch4", "rmr", "co", "risk", "cmr")) else
            "operations" if any(k in question.lower() for k in ("production", "output", "stripping", "overburden", "quarter", "monsoon")) else
            "environmental" if any(k in question.lower() for k in ("pm10", "dust", "water", "reclamation", "sapling", "esg")) else
            "boreholes"
        )
        target_df = active_datasets[target_ds_name]
        if signals["mentioned_subs"] and "subsidiary" in target_df.columns:
            sub_df = target_df[target_df["subsidiary"].isin(signals["mentioned_subs"])]
            if not sub_df.empty:
                target_df = sub_df

        sample_rows_json = target_df.head(12).to_dict(orient="records")
        retrieved_block = "\n".join([f"- {r['topic']}: {r['excerpt']}" for r in retrieved])
        prompt = (
            f"User Question: {question}\n\n"
            f"Active Dataset: '{target_ds_name}' ({len(target_df)} rows, columns: {list(target_df.columns)})\n"
            f"Pre-computed CSV Analytics:\n{live_summary or 'None'}\n\n"
            f"Retrieved RAG Knowledge & Records:\n{retrieved_block}\n\n"
            f"Sample/Matching CSV Rows (JSON):\n{sample_rows_json}\n\n"
            "Instructions: Adapt directly to the user's exact words and intent. Give a direct, clear answer grounded strictly in the CSV data above."
        )
        llm_text, llm_mode = call_llm(prompt, explicit_key=llm_api_key)
        if llm_text:
            return {
                "answer": llm_text,
                "keywords_used": signals["keywords"],
                "mode": llm_mode,
                "sources": retrieved,
            }

        # Sentence-level keyword-extractive summarization over retrieved RAG chunks (including CSV rows!)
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
                if score > 0.25 and "CSV Record" not in topic
            ]
            answer = live_summary + ("\n\n**Supporting Knowledge Highlights:**\n" + "\n".join(extra_highlights) if extra_highlights else "")
        elif max_rel > 0.05 and scored_sentences:
            top_bullets = [f"• **{topic}**: {sent}" for _, topic, sent in scored_sentences[:4]]
            kw_label = ", ".join(signals["keywords"][:6]) or "general"
            answer = f"**Adaptive CSV & RAG Summary ({kw_label}):**\n" + "\n".join(top_bullets)
        else:
            answer = (
                "No exact match found for those keywords in the current CSV data. "
                "Try asking to **summarize the uploaded CSV**, ask about any **column name**, "
                "**borehole ID / block**, or domain keywords (**GCV**, **Ash**, **CMR 2017**, **Production**)."
            )

        return {
            "answer": answer,
            "keywords_used": signals["keywords"],
            "mode": "Offline Adaptive CSV + RAG Engine",
            "sources": retrieved,
        }
