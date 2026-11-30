# AI-Powered Geological, Mining & Reporting Solution for CMPDI / CIL Subsidiaries

> **Live Demo**: [https://ai-powered-geological-mining-r9k9.vercel.app/](https://ai-powered-geological-mining-r9k9.vercel.app/)  
> **Live API Docs (Swagger)**: [https://ai-powered-geological-mining-r9k9.vercel.app/docs](https://ai-powered-geological-mining-r9k9.vercel.app/docs)

An end-to-end, offline-capable AI & Machine Learning platform built for **CMPDI (Central Mine Planning & Design Institute Ltd.)** and **Coal India Limited (CIL)** subsidiaries (`BCCL`, `ECL`, `CCL`, `SECL`, `MCL`, `NCL`, `WCL`).

It automates **Geological Exploration Reports (GR)**, **Mining Operations & Stripping Ratio Reports**, **Mine Safety & DGMS (CMR 2017) Compliance Reports**, and **Environmental (ESG) Reports**—complete with live **Word (`.docx`)**, **Excel (`.xlsx`)**, **JSON**, and **Print/PDF** export.

---

## Key Capabilities

1. **Multi-Subsidiary Command Dashboard**:
   - Tracks KPIs across all 8 CIL entities (`CMPDI`, `BCCL`, `ECL`, `CCL`, `SECL`, `MCL`, `NCL`, `WCL`).
   - Interactive SVG charts (100% offline, zero external CDN dependency): Production vs Overburden trend, Coal Grade G1–G17 distribution, Ash vs GCV correlation, and Safety Risk tiers.
2. **Domain-Accurate CMPDI / CIL Calculations (`backend/domain_logic.py`)**:
   - **Proximate Analysis**: Fixed Carbon $= 100 - (\text{Moisture} + \text{Ash} + \text{VM})$.
   - **Mazumdar Empirical GCV Formula**: $\text{GCV} = 8555.56 - 94.44M - 100A$.
   - **Official Ministry of Coal Grading**: Automated classification into `G1` through `G17`.
   - **UNFC Resource Estimation**: $\text{Tonnage (MT)} = \text{Area (km}^2) \times \text{Thickness (m)} \times \text{Specific Gravity}$.
   - **DGMS / CMR 2017 Compliance Rules**: Methane ($\text{CH}_4 \ge 1.25\%$), Carbon Monoxide ($\text{CO} \ge 50\text{ ppm}$), Rock Mass Rating ($\text{RMR} < 35$).
3. **Real Machine Learning & RAG Engine (`backend/ml_engine.py`)**:
   - **GCV & Coal Grade Predictor**: `RandomForestRegressor` predicting calorific value from proximate features & depth.
   - **Mine Safety Risk Classifier**: `RandomForestClassifier` predicting `Low / Medium / High / Critical` hazard tiers with class probabilities.
   - **Core Log Anomaly Detector**: Unsupervised `IsolationForest` flagging unusual borehole assays before UNFC reserve estimation.
   - **Production Forecaster**: Seasonal `Ridge` Regression forecasting coal output & stripping ratio while accounting for Q3 monsoon dip.
   - **AI Geological Copilot**: `TF-IDF + Cosine Similarity` Retrieval-Augmented Generation (RAG) over CIL/DGMS rules & live dataset metrics (with optional Gemini API enhancement).
4. **One-Click Report Builder (`backend/report_builder.py`)**:
   - Generates formatted **Word (`.docx`)**, **Excel (`.xlsx`)**, **JSON**, and **PDF/Print** reports in seconds.
5. **Live CSV Upload & Model Retraining**:
   - Upload new borehole or mine CSV files and automatically compute missing GCV/Fixed Carbon/Grades and retrain all ML models.

---

## Quick Start

```bash
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. Run the application
python run.py
```

Open your browser to:
- **Dashboard**: http://127.0.0.1:8000
- **Interactive API Docs (Swagger)**: http://127.0.0.1:8000/docs

## Running Tests

```bash
python -m unittest discover -s tests -v
```
