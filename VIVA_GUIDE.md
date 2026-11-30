# Viva & Presentation Guide (Score Full Marks!)

This guide gives you **simple, crystal-clear explanations** of everything in your project so you can explain it confidently in front of professors, external examiners, or hackathon judges.

---

## 1. 30-Second Elevator Pitch (Memorize This!)

> "Our project is an **AI-Powered Geological, Mining, and Compliance Reporting Platform** built specifically for **CMPDI and Coal India Limited (CIL) subsidiaries** like SECL, MCL, BCCL, and ECL.
>
> Normally, geologists and mine planners spend days manually compiling borehole logs, calculating coal grades, checking DGMS safety limits, and typing Word/Excel reports.
>
> Our platform **automates the entire pipeline**: it ingests borehole and sensor CSV data, runs **4 real Machine Learning models** (`RandomForest` for Coal GCV & Safety Risk, `IsolationForest` for core anomaly detection, and `Ridge Regression` for seasonal production forecasting), provides an **AI RAG Copilot** for Q&A, and generates **official CMPDI/CIL-standard Word (`.docx`) and Excel (`.xlsx`) reports in one click**."

---

## 2. Easy 4-Layer Architecture (Draw This on the Whiteboard)

Explain the project in **4 simple boxes**:

1. **Layer 1 — Data Layer (`data/` & `data_generator.py`)**:
   - Stores & ingests CSV files for 4 domains: **Borehole Logs**, **Mining Operations**, **Safety Sensors**, and **Environmental (ESG)** across all 8 CIL subsidiaries.
   - Supports live CSV upload via the web UI.
2. **Layer 2 — Mining Domain Engine (`backend/domain_logic.py`)**:
   - Applies official Indian mining standards:
     - **Coal Grading (`G1`–`G17`)** based on Gross Calorific Value (GCV).
     - **Mazumdar Formula** for GCV estimation from Moisture and Ash %.
     - **UNFC Tonnage Formula** (`Area × Thickness × Specific Gravity`) for coal reserves.
     - **DGMS / CMR 2017 Rules** (e.g., Methane $\ge 1.25\%$ = evacuation trigger).
3. **Layer 3 — AI / ML & RAG Engine (`backend/ml_engine.py`)**:
   - **Random Forest Regressor**: Predicts Coal GCV (kcal/kg) from proximate analysis.
   - **Random Forest Classifier**: Predicts Mine Safety Risk (`Low`, `Medium`, `High`, `Critical`).
   - **Isolation Forest**: Unsupervised anomaly detection to catch faulty borehole lab entries.
   - **Ridge Seasonal Regression**: Forecasts next-quarter coal production & stripping ratio (accounting for Q3 monsoon dip).
   - **TF-IDF + Cosine Similarity RAG Copilot**: Answers natural-language questions accurately from the live database + regulations (works 100% offline, and supports optional Gemini LLM key).
4. **Layer 4 — Presentation & Report Export Layer (`backend/report_builder.py` + `frontend/`)**:
   - FastAPI backend + clean dark-mode Command Dashboard (`HTML/CSS/JS` with offline SVG charts).
   - Generates real downloadable **`.docx` (Word)**, **`.xlsx` (Excel)**, **`.json`**, and **Print/PDF** reports.

---

## 3. Exact 2-Minute Live Demo Script

Follow these 5 clicks during your presentation:

1. **Tab 1 (Command Dashboard)**:
   - Show the 6 live KPI cards and 4 charts.
   - Click **SECL** or **BCCL** in the Subsidiary Dropdown -> show how every chart and KPI updates instantly (point out BCCL Jharia has lower ash / higher GCV coking coal, while SECL/MCL have thick thermal seams and high MT output).
2. **Tab 2 (Automated Report Generator)**:
   - Select **Geological Exploration Report (GR / UNFC)**, choose **BCCL** or **ALL**, type a quick field note, and click **Generate Structured Report**.
   - Show the Executive Summary, KPIs, Coal Grade table, and IsolationForest Anomaly table.
   - Click **Download Word (.docx)** and open the downloaded file in MS Word/LibreOffice — examiners LOVE seeing a real `.docx` generated live!
3. **Tab 3 (AI / ML Prediction Lab)**:
   - In **Safety Risk Classifier**, enter `RMR = 30`, `Methane = 1.4%`, `CO = 55 ppm` -> click Assess -> show it flags **Critical** + **CMR 2017 Non-Compliant** alerts!
   - In **GCV Predictor**, show how changing Ash % updates the predicted GCV and G1–G17 grade.
4. **Tab 4 (Borehole & CSV Ingestion)**:
   - Show the real CSV tables and explain that uploading a new CSV automatically computes missing Fixed Carbon/GCV/Grades and retrains the ML models.
5. **Tab 5 (AI Copilot & Architecture)**:
   - Click one quick-prompt chip (e.g., *"Compare SECL and BCCL"*) -> show instant RAG citation & answer.

---

## 4. Plain-English Formulas & AI Models (For Technical Questions)

- **Why Random Forest for GCV & Safety?**
  - Mining data is non-linear (e.g., high moisture + high ash interact, and RMR + Methane + Seepage combine non-linearly). Random Forest handles tabular data accurately without needing massive deep-learning GPUs, and gives **feature importances** (explainability!).
- **Why Isolation Forest for Boreholes?**
  - It is *unsupervised* (needs no labeled fraud/error tags). It isolates rare outliers (like a borehole with 15% ash but strangely low GCV or 68% core recovery) so geologists double-check lab errors before certifying UNFC reserves.
- **Why Ridge Regression for Production Forecasting?**
  - Quarterly subsidiary data has ~12 time steps and strong seasonality (Q3 Jul–Sep monsoon slows opencast mining). Ridge Regression with `is_q3` and `is_q1` indicator variables prevents overfitting on small time-series data.
- **What is Fixed Carbon & Mazumdar Formula?**
  - $\text{Fixed Carbon \%} = 100 - (\text{Moisture \%} + \text{Ash \%} + \text{Volatile Matter \%})$
  - $\text{GCV (kcal/kg)} = 8555.56 - (94.44 \times \text{Moisture}) - (100 \times \text{Ash})$
- **What is Stripping Ratio?**
  - $\text{Stripping Ratio} = \frac{\text{Overburden Removed (Mm}^3\text{)}}{\text{Coal Produced (MT)}}$. Lower means less waste rock needs to be dug per tonne of coal.

---

## 5. Top 10 Examiner Questions & Best Answers

1. **Q: Why does this work offline without an OpenAI/Gemini API key?**
   - *A:* In remote coalfields (Jharia, Korba, Talcher), internet can be unreliable and CIL data is sensitive. So our core ML models (`scikit-learn`), TF-IDF RAG retrieval, and NLG report generator run 100% locally. An optional Gemini key field is included only as an enhancement layer.
2. **Q: Are the charts and UI dependent on external CDNs?**
   - *A:* No! We built custom lightweight SVG chart renderers in vanilla JavaScript so the entire dashboard works 100% offline.
3. **Q: How do you ensure safety AI doesn't miss a life-threatening gas leak?**
   - *A:* We use a **Hybrid AI + Deterministic Compliance** design: the `RandomForestClassifier` gives probabilistic risk scoring, while deterministic **CMR 2017 rules** act as hard guardrails (e.g., $\text{CH}_4 \ge 1.25\%$ ALWAYS triggers a Critical evacuation alert).
4. **Q: What standards from CMPDI/CIL did you follow?**
   - *A:* Ministry of Coal `G1–G17` GCV grading bands, `UNFC` resource categories (`G1 Proved`, `G2 Indicated`, `G3 Inferred`), `DGMS / CMR 2017` gas & RMR norms, and `CPCB` PM10 ($100\text{ }\mu\text{g/m}^3$) environmental limits.
5. **Q: What happens when a geologist uploads a new borehole CSV?**
   - *A:* The `/api/datasets/upload` endpoint validates columns, auto-computes Fixed Carbon, Mazumdar GCV, and Coal Grade if missing, updates the dataset, and calls `ML_ENGINE.retrain_all()` so all predictions, anomaly flags, and RAG answers reflect the new data immediately.
6. **Q: How is resource tonnage estimated in the Geological Report?**
   - *A:* $\text{Tonnage (MT)} = \text{Area (km}^2\text{)} \times \text{Avg Seam Thickness (m)} \times \text{Specific Gravity (t/m}^3\text{)}$, where specific gravity scales with ash content.
7. **Q: Why FastAPI instead of Flask/Django?**
   - *A:* FastAPI gives automatic data validation with Pydantic, high async performance, and built-in interactive Swagger API documentation at `/docs` which makes integration with CIL ERP/SCADA systems straightforward.
8. **Q: How did you validate your code?**
   - *A:* We wrote an automated test suite in `tests/test_app.py` verifying domain equations, ML inference endpoints, `.docx`/`.xlsx` binary generation, RAG queries, and live CSV upload/retraining.
9. **Q: What are the limitations / future scope?**
   - *A:* Currently uses realistic synthetic CIL subsidiary datasets; in production at CMPDI, it can connect directly to SQL/GIS shapefiles, real-time IoT MQTT methane sensors, and fine-tuned on-premise LLMs for multi-page PDF/LAS well-log parsing.
10. **Q: Who benefits inside Coal India Limited?**
    - *A:* CMPDI geologists (faster GR drafting & anomaly checks), Mine Managers (production & stripping ratio forecasts), Safety Officers (early CMR 2017 alerts), and Environmental teams (PM10 & reclamation tracking).
