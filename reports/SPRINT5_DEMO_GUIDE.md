# VELO: Smart Bike Rental Demand Advisor
## Academic Demonstration & Viva Evaluation Guide (Sprint 5)

---

### Project Metadata & Institutional Context
- **Project Title:** Smart Bike Rental Demand Advisor (VELO Dashboard)
- **Institution:** GLA University, Greater Noida
- **Degree Program:** B.Tech Computer Science and Engineering (Artificial Intelligence & Machine Learning)
- **Academic Year:** Second-Year Design & Development Project
- **Supervisor:** Mr. Palash Singh Raghuwanshi | **Reviewer:** Mr. Gautam Mukherjee
- **Repository:** `https://github.com/kushagrapratapsingh-30/smart-bike-rental-demand-advisor.git`
- **Specification Baseline:** SRS v1.5 (Approved & Immutable)

---

## 1. Purpose & Audience

This guide equips student presenters and faculty evaluators to launch, navigate, demonstrate, and audit the **Smart Bike Rental Demand Advisor (VELO Dashboard)** during a live 5–10 minute academic demonstration. Every step and label in this walkthrough matches the live implementation in `app.py`.

---

## 2. Prerequisites & Launch Procedure

### Requirements
- **OS:** Windows 10/11 (PowerShell), macOS, or Linux
- **Python:** 3.10 to 3.14 (verified on Python 3.14.2)
- **Required Files:** `dataset/hour.csv` (17,379 rows). If `models/model_bundle.joblib` is absent, `ModelManager` trains and saves it automatically on startup.

### Launch Command
From the project root (`C:\Users\HP\OneDrive\Desktop\Smart_Bike_Rental_Demand_Advisor`):
```powershell
streamlit run app.py
```
Expected terminal output prints:
- `Local URL: http://localhost:8501`

*Note:* If port `8501` is occupied, run `streamlit run app.py --server.port 8511`.

---

## 3. UI Structure & Five Navigation Pages

The dark sidebar radio presents five views:
1. **Overview**
2. **Demand Predictor**
3. **Model Performance**
4. **Data Insights**
5. **About Project**

---

## 4. 5–10 Minute Live Demonstration Sequence

### Step 1 — Start Application & Introduce Overview (`0:00 – 1:30`)
1. Open the app on **Overview**.
2. Expand **`🎓 Academic Demonstration Guide & Page Navigation (Sprint 5)`** briefly to show evaluators the five-page roadmap.
3. Point out the 4 KPI cards:
   - **Total Records:** `17,379` (Hourly records, 2011–2012)
   - **Historical Mean:** `189.5` bikes/hour
   - **Active Model:** `L5 Regressor` (Random Forest, 100 Trees)
   - **MAE (L5 Best):** `85.2` bikes/hour (held-out chronological test split)
4. Highlight the **Hourly Demand Pattern** line plot peaking at **17:00 (461.5)** and the **SRS v1.5 Required Disclosure** at the bottom confirming `casual`/`registered` exclusion and historical evaluation scope.

### Step 2 — Demonstrate Live Demand Prediction (`1:30 – 3:30`)
1. Switch to **Demand Predictor** via the sidebar.
2. Observe the initial right-hand card: **`Ready to Advise Demand`** with blue pill **`Awaiting Submission`** — confirming zero predictions run automatically and zero logs are written on load.
3. On the left panel (**`📋 Input Parameters`**):
   - Set **Target Date** to today (or tomorrow within Open-Meteo's ~7-day forecast window).
   - Set **Hour of Day** to `08:00 (8 AM)` or `17:00 (5 PM)`.
   - Point out the **`Derived Calendar Features`** box updating automatically (Weekday, Astronomical Season, Holiday, Working Day).
   - Keep **Manual Weather Override** unchecked and **Prediction Engine Level** at **`L5 — Random Forest Regressor`**.
4. Click **`Predict Demand`**.
5. Walk evaluators through the result:
   - **Weather Details** card (`Open-Meteo Forecast API (Live)` badge, Temperature °C, Humidity %, Wind Speed km/h, Condition).
   - **Estimated Hourly Demand** hero card with green **`Active Result`** pill, predicted count (`bikes / hour`), selected method, target datetime, **`Historical Test MAE: 85.2 bikes/hour`** with the explicit explanation (*"Average absolute prediction error on the historical test dataset. This is not a prediction interval or confidence guarantee."*), and RFC 4122 UUID v4 **Request ID**.

### Step 3 — Demonstrate Stale Detection, Manual Fallback & Error Handling (`3:30 – 5:30`)
1. Change **Hour of Day** from `17:00` to `12:00` *without* clicking `Predict Demand`:
   - Point out the yellow warning banner (**`⚠️ Parameters Modified Since Run`**) and amber **`⚠️ Prior Run`** badge preventing misinterpretation of stale predictions.
2. Check **`Manual Weather Override`** and set Temperature (`24.0 °C`), Humidity (`45%`), Wind Speed (`10.0 km/h`), Weather Condition (`Clear`), then click **`Predict Demand`**:
   - Show that the Weather Details badge changes cleanly to **`Manual Input (Labelled Fallback)`** without network calls.
3. Optional error/horizon demo:
   - Uncheck Manual Weather Override and pick a date **14 days ahead** (beyond Open-Meteo forecast coverage) or a **past date**, then click **`Predict Demand`**.
   - Show that execution halts transparently (`Forecast Horizon Notice (WARN_API_02)` or `Historical Date Notice`) rather than fabricating an estimate, matching SRS Section 5.4.
4. Click **`Clear Prediction`** to reset cleanly to the initial ready card, and optionally open `logs/execution_log.jsonl` in VS Code to show the 12-field Table 9.4 JSONL records with matching `request_id`.

### Step 4 — Explain Models & Evaluation Metrics (`5:30 – 7:30`)
1. Switch to **Model Performance**.
2. Walk through the 4 KPI cards (`85.19` MAE, `122.22` RMSE, `0.6927` R², `38.84%` MAPE) and the **8-column L0–L5 Comparison Table**:
   - **L0 (174.98)** $\to$ **L1 Hour Mean (113.73)** $\to$ **L2 (+Workday, 101.55)** $\to$ **L3 (+Season, 95.48)** $\to$ **L4 Linear Regression (134.70, -18.44% vs L1)** $\to$ **L5 Random Forest (85.19, +25.09% vs L1)**.
   - Emphasize *honest reporting*: L4 underperforms L1 because a global linear hyperplane cannot model sharp bimodal commuting peaks.
3. Review the visual panels:
   - **Actual vs Predicted Demand** (scatter around 45° reference line).
   - **Feature Importance (L5 MDI Variance Reduction)**: `hr` (59.3%), `atemp` (10.3%), `temp` (8.6%), `workingday` (5.9%), `hum` (5.4%).
   - **Residual Distribution** & **Residuals vs Predicted Demand** (positive mean residual $+77.0$ bikes/hr due to late-2012 ridership growth).
   - **Peak-Hour Operational Breakdown**: Shows MAE across Morning Commute (7–9 AM), Evening Commute (5–7 PM), Weekend Leisure (12–4 PM), and Off-Peak Night (12–5 AM).

### Step 5 — Visual Insights & Conclusion (`7:30 – 9:00`)
1. Switch to **Data Insights** and click across key tabs:
   - **Target Distribution (`cnt`):** Positively skewed ($+1.28$), mean `189.5` vs median `142.0`, 505 operational rush-hour surges above the IQR fence (`642.5`).
   - **Hourly Commute:** Bimodal working-day commute peaks (8 AM: `477.0`, 5 PM: `525.3`) vs unimodal non-working afternoon curve (1 PM: `372.7`).
   - **Seasonal Patterns** & **Feature Correlations** (`temp` $r=+0.405$, `hr` $r=+0.394$, `hum` $r=-0.323$).
2. Switch to **About Project** to conclude:
   - Summarize target leakage protection (Constraint C-2 excluding `casual`/`registered`), Design Decision D6 (`yr` excluded), city-wide aggregate scope, 2011–2012 historical limit, and SRS v1.5 compliance.

---

## 5. Quick Troubleshooting During Viva

| Symptom | Cause | Immediate Action |
|---|---|---|
| `Address already in use` | Port `8501` busy from previous session | Run `streamlit run app.py --server.port 8511` |
| Live Weather returns `WARN_API_01` | Classroom Wi-Fi blocks/timeouts external API ($>2.0$s) | Check **Manual Weather Override** and run manual demo |
| Stale warning banner shows | Inputs changed after last prediction | Point it out as a feature, then click **Predict Demand** |

---
*Sprint 5 Demonstration Guide — Smart Bike Rental Demand Advisor (VELO Dashboard)*
