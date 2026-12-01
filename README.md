# Smart Bike Rental Demand Advisor (VELO Dashboard)

A machine learning-backed operational decision-support system for estimating hourly bike-sharing rental demand in Washington, D.C. Built strictly in compliance with **Software Requirement Specification (SRS v1.5)** using Python, Scikit-Learn, Pandas, Matplotlib, and Streamlit.

---

## 1. Project Overview & Problem Statement

Urban bike-sharing systems experience acute temporal and weather-driven demand fluctuations. Weekday morning and evening commuter rush hours rapidly deplete bike docks in residential zones and saturate commercial hubs, while inclement weather sharply curtails ridership.

The **Smart Bike Rental Demand Advisor (VELO Dashboard)** supports municipal fleet planners and dispatchers by forecasting hourly city-wide bicycle rental demand (`cnt`). For a chosen date, hour, and model tier, the system derives calendar dynamics automatically, fetches real-time hourly weather forecasts from the **Open-Meteo API** (or accepts validated manual weather inputs), runs deterministic inference across a 6-tier model ladder (L0–L5), displays historical held-out Mean Absolute Error (MAE) metrics alongside transparent operational disclaimers, and records structured audit logs.

---

## 2. Project Objectives & Approved Scope

### Objectives
- **Data Integrity & Sanitization:** Ingest and validate the canonical UCI Bike Sharing hourly dataset (`dataset/hour.csv`), verify zero missing values and zero duplicates, enforce Sum Constraint C-2 (`casual + registered == cnt`), and derive astronomical seasons cleanly.
- **Chronological Evaluation & Multi-Tier Ladder (L0–L5):** Benchmark naive historical baselines (L0–L3), Multiple Linear Regression (L4), and Random Forest Regression (L5) on an identical 80/20 chronological split without target leakage.
- **Live Weather Integration & Resilient Fallbacks:** Retrieve Washington, D.C. weather forecasts via Open-Meteo with a strict 2.0-second socket timeout and WMO-to-UCI code mapping, plus labelled manual weather override and deterministic fallback cascades.
- **Observable Execution Logging:** Persist every prediction, validation halt, and API fallback in thread-safe append-only JSONL logs conforming to SRS Table 9.4 with RFC 4122 UUID v4 correlation and recursive credential redaction.
- **Interactive 5-Page Dashboard:** Deliver Overview, Demand Predictor, Model Performance, Data Insights, and About Project views with stale-parameter protection and clear disclaimers.

### Approved Scope Boundaries (SRS v1.5)
- **Aggregate Demand Only:** Forecasts city-wide hourly rentals; station-level dock counts, GPS tracking, and vehicle routing are out of scope.
- **Historical Training Horizon:** Models are trained and evaluated on historical 2011–2012 records; current-day live operational accuracy is not independently verified.
- **Non-Commercial Prototype:** User authentication, bike booking, payment gateways, and automated live retraining are excluded.

---

## 3. Main Features

1. **Five-Page Streamlit UI (`app.py`):**
   - **Overview:** Dataset KPIs, historical average hourly curve, key empirical insights, and collapsible Sprint 5 demonstration guide.
   - **Demand Predictor:** Interactive date/hour picker, automatic calendar feature derivation, Open-Meteo live fetch or manual weather override, tier selection (L0–L5), guarded execution (`Predict Demand`), `Clear Prediction` reset, stale-parameter detection (`Prior Run` badge), and Request ID tracking.
   - **Model Performance:** 4 evaluation KPI cards (MAE, RMSE, $R^2$, MAPE), 6-tier comparison table, Actual vs Predicted scatter plot, L5 MDI Feature Importance bar chart, Residual Distribution histogram, Residuals vs Predicted plot, Peak-Hour operational breakdown table, and Release Gate checklist.
   - **Data Insights:** 6-tab Exploratory Data Analysis workspace covering Target Distribution, Hourly Commute curves, Seasonal patterns, Weather severity impact, Working Day split, and Pearson correlations.
   - **About Project:** Academic context, schema integrity (`C-2`, `D6`), methodology, technology stack, LaTeX MAE definition, and formal SRS v1.5 disclaimers.
2. **Fail-Safe Input & Domain Validation (`ERR_VAL_01`, `ERR_VAL_02`):** Halts malformed or out-of-range inputs prior to model execution.
3. **Graceful Degradation Hierarchy:** Deterministic multi-tier fallbacks (`L3 -> L2 -> L1 -> L0` for unseen categorical combinations; `L5 -> L4 -> L0` on missing ML artifacts; explicit `ERR_SYS_01` when all recovery paths fail).

---

## 4. System Architecture & Technology Stack

### Module Responsibilities
```
Smart_Bike_Rental_Demand_Advisor/
│
├── app.py                        # Multi-page Streamlit UI (VELO Dashboard)
├── requirements.txt              # Runtime Python dependencies
├── .gitignore                    # Excludes dataset, models, logs/, .venv/
├── README.md                     # Project documentation and setup guide
├── dataset/
│   └── hour.csv                  # UCI Bike Sharing hourly dataset (17,379 rows)
├── models/
│   └── model_bundle.joblib       # Trained model bundle & holdout metrics (auto-generated if absent)
├── logs/                         # Auto-created at runtime by ExecutionLogger
│   └── execution_log.jsonl       # Thread-safe append-only SRS Table 9.4 audit log
├── reports/
│   ├── figures/                  # EDA & evaluation Matplotlib plots (01–10 .png)
│   ├── SPRINT4_TRACEABILITY.md   # Requirements-to-tests traceability matrix
│   ├── SPRINT5_DEMO_GUIDE.md     # 5–10 minute faculty demonstration script
│   ├── FINAL_PROJECT_REPORT.md   # Comprehensive academic project report
│   └── FINAL_VIVA_PREPARATION.md # Technical & examiner viva Q&A guide
├── src/
│   ├── __init__.py
│   ├── baseline.py               # L0 baseline helpers
│   ├── calendar_utils.py         # Astronomical season & working-day feature derivation
│   ├── data_cleaning.py          # Ingestion, null/duplicate checks, schema validation
│   ├── eda.py                    # Statistical & exploratory aggregations
│   ├── evaluation.py             # MAE/RMSE/R²/MAPE, residuals, MDI importance, diagnostic plots
│   ├── logger.py                 # Table 9.4 JSONL ExecutionLogger & secret redaction
│   ├── models.py                 # ModelManager, chronological 80/20 split, L0–L5 inference
│   ├── prediction_service.py     # End-to-end workflow orchestrator
│   ├── validation.py             # Domain bounds validation (ERR_VAL_01, ERR_VAL_02)
│   ├── visualization.py          # EDA Matplotlib plotting utilities
│   └── weather.py                # Open-Meteo REST client, WMO mapping, Min-Max normalization
└── tests/
    ├── test_sprint1.py           # 33 tests (data cleaning, validation, L0, EDA)
    ├── test_sprint2.py           # 45 tests (ModelManager, L0–L5, fallbacks, bundle)
    ├── test_sprint3.py           # 76 tests (logger, workflow, UI lifecycle, regression)
    ├── test_sprint4.py           # 25 tests (calendar utilities & astronomical seasons)
    └── test_sprint4_phase3_phase4.py  # 25 tests (evaluation metrics, AC-1..12, TC-01..13, NFRs)
```

### Technology Stack
| Layer | Technology | Role |
|---|---|---|
| **Language** | Python 3.10–3.14 (verified on 3.14.2) | Core application runtime |
| **Web Interface** | Streamlit (`>=1.30.0`) | Interactive 5-page dashboard & session state |
| **Machine Learning** | Scikit-Learn (`>=1.3.0`), Joblib (`>=1.3.0`) | Linear Regression (L4), Random Forest (L5), artifact persistence |
| **Data & Statistics** | Pandas (`>=2.0.0`), NumPy (`>=1.24.0`), SciPy (`>=1.10.0`) | Dataframes, array computation, D'Agostino $K^2$ normality test |
| **Visualization** | Matplotlib (`>=3.7.0`, `Agg` backend) | Interactive & saved diagnostic figures |
| **External Weather** | Open-Meteo REST API (`urllib.request`) | Live Washington, D.C. hourly weather forecasts |

---

## 5. Dataset Description, Preprocessing & Feature Engineering

### Dataset Source (`dataset/hour.csv`)
- **Dataset:** UCI Machine Learning Repository — [Bike Sharing Dataset (#275)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (Fanaee-T & Gama, 2013; CC BY 4.0).
- **Coverage:** Capital Bikeshare system, Washington, D.C. ($38.8951^\circ\text{N}, -77.0364^\circ\text{W}$), January 1, 2011 to December 31, 2012.
- **Dimensions:** **17,379 rows** $\times$ **17 columns**, 0 missing values, 0 duplicates.
- **Target Variable (`cnt`):** Total hourly rentals ($\min = 1$, $\max = 977$, $\text{mean} = 189.46$, $\text{median} = 142.0$, $\text{std} = 181.39$, skewness $= +1.28$).

### Preprocessing & Leakage Prevention
1. **Target Leakage Guard (Constraint C-2):** `casual + registered == cnt` holds across 100% of rows; both component columns are strictly excluded from feature matrices.
2. **Design Decision D6 (`yr` Exclusion):** The binary dataset year (`yr`: 0=2011, 1=2012) and row ID (`instant`) are excluded so predictions remain applicable to future years based on physical weather and calendar inputs.
3. **Astronomical Season Mapping (`src/calendar_utils.py`):** Matches 731/731 calendar days in `hour.csv` via solstice/equinox transitions:
   - `1` (Winter): Dec 21 – Mar 20
   - `2` (Spring): Mar 21 – Jun 20
   - `3` (Summer): Jun 21 – Sep 22
   - `4` (Fall): Sep 23 – Dec 20
4. **Min-Max Normalization & Clipping (`src/weather.py`):** Weather features are normalized to $[0.0, 1.0]$ using documented UCI bounds:
   - $\text{temp}_{\text{norm}} = \text{clip}\!\left(\frac{T_{^\circ\text{C}} + 8}{47}, 0, 1\right)$, $\text{atemp}_{\text{norm}} = \text{clip}\!\left(\frac{AT_{^\circ\text{C}} + 16}{66}, 0, 1\right)$
   - $\text{hum}_{\text{norm}} = \text{clip}\!\left(\frac{\text{Humidity}\%}{100}, 0, 1\right)$, $\text{windspeed}_{\text{norm}} = \text{clip}\!\left(\frac{\text{Wind}_{\text{km/h}}}{67}, 0, 1\right)$
5. **Final 11 Predictors:** `['season', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']`.

---

## 6. Model Development, Chronological Evaluation & Authoritative Metrics

### Chronological Evaluation Methodology
Per SRS v1.5 Section 3.2 and 5.7, the dataset is partitioned chronologically without shuffling (`shuffle=False`, `split_index=13903`):
- **Training Partition (80%):** 13,903 records (`2011-01-01 00:00` to `2012-08-07 11:00`). All baselines and regression models fit exclusively on this partition.
- **Held-Out Test Partition (20%):** **3,476 records** (`2012-08-07 12:00` to `2012-12-31 23:00`). All six tiers are evaluated on identical test indices.
- **Output Constraint:** Predictions are clipped via $\max(0.0, \hat{y})$.

### Authoritative Held-Out Test Metrics ($N = 3,476$)

| Tier | Model / Approach | Training Basis | MAE | RMSE | $R^2$ | MAPE (%) | vs L1 (%) |
|:---:|:---|:---|---:|---:|---:|---:|---:|
| **L0** | Global Mean Baseline | Training mean ($\mu = 174.64$) | 174.98 | 232.61 | -0.1130 | 474.40% | -53.86% |
| **L1** | Hourly Stratified Mean | Mean grouped by `hr` | 113.73 | 167.32 | 0.4241 | 82.02% | 0.00% (Ref) |
| **L2** | Hour + Workingday Mean | Mean grouped by (`hr`, `workingday`) | 101.55 | 144.92 | 0.5680 | 57.47% | +10.71% |
| **L3** | Hour + Work + Season Mean | Mean grouped by (`hr`, `workingday`, `season`) | 95.48 | 138.17 | 0.6073 | 46.26% | +16.05% |
| **L4** | Multiple Linear Regression | `LinearRegression` on 11 features | 134.70 | 200.26 | 0.1750 | 172.28% | -18.44% |
| **L5** | Random Forest Regressor | `RandomForestRegressor` (100 trees, `random_state=42`) | **85.19** | **122.22** | **0.6927** | **38.84%** | **+25.09%** |

> **Notes on Model Behavior & Discrepancies:**
> - **Why L4 Underperforms L1:** Bike demand exhibits strong bimodal rush-hour peaks (8 AM and 5 PM) on working days; a single global linear hyperplane flattens these sharp non-linear surges, resulting in MAE 134.70 (-18.44% vs L1). Reported honestly per SRS Section 3.2.
> - **L5 Feature Importance (MDI Variance Reduction):** Dominated by `hr` (59.32%), `atemp` (10.33%), `temp` (8.64%), `workingday` (5.85%), and `hum` (5.39%).
> - **MAPE Handling:** Computed across all 3,476 test rows with zero-target exclusion safeguard enabled (test split minimum `cnt` = 1; 0 zero-target rows).
> - **Historical Sprint 3 Metric Discrepancies:** Earlier exploratory Sprint 3 notes recorded different MAE values (`142.41`, `88.58`, `76.54`, `69.31`, `105.47`, `42.18`) from an unpreserved non-chronological evaluation; the chronological holdout metrics in the table above are the sole authoritative values.

---

## 7. Weather Integration & Application Workflow

1. **Validation Layer (`src/validation.py`):** Validates `target_hour` in `0..23` (`ERR_VAL_01`), season/weather/workingday bounds (`ERR_VAL_02`), and finite manual weather ranges. Invalid inputs halt execution prior to inference.
2. **Date & Weather Branching (`src/weather.py`, `src/prediction_service.py`):**
   - *Manual Weather Override Enabled:* Validates user temperature, humidity, windspeed, and condition; sets `weather_source = "Manual Input (Labelled Fallback)"` without making network calls.
   - *Past Target Date:* Returns `historical_weather_unavailable` cleanly (no current weather substitution per Constraint C-6) and prompts manual input or L0 baseline.
   - *Future Date Beyond Open-Meteo Coverage (>7 days):* Returns `unsupported_time` (`WARN_API_02`) without fabricating a prediction.
   - *Valid Forecast Window:* Calls `https://api.open-meteo.com/v1/forecast` ($38.8951^\circ\text{N}, -77.0364^\circ\text{W}$, timeout = `2.0s`), maps WMO weather codes (unknown codes return `0` with `WARN_MAP_01`), normalizes inputs, and handles socket timeouts/HTTP errors with `WARN_API_01` and no silent L0 substitution.
3. **Audit Logging (`src/logger.py`):** Appends one JSON record to `logs/execution_log.jsonl` (creating `logs/` automatically) with 12 SRS Table 9.4 fields, distinct RFC 4122 UUID v4 `log_id` and `request_id`, and recursive redaction of sensitive keys.

---

## 8. Visualizations (`reports/figures/`)

- `01`–`05`: Exploratory analysis plots generated by `src/visualization.py` (target distribution, hourly commute curves, seasonal breakdown, weather severity, feature correlations).
- `06_actual_vs_predicted.png`: L4 vs L5 parity scatter plots against the 45° identity line.
- `07_residual_analysis.png`: L5 residual distribution histogram and KDE (`mean = +76.97`, `std = 94.95`, reflecting 2012 ridership growth).
- `08_residuals_vs_predicted.png`: Residual variance across predicted demand levels.
- `09_feature_importance.png`: L5 Random Forest MDI (Variance Reduction) feature importance ranking.
- `10_peak_hour_performance.png`: Tier MAE comparison across Morning Commute, Evening Commute, Weekend Leisure, and Off-Peak Night regimes.

---

## 9. Installation, Dataset Setup & Execution (Fresh Windows Setup)

### Prerequisites
- Windows 10 / 11 (PowerShell), macOS, or Linux
- Python 3.10 to 3.14

### Step-by-Step Setup
1. **Clone the Repository:**
   ```powershell
   git clone https://github.com/kushagrapratapsingh-30/smart-bike-rental-demand-advisor.git
   cd smart-bike-rental-demand-advisor
   ```
2. **Create and Activate a Virtual Environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install Dependencies:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. **Obtain & Place the Dataset (Required — Gitignored):**
   - Download the [UCI Bike Sharing Dataset (#275)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).
   - Extract `hour.csv` and place it at:
     `dataset/hour.csv`
   - *Model Bundle Handling:* `models/model_bundle.joblib` is also gitignored. If `models/model_bundle.joblib` is not already present, `ModelManager` automatically trains L0–L5 on the chronological 80/20 split of `dataset/hour.csv` on first launch and persists `models/model_bundle.joblib`. If ML artifacts fail to load on restricted hosts, the app gracefully degrades to baseline tiers (`WARN_SYS_01`).
5. **Run the Application:**
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser. Logging automatically initializes `logs/execution_log.jsonl`.

### Running Tests & Compilation Checks
```powershell
# Full automated test suite (204 tests across 5 test modules)
python -m unittest discover -s tests -v

# Project-wide Python bytecode check
python -m compileall -q src tests app.py
```

---

## 10. Known Limitations & Future Scope

### Limitations
1. **Historical Data Cutoff (2011–2012):** Estimators reflect 2011–2012 Washington, D.C. ridership levels; 2012 growth causes positive test residuals (mean $+76.97$) relative to 2011–mid-2012 training data, and current-day accuracy is not verified.
2. **City-Wide Aggregate Only:** Does not model individual dock station capacity or bike redistribution routing.
3. **7-Day Forecast Horizon & Live API Latency Benchmark:** Open-Meteo weather integration supports forecast dates within ~7 days. While the `2.0s` timeout is enforced in code and mocked/manual benchmarks run in $<35\text{ ms}$, live end-to-end network latency benchmarking (`NFR-1`) remains unverified in offline/sandboxed test environments, and automated graphical browser verification is marked `NOT VERIFIED` in headless test environments without a GUI browser binary.
4. **Point Predictions Only:** `Historical Test MAE` displays historical average error on held-out test data and is explicitly not a calibrated prediction interval or confidence guarantee.

### Future Scope
- Automated continuous retraining pipelines incorporating post-2012 ridership and holiday calendars.
- Station-level spatial clustering and rebalance routing optimization.
- Quantile Random Forests or conformal prediction for calibrated uncertainty bounds.

---

## 11. Academic Attribution
- **Institution:** GLA University, Greater Noida — Department of Computer Science & Engineering
- **Program:** B.Tech CSE (Artificial Intelligence & Machine Learning), Second-Year Project
- **Author:** Kushagra Pratap Singh (Roll No. 22515500052, Section NE [L2])
- **Supervisor:** Mr. Palash Singh Raghuwanshi | **Reviewer:** Mr. Gautam Mukherjee
- **Specification Baseline:** SRS v1.5 (October 2026) — Sprint 5 Complete & Release Ready
