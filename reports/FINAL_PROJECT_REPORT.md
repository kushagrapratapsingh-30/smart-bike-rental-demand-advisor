# FINAL TECHNICAL PROJECT REPORT
## Smart Bike Rental Demand Advisor (VELO Dashboard)

**Institution:** GLA University, Greater Noida — Department of Computer Science & Engineering  
**Program:** B.Tech in Computer Science & Engineering (Artificial Intelligence & Machine Learning) — 2nd Year Project  
**Author:** Kushagra Pratap Singh (Roll No. 22515500052, Section NE [L2])  
**Supervisor:** Mr. Palash Singh Raghuwanshi | **Technical Reviewer:** Mr. Gautam Mukherjee  
**Specification Authority:** Software Requirements Specification (SRS) v1.5 (October 2026)  
**Repository:** `https://github.com/kushagrapratapsingh-30/smart-bike-rental-demand-advisor.git`  

---

## 1. Abstract

Urban shared-mobility operators experience severe hourly supply-demand imbalances driven by bimodal commuter rush hours and shifting weather conditions. This report presents the **Smart Bike Rental Demand Advisor (VELO Dashboard)**, an end-to-end machine learning decision-support web application built in Python, Scikit-Learn, Pandas, Matplotlib, and Streamlit in strict adherence to **SRS v1.5**. Using 17,379 historical hourly records from the UCI Capital Bikeshare dataset (2011–2012), the system enforces strict data leakage prevention (`casual`, `registered`, and `yr` excluded) and evaluates a six-tier model hierarchy (L0–L5) on an identical chronological 80/20 split (13,903 training rows; 3,476 held-out test rows). On held-out test data, the L5 Random Forest Regressor (100 trees) achieves a Mean Absolute Error (MAE) of **85.19 bikes/hour** (RMSE **122.22**, $R^2$ **0.6927**, MAPE **38.84%**), improving over the L1 hourly mean baseline (113.73 MAE) by **+25.09%**, while Multiple Linear Regression (L4, 134.70 MAE) is honestly reported as underperforming L1 due to non-linear commuting dynamics. The system integrates live Washington, D.C. weather forecasts via the Open-Meteo REST API with a 2.0-second timeout, a labelled manual weather override, deterministic fallback cascades, thread-safe Table 9.4 JSONL audit logging with RFC 4122 UUID v4 correlation, and an interactive five-page dashboard verified across 204 automated unit and integration tests.

---

## 2. Introduction

Bicycle-sharing systems provide sustainable first-and-last-mile urban transit, yet operational efficiency depends on matching bicycle availability to dynamic hourly ridership. Fleet dispatchers require timely demand estimates that incorporate calendar structure (hour of day, weekday vs weekend, holidays, seasons) and atmospheric conditions (temperature, humidity, windspeed, weather severity) without manually computing complex transformations. The VELO Dashboard translates statistical EDA, rigorous chronological machine learning evaluation, defensive software engineering, and structured telemetry into an accessible academic and operational prototype.

---

## 3. Problem Definition

Given a target date ($\text{YYYY-MM-DD}$), target hour ($h \in \{0, \dots, 23\}$), and atmospheric condition profile (retrieved live from Open-Meteo for Washington, D.C. or supplied manually), forecast the expected city-wide hourly rental count $\hat{y} \ge 0$ (`cnt`) across selectable complexity tiers (L0–L5) while guaranteeing:
1. Zero data leakage from post-hoc target components (`casual`, `registered`) or future-invalid year indicators (`yr`).
2. Transparent error reporting grounded in identical held-out chronological evaluation.
3. Safe failure and fallback semantics when inputs are invalid, historical weather is unavailable, or external weather APIs fail or time out.

---

## 4. Objectives

1. **Data Sanitization & Integrity:** Load and validate `dataset/hour.csv` (17,379 rows), verifying zero nulls, zero duplicates, valid domain ranges, and 100% compliance with sum invariant `casual + registered == cnt`.
2. **Exploratory & Statistical Profiling:** Quantify target skewness, bimodal vs unimodal hourly curves, seasonal effects, weather severity degradation, and Pearson feature correlations.
3. **Calendar & Weather Feature Pipelines:** Implement deterministic solstice/equinox season derivation (`src/calendar_utils.py`), WMO-to-UCI weather code mapping, and UCI Min-Max feature normalization (`src/weather.py`).
4. **Multi-Tier ML Evaluation Ladder (L0–L5):** Benchmark naive and grouped baselines (L0–L3) alongside Multiple Linear Regression (L4) and Random Forest Regression (L5) using strict chronological 80/20 splitting (`src/models.py`, `src/evaluation.py`).
5. **Resilient Prediction Service & Audit Logging:** Orchestrate validation, weather branching, inference, output clipping, and thread-safe 12-field JSONL audit logging (`src/prediction_service.py`, `src/logger.py`).
6. **Interactive Visualization & UI:** Deliver a polished five-page Streamlit interface (`app.py`) satisfying all SRS v1.5 lifecycle states and operational disclaimers.

---

## 5. Existing System vs. Proposed System

| Aspect | Traditional / Naive Approach | Proposed VELO Decision-Support System |
|---|---|---|
| **Demand Estimation** | Static global or hourly historical averages blind to temperature, humidity, or storm severity. | 6-tier evaluation ladder culminating in a 100-tree Random Forest incorporating 11 temporal and atmospheric features. |
| **Weather Input** | Manual lookup and raw unit conversion by operators. | Automated Open-Meteo REST retrieval (Washington, D.C.) with WMO code mapping and `[0, 1]` normalization, plus manual fallback. |
| **Failure Behavior** | Silent defaults or uncaught exceptions on invalid dates/network dropouts. | Explicit validation codes (`ERR_VAL_01`, `ERR_VAL_02`), horizon guards (`WARN_API_02`), timeout protection (`WARN_API_01`), and cascading fallbacks. |
| **Traceability** | Unlogged ad-hoc spreadsheet runs. | Append-only JSONL execution logs (Table 9.4) with distinct UUID v4 `log_id`/`request_id` and secret redaction. |

---

## 6. Requirements and Scope

Implementation adheres to **SRS v1.5** functional requirements (`FR-1.1` to `FR-3.8`), non-functional requirements (`NFR-1` to `NFR-7`), acceptance criteria (`AC-1` to `AC-12`), test cases (`TC-01` to `TC-13`), and Section 13 Release Gates.
- **In Scope:** Single-point city-wide hourly demand forecasting, live/manual weather handling, L0–L5 comparison dashboard, EDA insights, residual diagnostics, and JSONL audit logging.
- **Out of Scope:** Station-specific dock balances, live GPS routing, user accounts/payments, automated online model retraining, and present-day real-world accuracy verification.

---

## 7. System Architecture

The application follows a layered modular architecture:
1. **Presentation Layer (`app.py`):** Streamlit five-page application managing session state, stale-parameter signatures, button guards, chart rendering, and HTML/CSS cards.
2. **Orchestration & Logging Layer (`src/prediction_service.py`, `src/logger.py`, `src/validation.py`):** Enforces domain bounds prior to inference, branches across live vs manual weather, manages UUIDv4 correlation, and redacts sensitive keys.
3. **Domain Feature Layer (`src/calendar_utils.py`, `src/weather.py`, `src/data_cleaning.py`):** Translates target timestamps into astronomical seasons/working-day flags and maps Open-Meteo weather variables into UCI bounds.
4. **Modeling & Evaluation Layer (`src/models.py`, `src/baseline.py`, `src/evaluation.py`, `src/eda.py`, `src/visualization.py`):** Maintains the persisted artifact (`models/model_bundle.joblib`), executes chronological train/test evaluation, computes diagnostics/MDI importances, and produces publication plots.

---

## 8. Dataset Description

- **Source:** UCI Machine Learning Repository — Bike Sharing Dataset (#275), Capital Bikeshare (Washington, D.C.), spanning `2011-01-01 00:00` to `2012-12-31 23:00`.
- **Shape & Integrity (`dataset/hour.csv`):** 17,379 rows $\times$ 17 columns (`instant`, `dteday`, `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `casual`, `registered`, `cnt`).
- **Checks Verified (`src/data_cleaning.py`):** 0 null/missing cells, 0 duplicate rows, `cnt >= 1` across all rows, 17,379/17,379 rows satisfy `casual + registered == cnt`.

---

## 9. Data Preprocessing

1. **Schema & Bounds Validation:** Verifies presence of all 17 columns, valid domains (`hr` 0–23, `season` 1–4, `weathersit` 1–4, `workingday`/`holiday` 0–1), and non-negative counts.
2. **Leakage & Out-of-Domain Removal:** Drops `casual`, `registered` (sum leakage C-2), `instant` (surrogate key), `dteday` (raw date string after calendar derivation), and `yr` (Design Decision D6: binary 2011/2012 flag would break future-year generalization).
3. **Min-Max Weather Normalization:** Maps live/manual °C temperature (`[-8, 39]`), apparent temperature (`[-16, 50]`), humidity % (`[0, 100]`), and windspeed km/h (`[0, 67]`) into clipped `[0.0, 1.0]` scales matching `hour.csv`.

---

## 10. Exploratory Data Analysis (EDA)

Empirical findings computed from `dataset/hour.csv` (`src/eda.py`):
- **Target Variable (`cnt`):** Range `[1, 977]`, Mean = `189.46`, Median = `142.0`, Std Dev = `181.39`, Q1 = `40.0`, Q3 = `281.0`, IQR = `241.0`, Upper Fence ($Q3 + 1.5 \times \text{IQR}$) = `642.5`. Exactly **505 rows (2.91%)** exceed 642.5, representing legitimate commuter peaks rather than data errors.
- **Hourly Commute Curves:** Working days (`workingday=1`) exhibit a strong **bimodal** pattern peaking at **8:00 AM (477.0 bikes/hr)** and **5:00 PM (525.3 bikes/hr)**. Non-working days (`workingday=0`) exhibit a **unimodal** afternoon plateau peaking at **1:00 PM (372.7 bikes/hr)**.
- **Seasonality (SRS Mapping):** Summer (`3`) averages highest (**236.0** bikes/hr), followed by Spring (`2`, **208.3**), Fall (`4`, **198.9**), and Winter (`1`, **111.1**).
- **Weather Impact:** Mean demand declines sharply as conditions worsen: Clear (`1`, $n=11,413$): **204.87** $\to$ Mist/Cloudy (`2`, $n=4,544$): **175.17** $\to$ Light Rain/Snow (`3`, $n=1,419$): **111.58** $\to$ Heavy Rain (`4`, $n=3$): **74.33** (small sample $n=3$ noted explicitly).
- **Pearson Correlations with `cnt`:** Temperature (`temp`: $+0.405$, `atemp`: $+0.401$) and hour (`hr`: $+0.394$) show strongest positive linear associations; humidity (`hum`: $-0.323$) and weather severity (`weathersit`: $-0.142$) correlate negatively.

---

## 11. Statistical Analysis

Residual diagnostics for the best model (**L5 Random Forest**) on the held-out test set ($N = 3,476$, residuals defined as $e_i = y_i - \hat{y}_i$):
- **Mean Residual:** `+76.97` bikes/hr (Median: `+54.20`, Std Dev: `94.95`, IQR: `119.36`, Min: `-271.89`, Max: `+508.41`).
- **Directionality:** **2,909 predictions (83.69%)** underpredicted actual test counts while **567 (16.31%)** overpredicted. This systematic positive residual reflects overall Capital Bikeshare ridership expansion in late 2012 exceeding the 2011–mid-2012 training baseline, exacerbated by excluding `yr` (Design Decision D6).
- **Normality Test (D'Agostino $K^2$):** Statistic = `519.55`, $p = 1.51 \times 10^{-113}$ ($p < 0.001$), skewness = `+1.0177`, extreme errors ($|e_i - \mu_e| > 3\sigma$) = `41` (`1.18%`). Residuals reject strict Gaussian normality.

---

## 12. Feature Engineering

1. **Active 11-Feature Predictor Set:** `['season', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']`.
2. **Calendar Derivation (`src/calendar_utils.py`):** Verified 731/731 (100%) exact daily agreement against `hour.csv` season labels using astronomical solstice/equinox cutoffs rather than naive meteorological quarter boundaries.
3. **Fallback Key Tuples:** Grouped baselines use `hr` (L1), `(hr, workingday)` (L2), and `(hr, workingday, season)` (L3) extracted strictly from `train_df`.

---

## 13. ML Algorithms and Model Selection

Six incremental modeling tiers evaluate the bias-variance and linearity trade-offs:
- **L0 (Global Mean Baseline):** Predicts constant training scalar $\mu = 174.64$.
- **L1 (Hourly Stratified Mean):** 24 hourly group means (`hr`). Captures the average diurnal curve directly.
- **L2 (Hour + Workingday Mean):** 48 group means separating weekday bimodal commuting from weekend leisure curves.
- **L3 (Hour + Workingday + Season Mean):** 192 group means capturing seasonal amplitude shifts, with deterministic cascade `L3 -> L2 -> L1 -> L0` for unseen combinations.
- **L4 (Multiple Linear Regression):** `sklearn.linear_model.LinearRegression` fitted on the 11 normalized features. Fails to model non-linear morning/evening peaks, demonstrating why linear models are unsuitable here.
- **L5 (Random Forest Regressor — Selected Production Model):** `sklearn.ensemble.RandomForestRegressor(n_estimators=100, random_state=42, max_depth=None, criterion='squared_error')`. Ensembles 100 decision trees to capture non-linear `hr` $\times$ `workingday` $\times$ `temp` interactions cleanly.

---

## 14. Chronological Train-Test Split

Because hourly rental demand exhibits strong temporal autocorrelation, random shuffling would leak adjacent training hours into the test partition and inflate apparent accuracy. Per SRS Section 3.2:
- `shuffle = False`, `split_index = floor(0.80 * 17379) = 13903`.
- **Train Set (80%):** Rows `0..13902` (`2011-01-01 00:00` to `2012-08-07 11:00`).
- **Test Set (20%):** Rows `13903..17378` (`2012-08-07 12:00` to `2012-12-31 23:00`, $N = 3,476$).

---

## 15. Evaluation Metrics and Interpretation

- **MAE (Primary Operational KPI):** $\frac{1}{n}\sum |y_i - \hat{y}_i|$. Interpretable directly in operational units (`bikes/hour`). Note that **MAE is an average historical error magnitude, not a prediction interval or confidence guarantee**.
- **RMSE:** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$. Amplifies large rush-hour errors quadratically.
- **$R^2$ Score:** Proportion of target variance explained by predictions on the test partition ($0.6927$ for L5).
- **MAPE (%):** $\frac{100}{n}\sum \left|\frac{y_i - \hat{y}_i}{y_i}\right|$. Evaluated with zero-target exclusion protection (in `test_df`, minimum `cnt` = `1`, so 0 zero-target exclusions occur). Useful for relative scale interpretation, though inflated during low-demand night hours (`L0` reaches 474.40%).

---

## 16. Model Comparison Table (Authoritative Chronological Holdout, $N = 3,476$)

| Tier | Model / Approach | Held-Out MAE | Held-Out RMSE | $R^2$ Score | MAPE (%) | vs L1 (%) |
|:---:|:---|---:|---:|---:|---:|---:|
| **L0** | Global Mean Baseline | 174.98 | 232.61 | -0.1130 | 474.40% | -53.86% |
| **L1** | Hourly Stratified Mean | 113.73 | 167.32 | 0.4241 | 82.02% | 0.00% (Ref) |
| **L2** | Hour + Workingday Mean | 101.55 | 144.92 | 0.5680 | 57.47% | +10.71% |
| **L3** | Hour + Work + Season Mean | 95.48 | 138.17 | 0.6073 | 46.26% | +16.05% |
| **L4** | Multiple Linear Regression | 134.70 | 200.26 | 0.1750 | 172.28% | -18.44% |
| **L5** | **Random Forest Regressor** | **85.19** | **122.22** | **0.6927** | **38.84%** | **+25.09%** |

- **L5 MDI Feature Importances:** `hr` (59.32%), `atemp` (10.33%), `temp` (8.64%), `workingday` (5.85%), `hum` (5.39%), `windspeed` (2.82%), `mnth` (2.65%), `weathersit` (2.08%), `weekday` (1.79%), `season` (0.81%), `holiday` (0.31%).
- **Peak-Hour Operational Regimes (L5):** Morning Commute 7–9 AM ($N=291$): Actual `455.6`, Pred `302.2`, MAE `174.2`; Evening Commute 5–7 PM ($N=297$): Actual `599.0`, Pred `406.9`, MAE `205.1`; Weekend Leisure 12–4 PM ($N=235$): Actual `468.4`, Pred `316.2`, MAE `165.2`; Off-Peak Night 12–5 AM ($N=861$): Actual `32.2`, Pred `23.7`, MAE `11.3`.

---

## 17. Application Modules and Workflow

End-to-end orchestration in `src/prediction_service.py:predict_demand_workflow`:
1. Generates/validates RFC 4122 UUID v4 `request_id`.
2. Validates date format, hour (`0..23`), and model tier.
3. Calls `derive_calendar_features()` from `src/calendar_utils.py`.
4. Branches weather retrieval: Manual Override vs Past Date rejection vs Out-of-Horizon (`>7` days) vs Open-Meteo API fetch.
5. Assembles normalized 11-feature dictionary and calls `ModelManager.predict(..., clip_non_negative=True)`.
6. Logs outcome to `logs/execution_log.jsonl` via `ExecutionLogger` and returns structured payload to `app.py`.

---

## 18. Weather Integration

`src/weather.py` targets Washington, D.C. (`LATITUDE = 38.8951`, `LONGITUDE = -77.0364`, `TIMEZONE = "America/New_York"`, `TIMEOUT_SECONDS = 2.0`). The `WMO_CODE_MAP` maps 27 documented WMO weather interpretation codes to UCI classes `1..4`; unknown codes return `(0, "Unknown weather code...")` so callers raise `WARN_MAP_01` instead of silently guessing a class.

---

## 19. Logging and Error Handling

- **Execution Logging (`src/logger.py`):** Thread-safe (`threading.Lock`) append-only JSONL writer recording all 12 SRS Table 9.4 fields (`log_id`, `request_id`, `timestamp`, `requested_datetime`, `status`, `error_code`, `weather_source`, `api_status`, `input_vector`, `predicted_cnt`, `model_level`, `model_version`).
- **Credential Redaction:** Recursively masks sensitive keys (`key`, `token`, `secret`, `password`, `auth`, `credential`, `bearer`) as `[REDACTED]` on both write and read.
- **Standardized Error & Warning Codes:** `ERR_VAL_01` (hour bounds), `ERR_VAL_02` (domain/weather bounds), `ERR_SYS_01` (total model + baseline failure), `WARN_API_01` (API timeout/HTTP error), `WARN_API_02` (horizon >7 days), `WARN_MAP_01` (unknown WMO code), `WARN_SYS_01` (L0 fallback).

---

## 20. Testing Methodology and Results

Verified with Python `unittest` (`python -m unittest discover -s tests -v`):
- `tests/test_sprint1.py`: **33 / 33 passed** (data ingestion, nulls, schema, C-2 leakage, validation, L0, EDA).
- `tests/test_sprint2.py`: **45 / 45 passed** (bundle contract, L0–L5 baselines/ML, fallback chains, responsive layout checks, LaTeX MAE rendering).
- `tests/test_sprint3.py`: **76 / 76 passed** (Table 9.4 logging, UUIDv4, redaction, concurrency, workflow, UI button/stale/clear guards, regression).
- `tests/test_sprint4.py`: **25 / 25 passed** (calendar utils & 731-day season validation).
- `tests/test_sprint4_phase3_phase4.py`: **25 / 25 passed** (evaluation metrics, residual diagnostics, AC-1..AC-12, TC-01..TC-13, NFR-1..NFR-7).
- **Total Verified Suite:** **204 / 204 passing** (`0` failures, `0` errors, `0` skipped), plus clean project-wide compilation (`python -m compileall -q src tests app.py`) and verified headless Streamlit HTTP `/_stcore/health` 200 startup.

---

## 21. Requirements Traceability

Complete bidirectional traceability is maintained in [`reports/SPRINT4_TRACEABILITY.md`](SPRINT4_TRACEABILITY.md), mapping `FR-1.1..FR-3.8`, `NFR-1..NFR-7`, `AC-1..AC-12`, `TC-01..TC-13`, and Release Gates 1–6 to source modules and automated tests. All requirements pass except two explicitly disclosed verification boundaries: **NFR-1 live network latency** (`PARTIAL`: local inference & 2.0s socket timeout verified; live network calls blocked in sandbox) and **graphical browser automation** (`NOT VERIFIED`: no GUI browser binary available in sandbox).

---

## 22. Limitations

1. Evaluates on 2011–2012 historical data; uncalibrated for post-2012 modal shifts and produces positive test bias (`+76.97` bikes/hr) when predicting late-2012 expansion without `yr`.
2. City-wide aggregate only; no per-station dock rebalancing.
3. Weather forecasts limited to Open-Meteo's ~7-day window; past dates require manual inputs or L0 baseline.
4. Outputs deterministic point estimates with historical test MAE reference rather than calibrated prediction intervals.
5. Headless sandbox environment cannot run live Open-Meteo calls or GUI browser screenshots directly.

---

## 23. Future Enhancements

- Quantile Random Forests or conformal prediction to furnish calibrated prediction intervals.
- Continuous retraining pipeline ingesting live municipal bikeshare feeds.
- Station-level graph/spatial forecasting and truck redistribution optimization.
- Dockerized deployment with automated Playwright browser UI tests in CI/CD.

---

## 24. Conclusion

The **Smart Bike Rental Demand Advisor (VELO Dashboard)** satisfies every approved requirement of **SRS v1.5** within strict engineering, statistical, and academic boundaries. The project demonstrates transparent leakage-free ML evaluation, disciplined software architecture, resilient fallback engineering, audit observability, and 204 passing automated tests ready for academic examination and release.

---

## 25. References

1. Fanaee-T, H., & Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, Springer Berlin Heidelberg. UCI Machine Learning Repository: Bike Sharing Dataset (#275).
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
3. Open-Meteo Weather Forecast API Documentation (`https://open-meteo.com/en/docs`).
4. Streamlit Documentation (`https://docs.streamlit.io`).
5. Smart Bike Rental Demand Advisor *Software Requirements Specification (SRS) v1.5*, GLA University (October 2026).
