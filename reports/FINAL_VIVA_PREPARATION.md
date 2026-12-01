# FINAL VIVA PREPARATION & EXAMINER Q&A GUIDE
## Smart Bike Rental Demand Advisor (VELO Dashboard)

---

### Purpose
This document provides clear, beginner-friendly explanations and technically precise examiner answers grounded strictly in the implemented codebase (`src/`, `app.py`, `dataset/hour.csv`, `models/model_bundle.joblib`, and `reports/SPRINT4_TRACEABILITY.md`).

---

## Part 1 — Core Concepts & Project Fundamentals (27 Essential Questions)

### 1. What is the project?
The **Smart Bike Rental Demand Advisor (VELO Dashboard)** is a Python/Streamlit ML decision-support web application that estimates total hourly city-wide bike rentals (`cnt`) for Washington, D.C. given a target date, hour, and live or manually supplied weather conditions.

### 2. Why was this project selected?
Bike-sharing operators face sudden demand surges during morning and evening rush hours and sharp ridership drops during rain or cold weather. Combining **Machine Learning** (Random Forest vs baselines), **Statistics** (skewness, correlation, residual normality testing), **Data Visualization** (Matplotlib EDA & diagnostic plots), and **Software Engineering** (input validation, fallback hierarchy, UUIDv4 JSONL logging, 204 automated tests) makes it an ideal comprehensive 2nd-year AI/ML project.

### 3. What problem does it solve?
It helps fleet managers anticipate upcoming hourly bike demand without manually converting weather units or guessing calendar rules, while protecting users from misleading forecasts through strict validation, API fallbacks, stale-parameter warnings, and historical error reporting.

### 4. Why was the UCI Bike Sharing dataset selected?
The UCI Bike Sharing Dataset (`hour.csv`, 17,379 rows across 2011–2012) is clean (0 missing values, 0 duplicates), well-documented, grounded in real Capital Bikeshare operations, and combines calendar cycles with normalized weather measurements (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`).

### 5. What is the target variable?
The target variable is **`cnt`**, an integer ($\ge 1$ in the dataset; $\ge 0$ in clipped predictions) representing total hourly bike rentals (`casual + registered`).

### 6. What are the features?
The model uses **11 active predictors**: `season` (1–4), `mnth` (1–12), `hr` (0–23), `holiday` (0/1), `weekday` (0–6), `workingday` (0/1), `weathersit` (1–4), `temp`, `atemp`, `hum`, and `windspeed` (the last four normalized to `[0.0, 1.0]`).

### 7. Why were `casual` and `registered` excluded?
Because in `hour.csv`, `casual + registered == cnt` holds for all 17,379 rows (`100%`). Both columns are components of the answer known only *after* the hour ends. Including them would constitute target leakage. Also, `instant` (row ID) and `yr` (Design Decision D6: binary 2011/2012 flag) were excluded.

### 8. What is data leakage?
Data leakage occurs when information that would not legitimately be available at prediction time (such as post-event `casual`/`registered` rider counts or future test-set rows inside training statistics) enters model training or preprocessing, producing artificially inflated accuracy that fails in real deployment.

### 9. Why chronological splitting instead of random splitting?
Bike demand is time-ordered and autocorrelated (ridership at 5 PM correlates strongly with 4 PM and 6 PM on the same day). Random splitting leaks adjacent hours across train and test sets and makes errors appear unrealistically low. Instead, we use an **80/20 chronological split** (`shuffle=False`): rows `0..13,902` (`2011-01-01` to `2012-08-07 11:00`) for training, and the final **3,476 rows** (`2012-08-07 12:00` to `2012-12-31 23:00`) as the held-out test set.

### 10. What is EDA (Exploratory Data Analysis)?
EDA summarizes data empirically before modeling (`src/eda.py`). In our project, EDA discovered that `cnt` is positively skewed (`+1.28`), working days are bimodal (8 AM & 5 PM peaks) while weekends are unimodal (1 PM peak), summer averages double winter, and bad weather halves demand.

### 11. What is correlation?
Pearson correlation ($r \in [-1, +1]$) measures the strength and direction of a *linear* relationship between two numeric variables. In `hour.csv`, `temp` ($r = +0.405$) and `hr` ($r = +0.394$) correlate positively with `cnt`, while `hum` ($r = -0.323$) correlates negatively. Correlation captures linear trends—that is why `hr` has high RF importance (`59.32%`) even though its linear correlation is moderate ($+0.394$) due to the bimodal wave!

### 12. What is standardization versus normalization?
- **Standardization (Z-score):** Centers data to mean `0` and standard deviation `1`: $(x - \mu)/\sigma$.
- **Min-Max Normalization:** Rescales values into a fixed range `[0, 1]` using known min/max bounds: $(x - x_{\min})/(x_{\max} - x_{\min})$.
Our project uses **UCI Min-Max normalization** (`src/weather.py`) with documented bounds (e.g., `(temp_c + 8) / 47`) clipped to `[0.0, 1.0]` so live Open-Meteo °C/km/h readings align with `hour.csv`.

### 13. What is Linear Regression (Tier L4)?
Linear Regression fits a weighted linear hyperplane $\hat{y} = \beta_0 + \sum \beta_i x_i$. In our project (`sklearn.linear_model.LinearRegression`), L4 serves as an interpretable parametric benchmark—and demonstrates why linear equations fail on bimodal hourly peaks (`MAE = 134.70`, worse than L1's `113.73`).

### 14. What is Random Forest (Tier L5)?
Random Forest (`RandomForestRegressor`, `n_estimators=100`, `random_state=42`) builds an ensemble of 100 decision trees on bootstrap samples of training data and averages their predictions. Each tree learns hierarchical non-linear splits (e.g., *if `workingday == 1` and `hr` in `[7,8,17,18]` and `temp > 0.5`...*), sharply reducing variance and error.

### 15. Why is Random Forest the selected model?
Across all six tiers evaluated on the identical 3,476-row chronological holdout set, L5 achieves the lowest MAE (**85.19** vs L1's `113.73`, a **+25.09%** improvement), lowest RMSE (**122.22**), highest $R^2$ (**0.6927**), and lowest MAPE (**38.84%**), while running inference in milliseconds.

### 16. What are MAE, RMSE, $R^2$, and MAPE?
- **MAE (Mean Absolute Error):** Average of $|y_i - \hat{y}_i|$ (**85.19 bikes/hr** for L5). Easy to read operationally in bikes/hour; SRS primary metric.
- **RMSE (Root Mean Squared Error):** $\sqrt{\text{mean}((y_i - \hat{y}_i)^2)}$ (**122.22** for L5). Penalizes large rush-hour errors more heavily than MAE.
- **$R^2$ (Coefficient of Determination):** Fraction of test-set variance explained (**0.6927** or 69.27% for L5; negative `-0.1130` for L0 because the 2011–mid-2012 training mean sits far below late-2012 demand).
- **MAPE (Mean Absolute Percentage Error):** Average percentage error (**38.84%** for L5), computed with a zero-target division guard.

### 17. Why can MAPE be problematic?
MAPE divides by the actual value $|(y_i - \hat{y}_i)/y_i|$. First, if any actual value equals `0`, division by zero produces `infinity` (our code filters `y_true == 0` cleanly). Second, during early-morning hours when `cnt = 1` or `2` bikes, predicting even `10` bikes creates a **400%–900%** percentage error despite being tiny operationally—which explains why naive L0 has a 474.40% MAPE.

### 18. What is overfitting?
Overfitting happens when a model memorizes noise or idiosyncratic patterns in the training data, achieving near-zero training error but high error on unseen chronological test rows. Using an unseen 20% future test split (`N=3,476`) exposes true generalization error rather than memorized training fit.

### 19. What is feature importance?
Feature importance quantifies each predictor's relative contribution to reducing variance across splits in the Random Forest (**MDI — Mean Decrease in Impurity / MSE reduction**). In our L5 bundle, `hr` accounts for **59.32%**, followed by `atemp` (**10.33%**), `temp` (**8.64%**), `workingday` (**5.85%**), and `hum` (**5.39%**).

### 20. What is the role of weather?
Temporal patterns (`hr`, `workingday`) set the underlying commuter schedule, while weather modulates amplitude: warm temperatures boost leisure and commuter cycling (`temp` $r = +0.405$), whereas high humidity and rain sharply depress demand (`Clear: 204.9` vs `Light Rain: 111.6`).

### 21. What is the purpose of the fallback mechanism?
Operational software must never crash or fabricate silent numbers when dependencies fail:
- **Categorical baseline fallback:** Unseen `(hr, workingday, season)` combinations in L3 cascade cleanly down `L3 -> L2 -> L1 -> L0`.
- **Artifact/runtime fallback:** Missing or restricted ML bundles fall back transparently to L0 (`WARN_SYS_01`, `model_fallback_l0`), or return explicit `ERR_SYS_01` if even L0 is missing.
- **Weather fallback:** If Open-Meteo times out (`>2.0s`, `WARN_API_01`) or a target date is past or >7 days ahead (`WARN_API_02`), the workflow halts cleanly and prompts the operator to use **Manual Weather Override** or explicit **L0 Baseline**.

### 22. How does Streamlit work?
Streamlit runs a Python script (`app.py`) top-to-bottom on user interaction, storing persistent state (`prediction_result`, `prediction_inputs`) in `st.session_state` and heavy read-only data/models in `@st.cache_data` and `@st.cache_resource` so CSV/model loading executes only once per session.

### 23. What is the role of each project module?
- `app.py`: 5-page UI, sidebar navigation, prediction lifecycle guards.
- `src/prediction_service.py`: End-to-end orchestrator connecting validation, calendar, weather, model, and logger.
- `src/models.py`: Chronological split, L0–L5 baselines/ML training, bundle save/load, fallback inference.
- `src/calendar_utils.py`: Solstice/equinox astronomical season and working-day calculation.
- `src/weather.py`: Open-Meteo HTTP client (2.0s timeout), WMO code mapper, Min-Max normalizer.
- `src/validation.py`: Input bounds checker (`ERR_VAL_01`, `ERR_VAL_02`).
- `src/evaluation.py`: Holdout MAE/RMSE/$R^2$/MAPE metrics, D'Agostino residual test, MDI/permutation importance, plots.
- `src/logger.py`: Thread-safe SRS Table 9.4 JSONL logger with UUIDv4 & secret redaction.
- `src/data_cleaning.py`, `src/eda.py`, `src/baseline.py`, `src/visualization.py`: Dataset validation, statistical EDA, baseline helpers, and EDA plots.

### 24. What is JSONL logging?
JSON Lines (`.jsonl`) stores one self-contained JSON object per line (`logs/execution_log.jsonl`). Unlike a single large JSON array, JSONL supports fast, thread-safe append-only writes and self-healing reads where a single corrupted line can be skipped without breaking the entire log file.

### 25. How is an API failure handled?
`src/weather.py` catches `URLError`, `HTTPError`, `TimeoutError`, and invalid JSON responses within the `2.0s` timeout. `predict_demand_workflow` logs `status="weather_api_error"` with `error_code="WARN_API_01"`, sets `predicted_cnt=None`, and guides the UI to offer Manual Weather Override—never silently swapping in fake weather or L0 numbers.

### 26. What are the project limitations?
1. Trained strictly on 2011–2012 Washington, D.C. data (present-day accuracy unverified; positive test residuals `+76.97` caused by 2012 growth exceeding 2011–mid-2012 training levels).
2. Aggregate city-wide predictions only (no per-station dock tracking).
3. Live weather forecasts capped around 7 days; past dates cannot fetch live forecasts (`Constraint C-6`).
4. Displays historical test MAE as an average reference metric—not a statistical prediction interval.
5. In the current headless/sandbox verification environment, live external Open-Meteo latency benchmarking (`NFR-1`) and graphical browser automation could not be executed.

### 27. What would be improved in the future?
Adding quantile/conformal prediction intervals, live city bikeshare API ingestion with periodic drift monitoring/retraining, station-level spatial routing models, and containerized browser-level CI/CD tests.

---

## Part 2 — Challenging Examiner Questions & Technically Accurate Answers

### Q1: "Your L0 baseline has a negative $R^2$ (`-0.1130`) and huge MAPE (`474.40%`). Is your $R^2$ calculation broken?"
> **Answer:** "No, Sir/Ma'am. A negative $R^2$ on a chronological test set is mathematically expected when the test distribution shifts upward relative to the training mean. $R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}$ compares model squared error against the *test set's own mean*. Because Washington ridership grew noticeably in late 2012, the training-only L0 mean (`174.64`) lies far below the late-2012 test average (`~251.6`), performing worse than predicting the late-2012 mean itself, yielding $R^2 = -0.1130$. Likewise, L0's 474% MAPE comes from predicting `175` bikes during 3 AM–4 AM hours when only `2–10` bikes are rented."

### Q2: "Why did L5 Random Forest underpredict peak hours by +153 to +192 bikes in your Peak-Hour Breakdown?"
> **Answer:** "Two factors documented in our diagnostics: First, Capital Bikeshare ridership expanded significantly in late 2012 (the test period) compared to 2011–mid-2012 (the training period). Because Design Decision D6 deliberately excludes `yr` so the model does not extrapolate an unbounded year trend into future decades, predictions reflect the average demand level across the training period, yielding a mean test residual of `+76.97` bikes/hr. Second, Random Forest averages leaf targets, which naturally smooths extreme upper-tail spikes."

### Q3: "Your Linear Regression (L4) lost to a simple hourly average (L1) by -18.44%. Doesn't that mean your feature engineering failed?"
> **Answer:** "On the contrary, it demonstrates why model selection and honest empirical evaluation matter. Our 11 raw normalized features represent `hr` as a single scalar `0..23`. A strictly linear equation $w_{hr} \cdot hr + \dots$ can only assign a monotonic slope to hour of the day—it cannot rise to 477 at 8 AM, fall at 11 AM, rise again to 525 at 5 PM, and drop at midnight. Rather than hiding L4 or cherry-picking splits, SRS Section 3.2 requires reporting L4 honestly to prove why non-linear tree ensembles (L5, `MAE = 85.19`) are necessary."

### Q4: "Wait—you said earlier in Sprint 3 notes L5 had MAE 42.18, now it says 85.19. Did you change the model?"
> **Answer:** "No, the trained model artifact (`models/model_bundle.joblib`, verified SHA-256) was not changed. Those earlier Sprint 3 notes referenced an exploratory random split evaluation rather than our locked chronological split. Random train/test splitting mixes adjacent hours from late 2012 into both sets, masking 2012 ridership growth and artificially halving the error to ~42. The chronological holdout split (`N = 3,476`, MAE `85.19`) is our sole authoritative benchmark because real forecasting only predicts unseen future dates."

### Q5: "How do you prove your `predict_demand_workflow` never writes secret keys or crashes under concurrent UI load?"
> **Answer:** "In `src/logger.py`, `ExecutionLogger` guards every file write with a `threading.Lock()` and runs `sanitize_payload()` recursively on `input_vector` at both write time and read time, replacing any key containing `key`, `token`, `secret`, `password`, `auth`, `credential`, or `bearer` with `[REDACTED]`. Both 20-thread concurrency and secret redaction are continuously verified in `tests/test_sprint3.py`."

### Q6: "Why does your Streamlit hero card say `Historical Test MAE: 85.2 bikes/hour` instead of showing a ± range?"
> **Answer:** "Showing `± 85.2` visually implies a calibrated prediction confidence interval, whereas MAE is simply the average absolute error across all 3,476 historical test hours—some rush hours deviate more than 85 bikes and night hours deviate by only ~11 bikes. Removing `±` and stating *"This is not a prediction interval or confidence guarantee"* keeps statistical interpretation rigorous."
