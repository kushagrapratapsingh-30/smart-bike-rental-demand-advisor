# SRS v1.5 FINAL COMPLIANCE & TRACEABILITY AUDIT REPORT
## Smart Bike Rental Demand Advisor (VELO Dashboard)

---

## 1. Project and Release Details

- **Project Title:** Smart Bike Rental Demand Advisor (VELO Dashboard)
- **Institution:** GLA University, Greater Noida — B.Tech CSE (AI/ML) Second-Year Project
- **Author:** Kushagra Pratap Singh (Roll No. 22515500052, Section NE [L2])
- **Supervisor:** Mr. Palash Singh Raghuwanshi | **Technical Reviewer:** Mr. Gautam Mukherjee
- **Authoritative Specification:** *Software Requirement Specification Version 1.5* (October 2026) — Immutable
- **Repository:** `https://github.com/kushagrapratapsingh-30/smart-bike-rental-demand-advisor.git` (`main`)
- **Released Baseline Commit Verified:** `92173df32fafbfa2a863f2906c82dc763776e0e3` (with pending working-tree visual remediation on `app.py` and `.streamlit/config.toml`)
- **Runtime Environment Verified:** Windows, Python `3.14.2`, Streamlit (`1.67.0` in isolated venv), Scikit-Learn (`1.9.1`), Pandas (`3.0.6`/`3.1.2`), NumPy (`2.5.3`/`2.5.5`), SciPy (`1.18.1`), Matplotlib, Joblib.

---

## 2. Audit Scope & Methodology

This audit evaluates every normative requirement in the submitted **SRS v1.5** against direct repository source inspection, executed automated tests, graphical Chrome DevTools Protocol (CDP) browser verification, live Open-Meteo API probes, and isolated clean-environment installation testing.

- **Status Taxonomy Used:**
  - **PASS:** Requirement fully implemented and verified by reproducible command output, test assertions, or direct browser/runtime evidence.
  - **PARTIAL:** Core functionality and safeguards pass, but a bounded external/statistical or environmental condition prevents full unconditional sign-off.
  - **NOT VERIFIED:** Not tested or optional scope not implemented.
  - **FAIL:** Critical non-compliance found.
- **Supporting Records Referenced (Not Duplicated):**
  - Traceability Matrix: [`reports/SPRINT4_TRACEABILITY.md`](SPRINT4_TRACEABILITY.md)
  - Sprint Closures: [`../SPRINT1_CLOSURE.md`](../SPRINT1_CLOSURE.md) through [`../SPRINT5_CLOSURE.md`](../SPRINT5_CLOSURE.md)
  - Completion Overview: [`../PROJECT_FINAL_COMPLETION_REPORT.md`](../PROJECT_FINAL_COMPLETION_REPORT.md)

---

## 3. Design Constraints & Scope Compliance (SRS Sections 1.2 & 2.4)

| ID | SRS v1.5 Constraint / Boundary | Implementation Evidence | Verification Method | Status |
|:---:|:---|:---|:---|:---:|
| **C-1** | City-level hourly demand only; no station-level inventory or GPS routing. | `app.py`, `src/models.py` predict scalar city aggregate `cnt`. | Code inspection + About Project disclaimer | **PASS** |
| **C-2** | `casual` and `registered` prohibited as predictors (`casual + registered == cnt`). | Excluded in `FEATURE_COLUMNS` (`src/models.py`); asserted on all 17,379 rows. | `test_target_leakage_constraint_c2`, `test_ac5_feature_schema_columns` | **PASS** |
| **C-3** | Training data represents Washington, D.C. 2011–2012; present-day accuracy not established. | Displayed on Overview, Demand Predictor (`Important Operational Notice`), About Project. | Chrome CDP screenshot inspection | **PASS** |
| **C-4** | API units and categories transformed to exact training schema. | `src/weather.py:normalize_weather_features`, `WMO_CODE_MAP` (28 codes). | `tests/test_sprint2.py`, `tests/test_sprint4.py` | **PASS** |
| **C-5** | Historical held-out MAE displayed separately from API status and current accuracy claims. | `app.py` renders separate Weather Details card, Hero MAE (`Historical Test MAE: 85.2 bikes/hour`), and SRS notice. | Chrome CDP verification (`reverify_2b_predictor_result.png`) | **PASS** |
| **C-6** | Do not silently substitute current weather for a requested historical hour. | `src/prediction_service.py` checks `target_dt.date() < today` $\to$ returns `historical_weather_unavailable`. | `test_ac3_past_date_unsupported_forecast` | **PASS** |
| **D6** | Exclude `yr` binary 2011/2012 predictor from candidate feature matrix. | Omitted from `FEATURE_COLUMNS` (11 features). | `test_ac5_feature_schema_columns` | **PASS** |

---

## 4. Functional Requirements Traceability (FR-1.1 through FR-3.8)

| Req ID | SRS v1.5 Summary | Implementation Module(s) | Verifying Test(s) / Evidence | Status |
|:---|:---|:---|:---|:---:|
| **FR-1.1** | Accept current time or supported Washington, D.C. date & hour (`0–23`). | `app.py` (Date/Hour widgets), `src/prediction_service.py:predict_demand_workflow` | `test_ac2_and_tc01_valid_supported_prediction`, Chrome CDP page 2 | **PASS** |
| **FR-1.2** | Validate bounds and show specific validation errors before inference. | `src/validation.py:validate_hour`, `validate_inputs`, `src/prediction_service.py:validate_request_datetime` | `test_ac1_and_tc02_invalid_hour_bounds` (`ERR_VAL_01`), `tests/test_sprint3.py` (`ERR_VAL_02`) | **PASS** |
| **FR-1.3** | Render historical demand charts by hour, season, weather & working-day status. | `app.py` (Overview & Data Insights tabs), `src/eda.py`, `src/visualization.py` | `tests/test_sprint1.py`, Chrome CDP visual inspection (`reverify_1`, `reverify_4`) | **PASS** |
| **FR-1.4** | Display requested time, estimate, weather source/status, model/fallback level, historical-MAE disclaimer. | `app.py` Hero Card + Weather Details + SRS Disclaimer Card | Chrome CDP (`reverify_2b_predictor_result.png`), `test_ac11_transparency_and_disclaimer` | **PASS** |
| **FR-2.1** | Fetch Open-Meteo hourly weather for supported times & verify returned timestamp. | `src/weather.py:fetch_open_meteo_forecast` (`target_iso` lookup in `hourly["time"]`) | Live probe (`656.75 ms`, HTTP 200), `test_tc13_successful_live_weather_prediction` | **PASS** |
| **FR-2.2** | Handle timeout, missing/invalid data, and unsupported dates with explicit status & choices. | `src/weather.py`, `src/prediction_service.py` (`WARN_API_01`, `WARN_API_02`, `WARN_MAP_01`) | `test_ac3_past_date_unsupported_forecast`, `test_ac4_and_tc03_weather_api_timeout`, `test_tc04_future_date_outside_forecast_coverage` | **PASS** |
| **FR-2.3** | Derive calendar features using documented timezone (`America/New_York`), season, holiday mappings. | `src/calendar_utils.py`, `src/weather.py` (`timezone=America%2FNew_York`) | `test_exhaustive_731_dates_against_uci_hour_csv` (731/731 exact match). *(Note: UI default `date.today()` uses host local calendar date unless overridden.)* | **PASS** |
| **FR-2.4** | Convert units and map weather codes to verified feature schema. | `src/weather.py:normalize_weather_features`, `map_wmo_code` (28 codes, unknowns $\to$ `WARN_MAP_01`) | `tests/test_sprint4.py`, `test_tc11_unknown_weather_code_warn_map_01` | **PASS** |
| **FR-2.5** | Allow manual weather input when API unavailable and label source. | `app.py` (`Manual Weather Override`), `src/prediction_service.py` (`Manual Input (Labelled Fallback)`) | `test_tc05_manual_weather_input_override`, `test_lifecycle_09_manual_weather_override_works` | **PASS** |
| **FR-2.6** | *(Optional)* Compare historical API weather with UCI weather without overwriting UCI values. | Not implemented (explicit optional scope in SRS Section 6.2 & 8.1) | Confirmed `dataset/hour.csv` immutable (SHA-256 unchanged); Archive API comparison excluded as optional. | **NOT VERIFIED** *(Optional Scope — Not Implemented)* |
| **FR-3.1** | Use same fitted preprocessing transforms and 11-feature schema as training. | `src/models.py:FEATURE_COLUMNS`, `src/weather.py:normalize_weather_features` | `test_ac5_feature_schema_columns`, `tests/test_sprint2.py` | **PASS** |
| **FR-3.2** | Return non-negative estimate or clearly labelled fallback/error. | `src/models.py:ModelManager.predict` (`clip_non_negative=True`), `src/prediction_service.py` | `test_ac2_and_tc01_valid_supported_prediction`, `test_ac8_and_tc06_tc07_model_missing_behavior` | **PASS** |
| **FR-3.3** | Show held-out MAE as historical performance; state current-day accuracy unverified. | `app.py` (`Historical Test MAE: 85.2 bikes/hour` + disclaimer text) | Chrome CDP visual check (`reverify_2b`), `test_ac11_transparency_and_disclaimer` | **PASS** |
| **FR-3.4** | Compare L0, L1, L2, L3, L4, and L5 on identical chronological held-out rows. | `src/models.py` (`shuffle=False`, `split_index=13903`), `src/evaluation.py:evaluate_all_models`, `app.py` | `test_evaluate_all_models_chronological_test_set`, `test_ac12_honest_reporting_even_if_l4_l5_do_not_beat_l1` | **PASS** |
| **FR-3.5** | Allow users to change inputs and resubmit cleanly. | `app.py` (`current_input_signature != saved_inputs`, `Prior Run` banner, `Clear Prediction`) | `tests/test_sprint3.py` lifecycle tests, Chrome CDP `Predict`/`Clear` test | **PASS** |
| **FR-3.6** | If final model missing/corrupt, use saved L0; if L0 unavailable, show error (`ERR_SYS_01`). | `src/models.py:ModelManager._load_bundle` & `predict` | `test_ac8_and_tc06_tc07_model_missing_behavior`, `test_bundle_load_corrupted_file_and_missing_l0_returns_err_sys_01` | **PASS** |
| **FR-3.7** | Label the model or baseline level that produced each estimate. | `app.py` Hero card (`Prediction Method: L5 — Random Forest Regressor`), `res["used_level"]` | `test_ac11_transparency_and_disclaimer`, Chrome CDP (`reverify_2b`) | **PASS** |
| **FR-3.8** | Use deterministic fallback rules for unseen grouped-baseline combinations (`L3->L2->L1->L0`). | `src/models.py:ModelManager.predict` | `test_ac7_and_tc08_unseen_group_fallback_chain` | **PASS** |

---

## 5. Non-Functional Requirements Traceability (NFR-1 through NFR-7)

| NFR ID | SRS v1.5 Requirement Summary | Evidence & Measured Metrics | Status |
|:---|:---|:---|:---:|
| **NFR-1** | With responsive API, $\ge 95\%$ of valid requests display $\le 3.0\text{s}$; timeout $\le 2.0\text{s}$; manual/baseline $\le 2.0\text{s}$. | `TIMEOUT_SECONDS = 2.0` enforced in `src/weather.py`. Local baseline median `0.69 ms`, Manual L5 median `17.99 ms`, Mock API median `18.42 ms`. Live 5-request probe against `api.open-meteo.com`: `5/5` HTTP 200 (`avg = 656.04 ms`, `median = 548.31 ms`, `max = 1002.83 ms`, all `< 2.0s`). *Continuous 95th-percentile external SLA across changing network loads cannot be guaranteed from a 5-probe sample.* | **PARTIAL** |
| **NFR-2** | Validate user inputs & API responses (timestamps, units, ranges, missing fields, categories) before inference. | `src/validation.py`, `src/weather.py`, `src/prediction_service.py` verified across boundary and malformed-payload tests. | **PASS** |
| **NFR-3** | Log every request outcome with UUID, timestamp, status, weather source, model/fallback level & version; never log secrets. | `src/logger.py:ExecutionLogger` writes 12-field Table 9.4 JSONL with distinct RFC 4122 UUID v4 `log_id`/`request_id`, `threading.Lock()`, and recursive redaction (`test_ac9_and_tc13_logging_schema_and_uuid`, `tests/test_sprint3.py`). | **PASS** |
| **NFR-4** | Identical valid inputs under deterministic configuration produce identical outputs. | `random_state=42`, deterministic baselines; verified by 5-iteration test `test_ac10_and_tc09_deterministic_invariance`. | **PASS** |
| **NFR-5** | Remain usable when API unavailable via labelled manual input or baseline; never imply missing weather was fetched. | Verified offline/timeout handling returns `WARN_API_01`; manual override labels `Manual Input (Labelled Fallback)`; L0 fallback logs explicitly. | **PASS** |
| **NFR-6** | Disclose 2011–2012 training period and unverified present-day accuracy. | Disclosed on Overview, Demand Predictor (`Important Operational Notice`), Model Performance, About Project, README, and Demo Guide (verified visually in Chrome screenshots). | **PASS** |
| **NFR-7** | Map each requirement to $\ge 1$ test case and record results and unresolved defects. | Documented in [`SPRINT4_TRACEABILITY.md`](SPRINT4_TRACEABILITY.md) and this audit report across all **204 / 204** passing tests and disclosed visual/network findings. | **PASS** |

---

## 6. Acceptance Criteria (AC-1 to AC-12) & Appendix C Test Matrix (TC-01 to TC-13)

- **Acceptance Criteria (`AC-1` to `AC-12`):** **12 / 12 PASS** — verified directly in `tests/test_sprint4_phase3_phase4.py:TestSprint4Phase4AcceptanceAndNFR` (`204/204` total suite passing after latest edits).
- **Appendix C Test Matrix (`TC-01` to `TC-13`):** **13 / 13 PASS** — `TC-01` through `TC-13` automated assertions pass completely in `tests/test_sprint1.py`, `tests/test_sprint2.py`, `tests/test_sprint3.py`, `tests/test_sprint4.py`, and `tests/test_sprint4_phase3_phase4.py`.
- **Section 13 Release Gates (10 Checklist Items):**
  1. Actual `hour.csv` schema, 17,379 record count, `cnt`, attribution confirmed: **PASS**
  2. Season boundaries vs `dteday` verified (`731/731` exact match): **PASS**
  3. Normalized weather fields & Appendix B min-max formulas verified against `hour.csv`: **PASS**
  4. Open-Meteo `wind_speed_10m` (`km/h`) matched to UCI `67 km/h` divisor: **PASS**
  5. Explicit WMO weather-code mapping (`28` codes) & unknown rejection (`WARN_MAP_01`): **PASS**
  6. D.C. observed-holiday schedule & `workingday` parity verified (`731/731` exact match): **PASS**
  7. Forecast endpoint & 7-day coverage verified against live `api.open-meteo.com` (`5/5` HTTP 200); historical archive optional (`FR-2.6`) not implemented: **PASS** *(Forecast)* / **NOT VERIFIED** *(Optional Archive)*
  8. Full chronological 80/20 split (`13,903 / 3,476`) & L0–L5 actual scores recorded: **PASS**
  9. Appendix C matrix executed (`204/204` passing) & software versions documented: **PASS**
  10. Bundle artifact version compatibility & zero secrets verified (`model_bundle.joblib`, `src/logger.py`): **PASS**

---

## 7. ML, Statistical Evaluation & Visualization Verification

Authoritative chronological holdout metrics ($N = 3,476$, `2012-08-07 12:00` to `2012-12-31 23:00`):

| Tier | Model / Approach | MAE | RMSE | $R^2$ | MAPE (%) | vs L1 (%) |
|:---:|:---|---:|---:|---:|---:|---:|
| **L0** | Global Mean Baseline ($\mu = 174.64$) | 174.98 | 232.61 | -0.1130 | 474.40% | -53.86% |
| **L1** | Hourly Stratified Mean | 113.73 | 167.32 | 0.4241 | 82.02% | 0.00% (Ref) |
| **L2** | Hour + Workingday Mean | 101.55 | 144.92 | 0.5680 | 57.47% | +10.71% |
| **L3** | Hour + Work + Season Mean | 95.48 | 138.17 | 0.6073 | 46.26% | +16.05% |
| **L4** | Multiple Linear Regression | 134.70 | 200.26 | 0.1750 | 172.28% | -18.44% |
| **L5** | **Random Forest Regressor** (100 trees, `random_state=42`) | **85.19** | **122.22** | **0.6927** | **38.84%** | **+25.09%** |

- **Statistical Diagnostics (`src/evaluation.py`):** L5 residuals ($e_i = y_i - \hat{y}_i$) show mean `+76.97`, std `94.95`, D'Agostino $K^2 = 519.55$ ($p = 1.51 \times 10^{-113}$), zero-target count `0` (`min(cnt) = 1`).
- **Visualizations:** EDA figures `01`–`05` and evaluation figures `06`–`10` generated in `reports/figures/`, plus interactive Matplotlib & KaTeX displays rendered in Chrome.

---

## 8. Browser Remediation, Screenshots & Diagnostics

- **Automation Method:** Headless Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`, `1440x1080`) controlled over Chrome DevTools Protocol (`test1_browser_reverify.py`). *(Playwright and Selenium are not installed in the Python environment.)*
- **Visual Fixes Applied & Verified:**
  1. Added `.streamlit/config.toml` enforcing `[theme] base="light"` compatible with VELO `#F8FAFC` / `#FFFFFF` cards.
  2. Added accessible contrast rules for widget labels (`rgb(15, 23, 42)`), selected/inactive `Data Insights` tabs (`rgb(13, 148, 136)` / `rgb(15, 23, 42)`), primary `Predict Demand` button (`#FFFFFF` on `#0D9488`), and secondary `Clear Prediction` button (`rgb(15, 23, 42)` on `rgb(255, 255, 255)`).
  3. Replaced literal `$Q3 + 1.5 \times IQR$` inside HTML with `st.latex(...)` (`.katex` count = `1`, `$Q3` absent) and `$n=3$` with `<em>n</em> = 3`.
- **Verified Post-Fix Browser Checks:** All 5 pages rendered cleanly; live Open-Meteo prediction (`283 bikes / hour`) and `Clear Prediction` reset verified; `Historical Test MAE: 85.2 bikes/hour` displayed without `±`; `Mobile 390px` horizontal overflow check passed (`True`); **0 console errors and 0 JavaScript exceptions**.

---

## 9. Fresh-Machine Reproducibility & Regression Summary

- **Isolated Clean Installation Verified:** Cloned `92173df32fafbfa2a863f2906c82dc763776e0e3` into an isolated temp directory, created fresh Python `3.14` `.venv`, installed `requirements.txt`, downloaded UCI Dataset #275 (`hour.csv`) directly (`HTTP 200`, `3.45s` after one 30s timeout on initial attempt), confirmed automatic generation of `models/model_bundle.joblib`, passed all **204/204** tests (`19.254s`), verified Streamlit `/_stcore/health` `HTTP 200`, and cleaned up temporary folders completely.
- **Post-Remediation Verification (Current Working Tree):**
  - `python -m unittest discover -s tests -v`: **204 / 204 passing** (`20.093s`, `0` failed, `0` errors, `0` skipped).
  - `python -m compileall -q src tests app.py`: **Exit 0**.
  - `git diff --check`: **Exit 0**.
  - Immutable Hashes: `dataset/hour.csv` (`E03DE4EE...04F`) and `models/model_bundle.joblib` (`17CF18C4...3FE`) **UNCHANGED**.

---

## 10. Known Limitations & Final Compliance Summary

- **Known Limitations:**
  1. Historical 2011–2012 training scope (present-day accuracy unverified; positive late-2012 residuals without `yr`).
  2. Aggregate city-wide demand only (C-1).
  3. Open-Meteo 7-day forecast limit; past dates blocked (`C-6`) because optional Historical Archive comparison (`FR-2.6`) is not implemented.
  4. `NFR-1` continuous third-party API SLA cannot be guaranteed beyond the observed 5-request probe window (**PARTIAL**).
  5. Browser automation executed via Chrome CDP WebSocket harness due to absence of `playwright`/`selenium` packages.
- **Overall SRS v1.5 Audit Conclusion:** **SUBSTANTIALLY COMPLIANT** — Every mandatory functional requirement (`17/17`), constraint (`6/6`), acceptance criterion (`12/12`), test case (`13/13`), and safety fallback passes with verified evidence; optional `FR-2.6` is honestly marked unimplemented, and `NFR-1` retains its transparent **PARTIAL** external SLA designation.
