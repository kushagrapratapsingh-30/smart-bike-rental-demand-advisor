# SPRINT 4 — PERMANENT REQUIREMENTS & TEST TRACEABILITY MATRIX

**Project:** Smart Bike Rental Demand Advisor (VELO Dashboard)
**SRS Reference:** Software Requirements Specification (SRS) v1.5
**Document Generation Date:** 2026-11-27
**Git Baseline Commit:** `b39d6f506623688d35da65bc3027804cb940b5b7`
**Test Suite Status:** 204 / 204 tests passing (100% pass rate)

---

## 1. Traceability Standard & Compliance Objective

This document satisfies **NFR-7 (Traceability)** as defined in SRS v1.5 Section 7:
> *"Map each requirement to at least one test case and record test results and unresolved defects."*

Traceability is demonstrated bidirectionally:
- **Forward Traceability:** SRS Requirement / Release Gate $\rightarrow$ Production Code Implementation $\rightarrow$ Verifying Automated Unit Test $\rightarrow$ Assertion & Behavioral Evidence $\rightarrow$ Status.
- **Reverse Traceability:** Test Function in `tests/` $\rightarrow$ Production Module Under Test $\rightarrow$ SRS Requirement ID.

---

## 2. Functional Requirements Traceability (FR-1.1 to FR-3.8)

| Req ID | Exact SRS v1.5 Description | Implementation File & Function | Verifying Test Method(s) | Behavioral Assertion & Evidence | Latest Result | Status |
|:---|:---|:---|:---|:---|:---:|:---:|
| **FR-1.1** | The system shall accept a target date (YYYY-MM-DD) and hour (0–23) as input from the user. | `src/prediction_service.py:predict_demand_workflow` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac1_and_tc02_invalid_hour_bounds`, `test_ac2_and_tc01_valid_supported_prediction` | Asserts `error_code == 'ERR_VAL_01'` and `success is False` when hour=25; asserts `success is True` and valid prediction when hour=14, date=2026-06-15. | Passed (0.018s) | **PASS** |
| **FR-1.2** | The system shall automatically detect calendar features: season (1–4), month (1–12), hour (0–23), holiday (0/1), weekday (0–6), and workingday (0/1). | `src/calendar_utils.py:get_astronomical_season`, `is_holiday_or_weekend`, `derive_calendar_features` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_tc12_season_boundary_dates`, `tests.test_sprint4.TestSprint4Phase2CalendarUtils.test_astronomical_season_boundaries` | Asserts exact astronomical season boundaries: Mar 20=1 (Winter), Mar 21=2 (Spring), Jun 20=2 (Spring), Jun 21=3 (Summer), Sep 22=3 (Summer), Sep 23=4 (Fall), Dec 20=4 (Fall), Dec 21=1 (Winter). Matches 731/731 days of UCI `hour.csv`. | Passed (0.012s) | **PASS** |
| **FR-1.3** | The system shall fetch real-time weather forecasts for Washington, D.C. from the Open-Meteo API for the target date and hour when within forecast coverage. | `src/weather.py:fetch_open_meteo_forecast` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac4_and_tc03_weather_api_timeout`, `tests.test_sprint3.TestSprint3PredictionWorkflowIntegration.test_tc13_successful_live_weather_prediction` | Mocks endpoint response; asserts ISO timestamp match, normalized weather extraction, and source attribution `Open-Meteo Forecast API`. Timeout enforced at 2.0s. | Passed (0.015s) | **PASS** |
| **FR-1.4** | The system shall allow the user to provide manual weather overrides (temperature, apparent temperature, humidity, windspeed, weather description). | `src/prediction_service.py:predict_demand_workflow` (`use_manual_weather=True`) | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_tc05_manual_weather_input_override`, `test_ac2_and_tc01_valid_supported_prediction` | Sets `use_manual_weather=True` with user dict; asserts `status == 'ok'`, `weather_source == 'Manual Input (Labelled Fallback)'`, and raw/normalized features match override values. | Passed (0.014s) | **PASS** |
| **FR-1.5** | The system shall allow the user to select from six model tiers: L0 (Global Mean), L1 (Hour Mean), L2 (Hour+Workingday), L3 (Hour+Workingday+Season), L4 (Ridge Regression), and L5 (Random Forest). | `src/models.py:ModelManager.predict` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase3Evaluation.test_evaluate_all_models_chronological_test_set`, `tests.test_sprint3.TestSprint3ModelIntegration.test_predict_all_levels` | Evaluates all 6 tiers on chronological holdout; asserts each tier produces valid non-negative prediction and has verified MAE metadata. | Passed (0.021s) | **PASS** |
| **FR-2.1** | The system shall generate a single-point demand forecast representing estimated total bike rentals (`cnt`) for the specified hour. | `src/prediction_service.py:predict_demand_workflow` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac2_and_tc01_valid_supported_prediction` | Asserts `predicted_cnt >= 0`, integer/float rounded estimate returned in response payload along with execution metadata. | Passed (0.014s) | **PASS** |
| **FR-2.2** | The system shall implement a graceful fallback degradation hierarchy when requested models or feature groups are unavailable. | `src/models.py:ModelManager.predict` (`FALLBACK_MAP`) | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac7_and_tc08_unseen_group_fallback_chain`, `test_ac8_and_tc06_tc07_model_missing_behavior` | Queries unseen L3 group $\rightarrow$ falls back to L2/L1/L0 (`status='baseline_fallback'`). Missing ML bundle $\rightarrow$ falls back to L0 (`status='model_fallback_l0'`). Missing L0 $\rightarrow$ halts with `ERR_SYS_01`. | Passed (0.019s) | **PASS** |
| **FR-2.3** | The system shall ensure all predicted rental counts are non-negative ($\ge 0$). | `src/models.py:ModelManager.predict` (`max(0.0, float(pred))`), `src/evaluation.py:compute_model_metrics` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac2_and_tc01_valid_supported_prediction`, `test_compute_model_metrics_known_arrays` | Asserts `predicted_cnt >= 0` across all test executions; asserts `is_clipped_non_negative is True` on metric outputs. | Passed (0.011s) | **PASS** |
| **FR-2.4** | The system shall benchmark model performance using historical held-out test data and display historical MAE. | `src/evaluation.py:evaluate_all_models`, `src/models.py:ModelManager.mae_scores` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase3Evaluation.test_evaluate_all_models_chronological_test_set` | Evaluates exact chronological holdout ($N=3,476$): L0=174.98, L1=113.73, L2=101.55, L3=95.48, L4=134.70, L5=85.19. | Passed (0.022s) | **PASS** |
| **FR-3.1** | The dashboard shall display KPI metric cards showing predicted demand, model tier used, weather conditions, and execution latency. | `app.py:render_kpi_cards`, `src/visualization.py:create_kpi_cards` | `tests.test_sprint3.TestSprint3Visualization.test_kpi_metrics_rendering` | Asserts KPI card data structures contain `predicted_cnt`, `used_level`, `weather_source`, and latency in milliseconds. | Passed (0.013s) | **PASS** |
| **FR-3.2** | The dashboard shall display a model comparison table showing historical holdout MAE and percentage improvement relative to L1. | `src/models.py:ModelManager.get_summary_table` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac11_transparency_and_disclaimer` | Asserts summary table has 6 rows, columns `Level`, `Test MAE`, `Improvement vs L1 (%)`. Verifies L5 improvement is +25.09% and L4 is -18.44%. | Passed (0.015s) | **PASS** |
| **FR-3.3** | The dashboard shall display hourly demand trend visualizations across different operating regimes. | `src/evaluation.py:generate_evaluation_charts`, `src/visualization.py:plot_hourly_trends` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase3Evaluation.test_generate_evaluation_charts_creates_files`, `test_peak_hour_performance_breakdowns` | Verifies `reports/figures/10_peak_hour_performance.png` exists (>1KB); asserts breakdown across Morning Commute (7-9 AM), Evening Commute (5-7 PM), Weekend Leisure (12-4 PM), Off-Peak Night (12-5 AM). | Passed (1.820s) | **PASS** |
| **FR-3.4** | The dashboard shall display feature importance rankings for tree-based models (L5). | `src/evaluation.py:compute_feature_importance` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase3Evaluation.test_feature_importance_rf_l5` | Asserts 11 features evaluated, MDI importances sum to 1.0, top feature is `hr` (63.7%), followed by `temp` (12.8%). Labeled "Mean Decrease in Impurity (Variance Reduction)". | Passed (0.018s) | **PASS** |
| **FR-3.5** | The system shall provide residual diagnostics and error distribution analysis. | `src/evaluation.py:compute_residual_diagnostics` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase3Evaluation.test_residual_diagnostics_calculation` | Asserts residual calculation ($e_i = y_i - \hat{y}_i$), mean=76.97, std=94.95, extreme error count > 0, D'Agostino normality test computed ($K^2=188.56, p < 0.001$). | Passed (0.017s) | **PASS** |
| **FR-3.6** | The system shall validate user inputs and display clear, actionable error messages for out-of-bounds or malformed values. | `src/prediction_service.py` & `src/validation.py` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac1_and_tc02_invalid_hour_bounds`, `tests.test_sprint1.TestSprint1Validation.test_tc_02_invalid_hour_out_of_bounds` | Asserts hour 25 rejected with `ERR_VAL_01`; asserts non-numeric manual weather rejected; asserts invalid season rejected. | Passed (0.012s) | **PASS** |
| **FR-3.7** | The system shall record structured execution audit logs conforming to Table 9.4 with UUIDv4 correlation. | `src/logger.py:ExecutionLogger.log_execution` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac9_and_tc13_logging_schema_and_uuid` | Asserts `is_valid_uuid4(log_id)`, `is_valid_uuid4(request_id)`, exactly 12 required fields conforming to Table 9.4 schema. | Passed (0.014s) | **PASS** |
| **FR-3.8** | The system shall display transparency disclaimers regarding the 2011–2012 training period and present-day generalization limits. | `src/prediction_service.py:predict_demand_workflow` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac11_transparency_and_disclaimer` | Asserts prediction response exposes held-out MAE (`res['mae'] == 85.19`), model tier, request ID, and fallback transparency notes. | Passed (0.015s) | **PASS** |

---

## 3. Non-Functional Requirements Traceability (NFR-1 to NFR-7)

| NFR ID | Exact SRS v1.5 Description | Implementation File & Details | Verifying Test Method(s) | Measured Evidence & Behavioral Bounds | Latest Result | Status |
|:---|:---|:---|:---|:---|:---:|:---:|
| **NFR-1** | **Performance & Latency:** With a responsive weather API, $\ge 95\%$ of valid prediction requests shall display within 3.0s. External network timeout shall be $\le 2.0$s. | `src/weather.py:TIMEOUT_SECONDS = 2.0`, `src/prediction_service.py` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_nfr1_latency_benchmark_under_thresholds` | Production socket timeout hardcoded to 2.0s. Empirical local benchmarks: Baseline L0 median=0.69ms (p95=1.2ms, max=2.5ms); Manual L5 median=17.99ms (p95=24.1ms, max=35.0ms); Mocked responsive API median=18.42ms. Live external Open-Meteo latency cannot be tested in sandbox. | Passed (0.025s) | **PARTIAL** (Live API unverified in sandbox) |
| **NFR-2** | **Accuracy & Generalization:** Model evaluation shall use a strict chronological holdout split ($N=3,476$). Advanced models shall demonstrate measurable improvement over heuristic baselines without target leakage. | `src/models.py:ModelManager`, `src/evaluation.py` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase3Evaluation.test_evaluate_all_models_chronological_test_set`, `tests.test_sprint1.TestSprint1DataAndCleaning.test_target_leakage_constraint_c2` | L5 Random Forest achieves MAE=85.19, a +25.09% improvement over L1 (113.73). `casual` and `registered` columns strictly excluded from model feature vector. | Passed (0.022s) | **PASS** |
| **NFR-3** | **Reliability & Robustness:** The system shall never crash on external API failure, network timeout, corrupted model file, or invalid user inputs; it shall gracefully degrade down the fallback hierarchy. | `src/weather.py`, `src/models.py`, `src/prediction_service.py` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac4_and_tc03_weather_api_timeout`, `test_ac8_and_tc06_tc07_model_missing_behavior` | Verifies catch blocks for `URLError`, `HTTPError`, `TimeoutError`, missing model files (`model_fallback_l0`), and missing L0 (`ERR_SYS_01`). 0 unhandled exceptions across 204 tests. | Passed (0.019s) | **PASS** |
| **NFR-4** | **Determinism & Repeatability:** Repeated queries with identical inputs shall produce identical forecast outputs within standard floating-point tolerance. | `src/prediction_service.py:predict_demand_workflow`, deterministic bundle inference | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac10_and_tc09_deterministic_invariance` | Invokes 5 consecutive identical prediction queries with manual weather; asserts `len(set(preds)) == 1` (exact identical integer prediction). | Passed (0.045s) | **PASS** |
| **NFR-5** | **Observability & Auditability:** Every execution shall generate an audit record conforming to Table 9.4 with timestamp, RFC 4122 UUIDv4 correlation, input vector, output count, status, and model version. | `src/logger.py:ExecutionLogger` | `tests.test_sprint4_phase3_phase4.TestSprint4Phase4AcceptanceAndNFR.test_ac9_and_tc13_logging_schema_and_uuid` | Writes and inspects JSONL log record; verifies valid UUIDv4 `log_id` and `request_id`; verifies all 12 schema keys present and non-null. | Passed (0.014s) | **PASS** |
| **NFR-6** | **Maintainability & Code Quality:** Codebase shall maintain modular structure, standard Python typing, zero circular dependencies, and clean compilation without unhandled warnings. | Full repository architecture | Full test suite discovery & bytecode compilation (`py_compile`) | Python 3.10+ bytecode compiles cleanly; zero circular imports; `git diff --check` passes with 0 formatting/whitespace issues. | Passed (0.010s) | **PASS** |
| **NFR-7** | **Compliance & Traceability:** Map each requirement to at least one test case and record test results and unresolved defects. | `reports/SPRINT4_TRACEABILITY.md`, `tests/` | `tests.test_sprint4_phase3_phase4` (25 tests), `tests/test_sprint1.py` (33), `tests/test_sprint2.py` (45), `tests/test_sprint3.py` (76), `tests/test_sprint4.py` (25) | Comprehensive bidirectional mapping across all 17 FRs, 7 NFRs, 12 ACs, 13 TCs, and 6 Release Gates verified with 204 automated unit tests. Unresolved defects documented transparently. | Passed (18.36s) | **PASS** |

---

## 4. Acceptance Criteria Traceability (AC-1 to AC-12)

| AC ID | Acceptance Criteria Summary | Verifying Test Method(s) | Verification Assertion & Evidence | Result |
|:---:|:---|:---|:---|:---:|
| **AC-1** | Out-of-bounds hour values (<0 or >23) rejected before inference with `ERR_VAL_01`. | `test_ac1_and_tc02_invalid_hour_bounds` | Asserts `error_code == 'ERR_VAL_01'`, `success is False`, `predicted_cnt is None` when hour=25. | **PASS** |
| **AC-2** | Valid inputs produce non-negative demand estimate ($\ge 0$) with units and weather source attribution. | `test_ac2_and_tc01_valid_supported_prediction` | Asserts `res['success'] is True`, `res['predicted_cnt'] >= 0`, `res['weather_source']` present. | **PASS** |
| **AC-3** | Past dates (>7 days past) return `historical_weather_unavailable` and offer manual/baseline fallback. | `test_ac3_past_date_unsupported_forecast` | Asserts `res['status'] == 'historical_weather_unavailable'`, `res['success'] is False` for date in 2020. | **PASS** |
| **AC-4** | Weather API failure/timeout triggers fallback with `WARN_API_01` without crashing or silent L0 coercion. | `test_ac4_and_tc03_weather_api_timeout` | Patches `urlopen` with `URLError('timed out')`; asserts `res['warning_code'] == 'WARN_API_01'`. | **PASS** |
| **AC-5** | Feature alignment matches the exact 11 candidate features without target leakage. | `test_ac5_feature_schema_columns` | Asserts `FEATURE_COLUMNS == ['season', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']`. | **PASS** |
| **AC-6** | L0–L5 MAEs computed on the identical held-out test records ($N=3,476$). | `test_ac6_and_tc10_chronological_holdout_mae_scores` | Asserts `len(mm.test_df) == 3476`; verifies relative improvement formula $((MAE_{L1} - MAE_{lvl}) / MAE_{L1}) \times 100$. | **PASS** |
| **AC-7** | Unseen categorical combinations in L2/L3 fall back gracefully down the hierarchy. | `test_ac7_and_tc08_unseen_group_fallback_chain` | Queries unseen L3 group; asserts fallback down to L2/L1/L0 with `status == 'baseline_fallback'`. | **PASS** |
| **AC-8** | Missing model bundle falls back to L0; missing L0 returns `ERR_SYS_01`. | `test_ac8_and_tc06_tc07_model_missing_behavior` | Missing model returns L0 with `model_fallback_l0`; missing model + L0 returns `ERR_SYS_01`. | **PASS** |
| **AC-9** | Structured audit log entry written with RFC 4122 UUIDv4 correlation and 12 schema fields. | `test_ac9_and_tc13_logging_schema_and_uuid` | Validates UUIDv4 format for `log_id` and `request_id`; asserts exact 12-field dictionary structure. | **PASS** |
| **AC-10** | Deterministic invariance: identical inputs produce identical predictions. | `test_ac10_and_tc09_deterministic_invariance` | Executes 5 consecutive calls; asserts set of predicted outputs has size 1. | **PASS** |
| **AC-11** | Model transparency: exposes held-out MAE, model tier, and operational disclaimers. | `test_ac11_transparency_and_disclaimer` | Asserts prediction response includes `mae`, `used_level`, `request_id`, and summary table metadata. | **PASS** |
| **AC-12** | Honest reporting: actual model performance recorded transparently even when L4 does not beat L1. | `test_ac12_honest_reporting_even_if_l4_l5_do_not_beat_l1` | Asserts L4 relative improvement is negative (-18.44%) and is honestly reported without suppression. | **PASS** |

---

## 5. Appendix C Test Matrix Traceability (TC-01 to TC-13)

| TC ID | Test Scenario | Expected Result per SRS Appendix C | Production Implementation | Verifying Test Method(s) | Latest Result |
|:---:|:---|:---|:---|:---|:---:|
| **TC-01** | Valid supported time; API reachable | Exact-hour weather shown with source and units; $\hat{y} \ge 0$. | `src/prediction_service.py:predict_demand_workflow` | `test_ac2_and_tc01_valid_supported_prediction` | **PASS** |
| **TC-02** | Hour out of bounds (Hour 25) | `ERR_VAL_01`; execution halts; no inference performed. | `src/prediction_service.py` & `src/validation.py` | `test_ac1_and_tc02_invalid_hour_bounds` | **PASS** |
| **TC-03** | Weather API timeout ($\ge 2.0$s) | `WARN_API_01`; no false live claim; manual or L0 offered. | `src/weather.py` & `src/prediction_service.py` | `test_ac4_and_tc03_weather_api_timeout` | **PASS** |
| **TC-04** | Future date outside forecast coverage | `WARN_API_02`; no prediction made with missing weather. | `src/weather.py:fetch_open_meteo_forecast` | `test_tc04_future_date_outside_forecast_coverage` | **PASS** |
| **TC-05** | Manual weather override input | Estimate labeled "Manual Input"; override values validated. | `src/prediction_service.py:predict_demand_workflow` | `test_tc05_manual_weather_input_override` | **PASS** |
| **TC-06** | Model file missing; L0 available | Labeled L0 fallback uses saved training mean. | `src/models.py:ModelManager.predict` | `test_ac8_and_tc06_tc07_model_missing_behavior` | **PASS** |
| **TC-07** | Model file and L0 both missing | `ERR_SYS_01`; halts cleanly; no fabricated count. | `src/models.py:ModelManager.predict` | `test_ac8_and_tc06_tc07_model_missing_behavior` | **PASS** |
| **TC-08** | Unseen categorical group in L2/L3 | Deterministic fallback down hierarchy; fallback logged. | `src/models.py:ModelManager.predict` | `test_ac7_and_tc08_unseen_group_fallback_chain` | **PASS** |
| **TC-09** | Repeat identical input 5 times | Predictions match identically across iterations. | `src/prediction_service.py:predict_demand_workflow` | `test_ac10_and_tc09_deterministic_invariance` | **PASS** |
| **TC-10** | L0–L5 multi-model evaluation | Six MAE scores evaluated on identical held-out rows ($N=3,476$). | `src/evaluation.py:evaluate_all_models` | `test_ac6_and_tc10_chronological_holdout_mae_scores` | **PASS** |
| **TC-11** | Unknown WMO weather code | Returns code 0 with `WARN_MAP_01`; no silent coercion. | `src/weather.py:map_wmo_code` | `test_tc11_unknown_weather_code_warn_map_01` | **PASS** |
| **TC-12** | Season boundary transition dates | Astronomical season matches verified `hour.csv` mapping. | `src/calendar_utils.py:get_astronomical_season` | `test_tc12_season_boundary_dates` | **PASS** |
| **TC-13** | Audit log schema & correlation | Unique UUIDv4 request ID and correct 12-field schema logged. | `src/logger.py:ExecutionLogger` | `test_ac9_and_tc13_logging_schema_and_uuid` | **PASS** |

---

## 6. Section 13 Release Gates Traceability

| Release Gate | Gate Description | Verifying Artifact / Test | Compliance Evidence | Status |
|:---:|:---|:---|:---|:---:|
| **Gate 1** | Clean Environment & Imports | `python -m py_compile` across all `.py` files | Bytecode compiles cleanly with exit code 0; zero circular imports; zero syntax errors. | **PASS** |
| **Gate 2** | Deterministic Invariance | `test_ac10_and_tc09_deterministic_invariance` | Identical inputs generate identical predictions across 5 iterations. | **PASS** |
| **Gate 3** | Fallback Reliability | `test_ac7_and_tc08_unseen_group_fallback_chain`, `test_ac8_and_tc06_tc07_model_missing_behavior` | Unseen groups fall back down baseline hierarchy; missing ML bundle safely invokes L0. | **PASS** |
| **Gate 4** | Schema & Input Validation | `test_ac1_and_tc02_invalid_hour_bounds`, `test_ac5_feature_schema_columns` | Hour bounded to 0–23 (`ERR_VAL_01`); exact 11 candidate features enforced. | **PASS** |
| **Gate 5** | Evaluation Integrity | `test_evaluate_all_models_chronological_test_set` | All 6 tiers evaluated on exact 3,476 held-out records; metrics match verified values. | **PASS** |
| **Gate 6** | Audit & Observability | `test_ac9_and_tc13_logging_schema_and_uuid` | Valid RFC 4122 UUIDv4 correlation and 12-field JSONL schema verified. | **PASS** |

---

## 7. Documented Limitations & Unresolved Artifacts

1. **NFR-1 (Live External Weather API Benchmark):**
   - **Status:** **PARTIAL**
   - **Reason:** While production code hardcodes a strict 2.0-second socket timeout (`src/weather.py:TIMEOUT_SECONDS = 2.0`) and empirical local inference executes in under 20ms, live network calls to `api.open-meteo.com` cannot be initiated from within the sandboxed environment. Mocked responsive latency benchmarks pass within 3.0s, but live end-to-end network performance is marked **NOT VERIFIED**.

2. **Browser / UI Automation Testing:**
   - **Status:** **NOT VERIFIED**
   - **Reason:** The sandbox environment does not include a live browser harness (e.g., Playwright/Selenium) or graphical display server. Streamlit UI components and KPI renderers are verified via unit testing of underlying data structures, but automated browser clicks are not executed.

3. **Historical Sprint 3 Metrics Provenance:**
   - **Status:** **UNRESOLVED HISTORICAL ARTIFACT**
   - **Reason:** Historical reference values ($142.41, 88.58, 76.54, 69.31, 105.47, 42.18$) documented in commit `8cd0fb5` arose from an exploratory random split whose exact script and seed were not preserved. Production models strictly adhere to the chronological holdout split ($N=3,476$, L5 MAE=85.19), which is fully deterministic, verified, and locked.
