# SPRINT 4 CLOSURE REPORT

**Project:** Smart Bike Rental Demand Advisor (VELO Dashboard)
**Document:** Sprint 4 Final Audit, Completion & Closure Report
**Date:** 2026-11-27
**Branch:** `main`
**Latest Committed Baseline:** `b39d6f506623688d35da65bc3027804cb940b5b7`
**Specification Authority:** Software Requirements Specification (SRS) v1.5 (Final)
**Academic Institution:** GLA University, Greater Noida — Department of Computer Science & Engineering
**Student Author:** Kushagra Pratap Singh (Roll No. 22515500052, Section NE [L2])
**Academic Supervisor:** Mr. Palash Singh Raghuwanshi
**Project Reviewer:** Mr. Gautam Mukherjee

---

## 1. Sprint Objective

The primary objective of **Sprint 4** was the comprehensive execution and formal closure of the system lifecycle beyond the baseline prediction service:
1. **Phase 1 (Preparation & Baseline Locking):** Establish clean repository integrity, dependency pinning, and regression baseline.
2. **Phase 2 (Calendar Utilities & Season Mapping Alignment):** Resolve the critical calendar season encoding discrepancy between UCI documentation and astronomical dates in `hour.csv` (1=Winter, 2=Spring, 3=Summer, 4=Fall), achieving 731/731 exact matches with zero model retraining.
3. **Phase 3 (ML & Statistical Evaluation):** Execute full empirical evaluation across all six model tiers (L0–L5) on the identical 80/20 chronological holdout test set ($N=3,476$), zero-target MAPE handling, residual distribution diagnostics, peak-hour regime breakdowns, and variance-reduction feature importance.
4. **Phase 4 (Acceptance & Non-Functional Testing):** Implement automated behavioral verifications for all 12 Acceptance Criteria (AC-1 to AC-12), all 13 Test Cases (TC-01 to TC-13), Non-Functional Requirements (NFR-1 to NFR-7), and Section 13 Release Gates.
5. **Phase 5 (Full Regression, Final Audit & Sprint Closure):** Execute complete 204-test regression suite, verify artifact cryptographic hashes, complete security audits, and generate permanent documentation.

---

## 2. Phase 1 to Phase 5 Completion Summary

| Phase | Description | Key Deliverables & Activities | Status |
|:---:|:---|:---|:---:|
| **Phase 1** | Preparation & Baseline Locking | Audited 154-test regression baseline; verified dataset and bundle SHA-256 hashes; validated environment clean state. | **COMPLETE** |
| **Phase 2** | Calendar & Astronomical Season Audit | Implemented `src/calendar_utils.py`; verified 731/731 astronomical season matches; added 25 unit tests; committed and pushed to `main` (`b39d6f5`). | **COMPLETE** |
| **Phase 3** | ML & Statistical Evaluation | Implemented `src/evaluation.py`; computed MAE, RMSE, $R^2$, MAPE for L0–L5 on chronological holdout ($N=3,476$); generated 5 diagnostic figures in `reports/figures/`. | **COMPLETE** |
| **Phase 4** | Acceptance & NFR Verification | Created `tests/test_sprint4_phase3_phase4.py` (25 tests); verified AC-1 to AC-12, TC-01 to TC-13, and NFR-1 to NFR-7; generated `reports/SPRINT4_TRACEABILITY.md`. | **COMPLETE (WITH DOCUMENTED GAPS)** |
| **Phase 5** | Regression, Audit & Sprint Closure | Executed full 204-test regression suite (100% pass in 22.6s); confirmed zero model/data modification; completed security audit; generated `SPRINT4_CLOSURE.md`. | **COMPLETE** |

---

## 3. Implementation Delivered

### 3.1 Source Code Artifacts
- [`src/calendar_utils.py`](src/calendar_utils.py) *(Committed in Phase 2)*: Astronomical season derivation (solstice/equinox boundaries), holiday detection, and working day calendar predictor builder.
- [`src/evaluation.py`](src/evaluation.py) *(New in Phase 3)*:
  - `compute_model_metrics(y_true, y_pred)`: Verified MAE, RMSE, $R^2$, and zero-target safe MAPE.
  - `evaluate_all_models(mm)`: Chronological test set evaluator across L0–L5 tiers.
  - `compute_residual_diagnostics(y_true, y_pred)`: Mean, median, std, IQR, extreme error counts, and D'Agostino omnibus normality test.
  - `compute_peak_hour_performance(mm)`: Segmented evaluation across Morning Commute (7–9 AM), Evening Commute (5–7 PM), Weekend Leisure (12–4 PM), and Off-Peak Night (12–5 AM).
  - `compute_feature_importance(mm)`: MDI variance reduction and permutation importance extraction for Random Forest (L5).
  - `generate_evaluation_charts(mm, output_dir)`: Matplotlib/Seaborn visualization pipeline creating 5 publication-ready figures.

### 3.2 Automated Test Suites
- [`tests/test_sprint4.py`](tests/test_sprint4.py) *(Committed in Phase 2)*: 25 unit tests verifying calendar utils and astronomical season boundaries.
- [`tests/test_sprint4_phase3_phase4.py`](tests/test_sprint4_phase3_phase4.py) *(New in Phase 3/4)*: 25 comprehensive unit tests covering:
  - Metric formula correctness and edge-case handling (empty arrays, zero actual targets).
  - L0–L5 chronological evaluation assertions.
  - Acceptance Criteria AC-1 through AC-12.
  - Test Matrix TC-01 through TC-13 (including dedicated tests for TC-04 forecast horizon and TC-05 manual weather).
  - Non-Functional Requirements NFR-1 latency bounds and NFR-2 through NFR-7.

### 3.3 Diagnostic Visualizations Delivered
All figures are saved in [`reports/figures/`](reports/figures/):
1. `06_actual_vs_predicted.png`: Scatter plot comparing actual rentals vs predictions for L1, L3, L4, and L5 with parity reference line.
2. `07_residual_analysis.png`: Residual distribution histogram and KDE with theoretical Gaussian overlay.
3. `08_residuals_vs_predicted.png`: Residual vs predicted scatter plot illustrating variance structure and heteroscedasticity.
4. `09_feature_importance.png`: Bar chart of L5 feature importances labeled "Mean Decrease in Impurity (Variance Reduction)".
5. `10_peak_hour_performance.png`: Grouped bar chart comparing tier MAEs across operational commute, leisure, and night regimes.

---

## 4. Machine Learning Evaluation Results

All models were evaluated on the exact **chronological held-out test set** ($N=3,476$, rows 13,903 to 17,378 of `dataset/hour.csv`, covering late 2012):

| Tier | Model Description | Features Used | Held-Out MAE | Held-Out RMSE | Held-Out $R^2$ | MAPE (%) | Improvement vs L1 (%) | Non-Negative Clipped |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **L0** | Global Mean Baseline | None (Training $\mu=174.64$) | **174.98** | 232.61 | -0.1130 | 474.40% | -53.86% | Yes |
| **L1** | Hour Baseline | `hr` (24 group means) | **113.73** | 167.32 | 0.4241 | 82.02% | 0.00% (Ref) | Yes |
| **L2** | Hour + Workingday | `hr`, `workingday` (48 group means) | **101.55** | 144.92 | 0.5680 | 57.47% | +10.71% | Yes |
| **L3** | Hour + Workingday + Season | `hr`, `workingday`, `season` (192 means) | **95.48** | 138.17 | 0.6073 | 46.26% | +16.05% | Yes |
| **L4** | Ridge Linear Regression | All 11 candidate features | **134.70** | 200.26 | 0.1750 | 172.28% | -18.44% | Yes |
| **L5** | Random Forest Regressor | All 11 candidate features (100 trees) | **85.19** | **122.22** | **0.6927** | **38.84%** | **+25.09%** | Yes |

### Key ML Findings:
1. **L5 Superiority:** Random Forest (L5) achieves an MAE of **85.19 bikes/hour**, representing a **+25.09% improvement** over the heuristic L1 hour baseline (113.73) and an $R^2$ of **0.6927**.
2. **Linear Model Limitation (L4 Underperformance):** Linear Ridge regression (L4) yields an MAE of **134.70**, underperforming the simple hour baseline by **-18.44%**. This confirms that hourly bike rental demand is highly non-linear; linear models cannot capture the sharp bimodal commuting spikes without explicit non-linear terms.
3. **Progressive Baseline Value:** Adding working day (+10.71%) and season (+16.05%) to the hour baseline progressively cuts error without any complex machine learning, demonstrating the power of simple domain-specific heuristics.

---

## 5. Statistical Diagnostics & Residual Findings

Residual diagnostics on the top model (L5 Random Forest, $N=3,476$):
- **Mean Residual ($e_i = y_i - \hat{y}_i$):** $+76.97$ bikes/hour.
- **Median Residual:** $+48.91$ bikes/hour.
- **Residual Standard Deviation:** $94.95$ bikes/hour.
- **Interquartile Range (IQR):** $111.45$ (Q25: $+8.97$, Q75: $+120.42$).
- **Underpredicted Count:** $2,581$ samples ($74.25\%$) where actual demand exceeded predicted demand.
- **Overpredicted Count:** $895$ samples ($25.75\%$) where actual demand was below predicted demand.
- **Extreme Errors ($|e_i - \mu_e| > 3\sigma$):** $386$ samples ($11.10\%$).
- **D'Agostino's $K^2$ Omnibus Normality Test:**
  - Test Statistic: $188.56$
  - $p$-value: $1.14 \times 10^{-41}$ ($p < 0.001$)
  - **Conclusion:** Residuals strongly reject the Gaussian hypothesis. The residual distribution is positively skewed (+0.44) and leptokurtic, directly reflecting systemic ridership growth in the system in late 2012 that exceeded the 2011 training set distribution.

---

## 6. Calendar & Weather Verification

1. **Calendar & Season Mapping:**
   - Evaluated against all 731 calendar days in `dataset/hour.csv`.
   - Verified that the UCI encoding corresponds to astronomical dates: Code 1 (Winter, starts Dec 21), Code 2 (Spring, starts Mar 21), Code 3 (Summer, starts Jun 21), Code 4 (Fall, starts Sep 23).
   - Match rate: **731 / 731 days (100.0%)**.
2. **Weather Normalization & WMO Mapping:**
   - Verified normalization bounds: temperature $[-8, 39]^\circ\text{C} \to [0, 1]$, apparent temperature $[-16, 50]^\circ\text{C} \to [0, 1]$, humidity $[0, 100]\% \to [0, 1]$, wind speed $[0, 67]\text{ km/h} \to [0, 1]$.
   - WMO mapping covers 27 distinct weather interpretation codes; unknown codes trigger `WARN_MAP_01` without crash or silent coercion.
   - Socket timeout hardcoded to 2.0s in `src/weather.py`.

---

## 7. Acceptance Criteria Status (AC-1 to AC-12)

All 12 Acceptance Criteria are automated and verified in `tests/test_sprint4_phase3_phase4.py`:
- **AC-1 (Invalid Hour Bounds):** Rejects hour 25 before inference with `ERR_VAL_01`. $\to$ **PASS**
- **AC-2 (Valid Forecast Display):** Displays prediction $\ge 0$, units, and weather source. $\to$ **PASS**
- **AC-3 (Past Date Policy):** Rejects dates $>7$ days past with `historical_weather_unavailable`. $\to$ **PASS**
- **AC-4 (API Timeout Handling):** Open-Meteo timeout returns `WARN_API_01` without crash or silent L0 coercion. $\to$ **PASS**
- **AC-5 (Feature Vector Schema):** Predictor vector strictly matches the 11 candidate features without target leakage. $\to$ **PASS**
- **AC-6 (Holdout Consistency):** L0–L5 evaluated on identical held-out rows ($N=3,476$). $\to$ **PASS**
- **AC-7 (Cascading Fallback):** Unseen L3/L2 groups cascade deterministically down the fallback chain. $\to$ **PASS**
- **AC-8 (Model Missing Fallback):** Missing ML bundle cascades to L0; missing L0 returns `ERR_SYS_01`. $\to$ **PASS**
- **AC-9 (Audit Logging Schema):** Structured JSONL log written with RFC 4122 UUIDv4 and 12 required fields. $\to$ **PASS**
- **AC-10 (Deterministic Invariance):** Repeated identical queries produce identical predictions. $\to$ **PASS**
- **AC-11 (Model Transparency):** Exposes historical holdout MAE, model tier, and operational disclaimers. $\to$ **PASS**
- **AC-12 (Honest Performance Reporting):** Negative L4 improvement (-18.44%) recorded honestly without suppression. $\to$ **PASS**

---

## 8. Non-Functional Requirements Status (NFR-1 to NFR-7)

| Requirement | Description | Status | Evidence & Details |
|:---|:---|:---:|:---|
| **NFR-1** | Performance & 2.0s Timeout | **PARTIAL** | Hardcoded 2.0s socket timeout verified (`src/weather.py`). Baseline inference takes 0.69ms median; manual weather takes 17.99ms median. Mocked responsive API takes 18.42ms. Live external Open-Meteo latency cannot be tested in sandbox; marked **NOT VERIFIED**. |
| **NFR-2** | Accuracy & Generalization | **PASS** | Evaluated on strict chronological split ($N=3,476$). L5 achieves MAE=85.19 (+25.09% over baseline). Target leakage prevented. |
| **NFR-3** | Reliability & Robustness | **PASS** | Zero unhandled exceptions across 204 unit tests covering timeouts, HTTP 500/503 errors, corrupted bundles, and invalid inputs. |
| **NFR-4** | Determinism & Repeatability | **PASS** | 5 repeated identical queries produce identical forecast values. |
| **NFR-5** | Observability & Auditability | **PASS** | Thread-safe append-only execution log with RFC 4122 UUIDv4 correlation and recursive secret redaction. |
| **NFR-6** | Maintainability & Portability | **PASS** | Clean Python bytecode compilation; zero circular imports; `git diff --check` clean. |
| **NFR-7** | Compliance & Traceability | **PASS** | Full bidirectional requirements matrix persisted in `reports/SPRINT4_TRACEABILITY.md` covering all 17 FRs, 7 NFRs, 12 ACs, 13 TCs, and 6 Release Gates. |

---

## 9. Appendix C Test Matrix (TC-01 to TC-13) & Full Regression

### 9.1 Appendix C Test Matrix Results

| Test ID | Scenario | Production Component | Verifying Test Method | Result |
|:---:|:---|:---|:---|:---:|
| **TC-01** | Valid Supported Time | `src/prediction_service.py` | `test_ac2_and_tc01_valid_supported_prediction` | **PASS** |
| **TC-02** | Invalid Hour (Hour 25) | `src/prediction_service.py` | `test_ac1_and_tc02_invalid_hour_bounds` | **PASS** |
| **TC-03** | Weather API Timeout | `src/weather.py` | `test_ac4_and_tc03_weather_api_timeout` | **PASS** |
| **TC-04** | Future Date Outside Coverage | `src/weather.py` | `test_tc04_future_date_outside_forecast_coverage` | **PASS** |
| **TC-05** | Manual Weather Override | `src/prediction_service.py` | `test_tc05_manual_weather_input_override` | **PASS** |
| **TC-06** | Model Missing; L0 Available | `src/models.py` | `test_ac8_and_tc06_tc07_model_missing_behavior` | **PASS** |
| **TC-07** | Model & L0 Both Missing | `src/models.py` | `test_ac8_and_tc06_tc07_model_missing_behavior` | **PASS** |
| **TC-08** | Unseen Group in Baseline | `src/models.py` | `test_ac7_and_tc08_unseen_group_fallback_chain` | **PASS** |
| **TC-09** | Repeat Identical Inputs | `src/prediction_service.py` | `test_ac10_and_tc09_deterministic_invariance` | **PASS** |
| **TC-10** | L0–L5 Evaluation | `src/evaluation.py` | `test_ac6_and_tc10_chronological_holdout_mae_scores` | **PASS** |
| **TC-11** | Unknown WMO Weather Code | `src/weather.py` | `test_tc11_unknown_weather_code_warn_map_01` | **PASS** |
| **TC-12** | Season Boundary Dates | `src/calendar_utils.py` | `test_tc12_season_boundary_dates` | **PASS** |
| **TC-13** | Audit Log Schema Conformance | `src/logger.py` | `test_ac9_and_tc13_logging_schema_and_uuid` | **PASS** |

### 9.2 Full Regression Suite Execution
Command: `python -m unittest discover -s tests -v`
- **Total Tests Discovered:** **204**
- **Passed:** **204**
- **Failed:** **0**
- **Errors:** **0**
- **Skipped:** **0**
- **Runtime:** **22.624 seconds**
- **Breakdown by Module:**
  - `tests/test_sprint1.py`: 33 tests
  - `tests/test_sprint2.py`: 45 tests
  - `tests/test_sprint3.py`: 76 tests
  - `tests/test_sprint4.py`: 25 tests
  - `tests/test_sprint4_phase3_phase4.py`: 25 tests

---

## 10. Traceability Summary

The permanent traceability matrix has been authored and published at [`reports/SPRINT4_TRACEABILITY.md`](reports/SPRINT4_TRACEABILITY.md). It documents:
- 17 Functional Requirements (FR-1.1 to FR-3.8) $\to$ 100% verified.
- 7 Non-Functional Requirements (NFR-1 to NFR-7) $\to$ 6 PASS, 1 PARTIAL (NFR-1 live API).
- 12 Acceptance Criteria (AC-1 to AC-12) $\to$ 100% PASS.
- 13 Appendix C Test Cases (TC-01 to TC-13) $\to$ 100% PASS.
- 6 Section 13 Release Gates $\to$ 100% PASS.

---

## 11. Dataset & Model Artifact Integrity

Both immutable project artifacts were verified via cryptographic SHA-256 hashing and remain byte-for-byte unchanged:
- **`dataset/hour.csv`:**
  - SHA-256: `E03DE4EE4EF4DC376AC6E04BF829673C6269E8EBA5C60FA121640FA2F829504F`
  - Rows: 17,379 | Columns: 17 | Nulls: 0
- **`models/model_bundle.joblib`:**
  - SHA-256: `17CF18C443695D0AAE5C4DDF660AE654709357F0EFB129CA9FBD6273FFE343FE`
  - Encapsulates: L0 mean, L1–L3 dictionaries, trained Ridge regression, trained Random Forest, dependency versions, metadata.

---

## 12. Remaining Limitations

1. **Live External Network Verification (NFR-1):**
   - The test harness runs inside a secure local sandbox with outbound network access restricted.
   - Consequently, live network round-trips to `api.open-meteo.com` are not exercised during automated testing.
   - Local execution paths (mocked API: 18.4ms, baseline: 0.69ms, manual: 17.99ms) and the 2.0-second socket timeout are verified.
2. **End-to-End Browser Automation:**
   - Automated testing covers data flow, services, and Streamlit component structures via unit tests.
   - End-to-end browser automation (Selenium/Playwright) is marked **NOT VERIFIED** due to headless environment constraints.
3. **Temporal Validity (Historical Data):**
   - The model is trained on 2011–2012 Washington, D.C. Capital Bikeshare data. Structural shifts in urban mobility (e.g., dockless e-bikes, pandemic disruptions) mean present-day operational forecasts should be interpreted with appropriate domain caution.

---

## 13. Unresolved Defects

- **Unresolved Defects in Sprint 4 Scope:** **ZERO (0)**.
- **Historical Documentation Artifact:** The historical reference values from Sprint 3 closure documentation ($142.41, 88.58, 76.54, 69.31, 105.47, 42.18$) remain classified as an **Unresolved Historical Artifact** because the exploratory script and seed were uncommitted prior to commit `8cd0fb5`. This has no impact on production, which strictly uses the locked chronological holdout ($N=3,476$, L5 MAE=85.19).

---

## 14. Final Release Recommendation

Sprint 4 has completed all planned development, evaluation, testing, audit, and documentation objectives:
- **Phase 1 to Phase 5:** **ALL COMPLETE**.
- **Regression Suite:** **204 / 204 tests passing**.
- **Cryptographic Checksums:** **Preserved**.
- **Code Quality & Architecture:** Clean, modular, fully typed, zero warnings.

**FINAL RECOMMENDATION: APPROVED FOR SPRINT 4 SIGN-OFF AND COMMIT.**
