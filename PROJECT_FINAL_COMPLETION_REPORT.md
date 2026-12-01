# PROJECT FINAL COMPLETION REPORT (SPRINTS 1–5)
## Smart Bike Rental Demand Advisor (VELO Dashboard)

**Institution:** GLA University, Greater Noida — B.Tech CSE (AI/ML) Second-Year Project  
**Author:** Kushagra Pratap Singh (Roll No. 22515500052, Section NE [L2])  
**Supervisor:** Mr. Palash Singh Raghuwanshi | **Technical Reviewer:** Mr. Gautam Mukherjee  
**Specification Baseline:** SRS v1.5 (October 2026)  
**Repository:** `https://github.com/kushagrapratapsingh-30/smart-bike-rental-demand-advisor.git` (`main`, Base Commit `bcfa19b33368d2109379b8300caa5e1925adc95c`)  

---

## 1. Executive Overview Across All Five Sprints

| Sprint | Core Scope Delivered | Key Modules / Artifacts | Verification Outcome |
|:---:|---|---|---|
| **Sprint 1** *(Closed)* | Data sanitization (`hour.csv`, 17,379 rows), domain validation (`ERR_VAL_01/02`), L0 global baseline, exploratory statistical analysis & visualization. | `src/data_cleaning.py`, `src/validation.py`, `src/baseline.py`, `src/eda.py`, `src/visualization.py`, `SPRINT1_CLOSURE.md` | **CLOSED** (All Sprint 1 unit tests passing) |
| **Sprint 2** *(Closed)* | Chronological 80/20 split, multi-tier ladder (`L0–L5`), serialized bundle contract (`model_bundle.joblib`), Open-Meteo REST client, WMO mapping, initial VELO dashboard. | `src/models.py`, `src/weather.py`, `app.py`, `models/model_bundle.joblib`, `SPRINT2_CLOSURE.md` | **CLOSED** (All Sprint 1–2 tests passing) |
| **Sprint 3** *(Closed)* | Structured SRS Table 9.4 JSONL audit logger (`UUID v4`, secret redaction), prediction orchestrator, stateful UI lifecycle (stale warnings, clear button). | `src/logger.py`, `src/prediction_service.py`, `SPRINT3_CLOSURE.md` | **CLOSED** (154/154 tests passing at Sprint 3 closure) |
| **Sprint 4** *(Closed)* | Astronomical season utilities (731/731 days verified), full statistical evaluation suite (`MAE`, `RMSE`, `R²`, `MAPE`, residuals, MDI importance, peak regimes), AC/TC/NFR suite, traceability matrix. | `src/calendar_utils.py`, `src/evaluation.py`, `reports/figures/06–10`, `reports/SPRINT4_TRACEABILITY.md`, `SPRINT4_CLOSURE.md` | **CLOSED** (204/204 tests passing; NFR-1 live network & GUI browser noted as limits) |
| **Sprint 5** *(Current)* | Release readiness audit, UI/UX overhaul on Model Performance, `±` MAE terminology fix, packaging verification, comprehensive academic/viva documentation, final end-to-end verification. | `app.py`, `requirements.txt`, `README.md`, `reports/FINAL_PROJECT_REPORT.md`, `reports/FINAL_VIVA_PREPARATION.md`, `reports/SPRINT5_DEMO_GUIDE.md`, `SPRINT5_CLOSURE.md` | **PASS** (204/204 tests, `compileall`, Streamlit HTTP 200 health verified; external limits preserved transparently) |

---

## 2. Final Verified System Capabilities

1. **Leakage-Free Chronological Machine Learning Pipeline:**
   - Evaluates 6 tiers cleanly on `3,476` contiguous held-out late-2012 test hours without shuffling (`train: 13,903`, `test: 3,476`).
   - Excludes `casual`, `registered` (Constraint C-2 sum identity), `instant`, and `yr` (Design Decision D6).
   - **Authoritative Held-Out Metrics:**
     - **L0 (Global Mean):** MAE `174.98`, RMSE `232.61`, $R^2$ `-0.1130`, MAPE `474.40%`
     - **L1 (Hour Mean):** MAE `113.73`, RMSE `167.32`, $R^2$ `0.4241`, MAPE `82.02%`
     - **L2 (Hour + Workingday):** MAE `101.55`, RMSE `144.92`, $R^2$ `0.5680`, MAPE `57.47%` (`+10.71%` vs L1)
     - **L3 (Hour + Work + Season):** MAE `95.48`, RMSE `138.17`, $R^2$ `0.6073`, MAPE `46.26%` (`+16.05%` vs L1)
     - **L4 (Multiple Linear Regression):** MAE `134.70`, RMSE `200.26`, $R^2$ `0.1750`, MAPE `172.28%` (`-18.44%` vs L1 — honestly reported)
     - **L5 (Random Forest, 100 trees):** MAE **`85.19`**, RMSE **`122.22`**, $R^2$ **`0.6927`**, MAPE **`38.84%`** (**`+25.09%`** vs L1)
2. **Resilient Weather & Calendar Integration:**
   - Exact astronomical solstice/equinox season derivation matching `731/731` dataset calendar days.
   - Open-Meteo REST client (`2.0s` timeout), 27 WMO mappings (`WARN_MAP_01` for unknowns), Min-Max clipping `[0.0, 1.0]`, historical-date guard (`Constraint C-6`), and manual fallback mode.
3. **Production-Style Safety, Lifecycle & Auditability:**
   - Guarded execution button (`Predict Demand`), `Clear Prediction` reset, stale-input warning (`Prior Run`), `±`-free `Historical Test MAE` display with calibration disclaimer, and thread-safe 12-field Table 9.4 JSONL logging with UUIDv4 correlation and credential masking.

---

## 3. Verification & Integrity Summary

- **Automated Test Suite:** `python -m unittest discover -s tests -v` $\to$ **204 / 204 passing** (`test_sprint1.py`: 33, `test_sprint2.py`: 45, `test_sprint3.py`: 76, `test_sprint4.py`: 25, `test_sprint4_phase3_phase4.py`: 25), `0` failed, `0` errors, `0` skipped.
- **Compilation & Diff Check:** `python -m compileall -q src tests app.py` exited `0`; `git diff --check` clean.
- **Headless Server Startup:** `streamlit run app.py --server.headless=true --server.port=8511` started Uvicorn cleanly and returned `HTTP 200 OK` on `/_stcore/health`.
- **Immutable File Hashes:**
  - `dataset/hour.csv`: `E03DE4EE4EF4DC376AC6E04BF829673C6269E8EBA5C60FA121640FA2F829504F`
  - `models/model_bundle.joblib`: `17CF18C443695D0AAE5C4DDF660AE654709357F0EFB129CA9FBD6273FFE343FE`
- **Immutable Specification Alignment:** Submitted Synopsis, Problem Statement, and SRS v1.5 remain completely unmodified and verified in [`reports/SRS_V1_5_FINAL_COMPLIANCE_AUDIT.md`](reports/SRS_V1_5_FINAL_COMPLIANCE_AUDIT.md) across `17/17` mandatory FRs (`FR-2.6` optional unimplemented), `NFR-2`–`NFR-7` (`NFR-1` PARTIAL), `AC-1`–`AC-12`, and `TC-01`–`TC-13`.

---

## 4. Verification of Former Limitations & Remaining Boundaries

1. **Graphical Browser Verification (Remediated & Verified via Chrome CDP):** Executed real headless Google Chrome (`1440x1080`) across all 5 dashboard views, live prediction, `Clear Prediction` reset, KaTeX formula rendering, `.streamlit/config.toml` light-theme contrast fixes, mobile `390px` overflow check, and **0 console / 0 JS errors** (`playwright`/`selenium` absent, automated directly via CDP).
2. **NFR-1 Live External API Latency (`PARTIAL`):** Code-level `2.0s` timeout and <35ms local/mocked timings pass; live 5-request Open-Meteo probe returned `5/5` HTTP 200 (`avg = 656.04 ms`, `max = 1002.83 ms`), while continuous third-party SLA remains unverified/external.
3. **Clean Fresh-Machine Install (`PASS`):** Cloned `92173df` into isolated Python 3.14 `.venv`, installed `requirements.txt`, downloaded UCI Dataset #275 (`hour.csv`), verified auto-creation of `models/model_bundle.joblib`, passed `204/204` tests, confirmed `/_stcore/health` HTTP 200, and removed temp directory.
4. **Domain Boundaries (SRS Section 11):** Historical 2011–2012 scope only, city-wide aggregate count (no dock tracking), ~7-day live forecast limit, optional historical archive API (`FR-2.6`) unimplemented, and no calibrated prediction intervals.

---

## 5. Final Conclusion

All implementation, auditing, UI polishing, packaging checks, academic documentation, and verification requirements across Sprints 1 through 5 are complete. The **Smart Bike Rental Demand Advisor (VELO Dashboard)** is verified, reproducible from the repository root via `streamlit run app.py`, and ready for academic viva evaluation.
