# SPRINT 5 CLOSURE REPORT
## Smart Bike Rental Demand Advisor (VELO Dashboard)

**Project:** Smart Bike Rental Demand Advisor (VELO Dashboard)  
**Branch:** `main` (Base Commit HEAD: `bcfa19b33368d2109379b8300caa5e1925adc95c`)  
**Institution:** GLA University, Greater Noida — Department of Computer Science & Engineering  
**Student Author:** Kushagra Pratap Singh (Roll No. 22515500052, Section NE [L2])  
**Supervisor:** Mr. Palash Singh Raghuwanshi | **Reviewer:** Mr. Gautam Mukherjee  
**Specification Authority:** SRS v1.5 (October 2026) — Immutable  

---

## 1. Sprint 5 Objective
Complete release readiness auditing, final UI/UX polish, reproducible Windows packaging verification, comprehensive academic and viva documentation, full end-to-end verification, and formal project release closure without modifying the approved scope, dataset, trained model bundle, or SRS v1.5 specifications.

---

## 2. Completed Work
- **UI/UX Polish & Statistical Accuracy (`app.py`):**
  - Removed misleading `±` formatting from `Historical Test MAE` on the Demand Predictor hero card (`85.2 bikes/hour`) and added an explicit disclaimer clarifying that MAE is an average historical error rather than a prediction interval or confidence guarantee.
  - Added defensive `try...except` fault isolation around `@st.cache_resource def get_cached_evaluation(_mgr)` and removed redundant top-level evaluation execution on startup.
  - Enhanced Model Performance page with 4 metric KPI cards (`MAE 85.19`, `RMSE 122.22`, `R² 0.6927`, `MAPE 38.84%`), dynamic 8-column benchmark table across L0–L5, dynamic L5 MDI feature importance bar chart (`hr: 59.3%`, `atemp: 10.3%`, `temp: 8.6%`), and dynamic Peak-Hour Operational Breakdown table populated directly from `compute_peak_hour_performance`.
  - Added collapsible `🎓 Academic Demonstration Guide & Page Navigation (Sprint 5)` expander on Overview.
- **Packaging & Reproducibility (`requirements.txt`, `README.md`):**
  - Explicitly declared direct dependency `scipy>=1.10.0` alongside `pandas`, `numpy`, `scikit-learn`, `streamlit`, `matplotlib`, and `joblib`.
  - Verified zero hardcoded machine-specific paths across `app.py` and `src/*.py`, automatic `logs/` creation by `ExecutionLogger`, and documented clean Windows setup/dataset acquisition steps.
- **Academic, Demonstration & Closure Documentation:**
  - Updated `README.md` with authoritative chronological metrics and Sprint 5 release instructions.
  - Authored `reports/FINAL_PROJECT_REPORT.md` (25-section technical report), `reports/FINAL_VIVA_PREPARATION.md` (27 core Q&As + challenging examiner defenses), and updated `reports/SPRINT5_DEMO_GUIDE.md` (aligned to actual UI labels).
  - Updated `SPRINT5_PHASE1_REPORT.md` and `SPRINT5_PHASE2_REPORT.md`, and authored `SPRINT5_CLOSURE.md` and `PROJECT_FINAL_COMPLETION_REPORT.md`.

---

## 3. Phase-Wise Completion Status

| Sprint 5 Phase | Focus Area | Status | Notes |
|---|---|:---:|---|
| **Phase 1** | Release Readiness & Walkthrough Audit | **PASS** | 5-page walkthrough verified; Streamlit startup exit code investigated; 204 tests passing. |
| **Phase 2** | Final UI/UX Polish & Visual Ergonomics | **PASS** | Model Performance metrics/charts integrated; `±` MAE wording corrected; dynamic peak table fixed. |
| **Phase 3** | Packaging & Reproducibility | **PASS** | `requirements.txt`, `.gitignore`, relative paths, auto-logging dir, and setup guide verified. |
| **Phase 4** | Final Technical & Academic Documentation | **PASS** | `README.md`, `FINAL_PROJECT_REPORT.md`, `FINAL_VIVA_PREPARATION.md`, and `SPRINT5_DEMO_GUIDE.md` completed. |
| **Phase 5** | End-to-End Verification & Traceability | **PASS (with disclosed limits)** | 204/204 tests, `compileall`, `git diff --check`, Streamlit HTTP 200 health verified; NFR-1 live API & GUI browser remain disclosed limits. |

---

## 4. UI/UX Changes Summary
- **Overview:** Added collapsible Sprint 5 Academic Demonstration expander; clarified SRS v1.5 MAE disclaimer.
- **Demand Predictor:** Corrected `Historical Test MAE: 85.2 bikes/hour` (removed `±`) + explicit explanation text; preserved stale banner, `Clear Prediction`, Manual Weather Override, and Request ID correlation.
- **Model Performance:** 4 KPI cards, live-computed 8-column L0–L5 benchmark table, MDI feature importance bar chart (`hr` 59.3%, `atemp` 10.3%, `temp` 8.6%), residual diagnostics, live-computed Peak-Hour Operational Breakdown (`N=291, 297, 235, 861`), and Release Gate 10 & 11 checklist.

---

## 5. Packaging and Reproducibility Work
- Verified `requirements.txt`: `pandas>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `scikit-learn>=1.3.0`, `streamlit>=1.30.0`, `matplotlib>=3.7.0`, `joblib>=1.3.0`.
- Verified `.gitignore` excludes `dataset/hour.csv`, `models/`, `logs/`, `.venv/`, and `.env`.
- Confirmed zero hardcoded absolute paths (`C:\Users\...`) in Python source files.
- Confirmed `ExecutionLogger` creates `logs/` dynamically (`os.makedirs(log_dir, exist_ok=True)`).
- Documented exact UCI Dataset #275 download placement (`dataset/hour.csv`) and automatic `models/model_bundle.joblib` regeneration in `README.md`. *(Fresh separate VM installation was not executed and is not claimed.)*

---

## 6. Documentation Deliverables
1. [README.md](README.md) — Updated master guide covering overview, setup, authoritative metrics, testing, and limitations.
2. [reports/FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md) — 25-section formal academic technical report.
3. [reports/FINAL_VIVA_PREPARATION.md](reports/FINAL_VIVA_PREPARATION.md) — 27 foundational viva Q&As + challenging examiner defenses.
4. [reports/SPRINT5_DEMO_GUIDE.md](reports/SPRINT5_DEMO_GUIDE.md) — 5–10 minute live presentation guide synchronized with `app.py`.
5. [SPRINT5_PHASE1_REPORT.md](SPRINT5_PHASE1_REPORT.md) & [SPRINT5_PHASE2_REPORT.md](SPRINT5_PHASE2_REPORT.md) — Sprint 5 audit reports.
6. [SPRINT5_CLOSURE.md](SPRINT5_CLOSURE.md) & [PROJECT_FINAL_COMPLETION_REPORT.md](PROJECT_FINAL_COMPLETION_REPORT.md) — Final closure deliverables.

---

## 7. Test Results (After Final Edits)
Executed `python -m unittest discover -s tests -v`:
- **`tests/test_sprint1.py`:** 33 tests — 33 passed, 0 failed, 0 errors, 0 skipped.
- **`tests/test_sprint2.py`:** 45 tests — 45 passed, 0 failed, 0 errors, 0 skipped.
- **`tests/test_sprint3.py`:** 76 tests — 76 passed, 0 failed, 0 errors, 0 skipped.
- **`tests/test_sprint4.py`:** 25 tests — 25 passed, 0 failed, 0 errors, 0 skipped.
- **`tests/test_sprint4_phase3_phase4.py`:** 25 tests — 25 passed, 0 failed, 0 errors, 0 skipped.
- **Total:** **204 / 204 passing** in `20.021s` (`0` failed, `0` errors, `0` skipped).

---

## 8. Compilation Results
Executed `python -m compileall -q src tests app.py`:
- **Exit Code:** `0` (all Python modules across `src/`, `tests/`, and `app.py` compiled without syntax errors).
- **`git diff --check`:** Passed with zero whitespace errors.

---

## 9. Application Startup Results
Headless launch verification (`streamlit run app.py --server.headless=true --server.port=8511` outside sandbox credential restriction):
- **Health Endpoint (`/_stcore/health`):** `HTTP 200 OK`.
- **Stdout:** Printed `Local URL: http://localhost:8511` cleanly.
- **Stderr:** `Uvicorn server started on :::8511` with zero Python tracebacks.
- **Process Termination:** Returned exit code `1` strictly when the test harness invoked Windows `TerminateProcess` via `proc.terminate()`.

---

## 10. Dataset and Model Integrity
- **`dataset/hour.csv` SHA-256:** `E03DE4EE4EF4DC376AC6E04BF829673C6269E8EBA5C60FA121640FA2F829504F` (**MATCH**)
- **`models/model_bundle.joblib` SHA-256:** `17CF18C443695D0AAE5C4DDF660AE654709357F0EFB129CA9FBD6273FFE343FE` (**MATCH**)
- Submitted **Synopsis**, **Problem Statement**, and **SRS v1.5** remain unmodified.

---

## 11. SRS Traceability Summary
Per [`reports/SPRINT4_TRACEABILITY.md`](reports/SPRINT4_TRACEABILITY.md):
- **FR-1.1 through FR-3.8 (17 requirements):** 17/17 **PASS**.
- **NFR-2 through NFR-7:** 6/6 **PASS**.
- **NFR-1 (Live Open-Meteo API Latency):** **PARTIAL** (2.0s timeout & local/mocked latencies <35ms verified; live external API network calls not benchmarked in sandbox).
- **AC-1 through AC-12 (12 criteria):** 12/12 **PASS**.
- **TC-01 through TC-13 (13 cases):** 13/13 **PASS**.
- **Release Gates 1–6:** 6/6 **PASS**.

---

## 12. Known Limitations
1. Historical 2011–2012 dataset scope (`+76.97` bikes/hr mean test residual due to 2012 ridership growth and D6 `yr` exclusion); present-day accuracy unverified.
2. Aggregate municipal hourly counts only (no station inventory or GPS routing).
3. Open-Meteo forecasts limited to ~7 days; past dates require manual inputs or L0 baseline.
4. Deterministic point estimates with historical MAE reference (no calibrated confidence intervals).

---

## 13. Unverified Checks (Honestly Disclosed)
- **Graphical Browser Automation:** `NOT VERIFIED` — No GUI browser binary available in the execution sandbox.
- **NFR-1 Live Network API Latency Benchmark:** `PARTIAL / NOT VERIFIED` — Live Open-Meteo calls blocked/not benchmarked inside sandboxed network; code-level `2.0s` timeout and mocked latency verified.
- **Clean Fresh-Machine `pip install` Test:** `NOT VERIFIED` — Verified `requirements.txt` against existing environment without altering virtual environment or running an isolated external machine build.

---

## 14. Final Acceptance Status
- **Sprint 5 Phase 1 (Release Audit):** **PASS**
- **Sprint 5 Phase 2 (UI/UX Polish):** **PASS**
- **Sprint 5 Closure & Overall Release Readiness:** **APPROVED (PASS WITH DISCLOSED EXTERNAL ENVIRONMENT LIMITATIONS)**

---

## 15. Final Project Execution Instructions
```powershell
cd C:\Users\HP\OneDrive\Desktop\Smart_Bike_Rental_Demand_Advisor
python -m unittest discover -s tests -v
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.
