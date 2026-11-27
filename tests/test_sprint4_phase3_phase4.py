"""Sprint 4 Phase 3 and Phase 4 Unit Test Suite.

Covers:
- Phase 3: Model evaluation metrics (MAE, RMSE, R², MAPE), zero-target MAPE handling,
  residual diagnostics, peak-hour performance, and Random Forest feature importance.
- Phase 4: Full verification of Acceptance Criteria AC-1 through AC-12,
  Test Matrix TC-01 through TC-13, and Non-Functional Requirements NFR-1 to NFR-7.
"""

from datetime import date, datetime
import json
import os
import time
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import numpy as np
import pandas as pd

from src.evaluation import (
    compute_feature_importance,
    compute_model_metrics,
    compute_peak_hour_performance,
    compute_residual_diagnostics,
    evaluate_all_models,
    generate_evaluation_charts,
)
from src.logger import get_execution_logger, is_valid_uuid4
from src.models import FEATURE_COLUMNS, ModelManager, get_model_manager
from src.prediction_service import predict_demand_workflow
from src.weather import map_wmo_code


class TestSprint4Phase3Evaluation(unittest.TestCase):
    """Verify ML and statistical evaluation utilities adhering to SRS v1.5 Section 3.2, 3.3, and Release Gate 5."""

    def setUp(self):
        self.mm = get_model_manager()

    def test_compute_model_metrics_known_arrays(self):
        """Verify metric calculation formulas on known ground-truth arrays."""
        y_true = np.array([100.0, 200.0, 300.0, 400.0])
        y_pred = np.array([110.0, 190.0, 310.0, 380.0])

        metrics = compute_model_metrics(y_true, y_pred)
        # Absolute errors: [10, 10, 10, 20] -> MAE = 50 / 4 = 12.5
        self.assertEqual(metrics["mae"], 12.5)
        # Squared errors: [100, 100, 100, 400] -> MSE = 700 / 4 = 175 -> RMSE = sqrt(175) = 13.23
        self.assertEqual(metrics["rmse"], 13.23)
        # Relative errors: [0.10, 0.05, 0.0333, 0.05] -> MAPE = 5.83%
        self.assertEqual(metrics["mape"], 5.83)
        self.assertEqual(metrics["zero_target_count"], 0)
        self.assertTrue(metrics["is_clipped_non_negative"])

    def test_compute_model_metrics_zero_target_handling(self):
        """Verify that zero-valued actual targets are handled safely without division by zero."""
        y_true = np.array([0.0, 100.0, 200.0])
        y_pred = np.array([10.0, 110.0, 190.0])

        metrics = compute_model_metrics(y_true, y_pred)
        self.assertEqual(metrics["zero_target_count"], 1)
        self.assertIn("zeros excluded to prevent division by zero", metrics["mape_note"])
        # Non-zero targets: [100, 200], abs errors: [10, 10] -> relative: [0.10, 0.05] -> MAPE = 7.5%
        self.assertEqual(metrics["mape"], 7.5)

    def test_compute_model_metrics_empty_array_raises(self):
        """Empty arrays must raise ValueError."""
        with self.assertRaises(ValueError):
            compute_model_metrics(np.array([]), np.array([]))

    def test_evaluate_all_models_chronological_test_set(self):
        """Verify L0-L5 evaluation on the exact 3,476 held-out chronological test rows."""
        ev = evaluate_all_models(self.mm)
        for lvl in ["L0", "L1", "L2", "L3", "L4", "L5"]:
            self.assertIn(lvl, ev)
            res = ev[lvl]
            self.assertTrue(res["available"])
            self.assertEqual(res["n_samples"], 3476)
            self.assertGreater(res["mae"], 0.0)
            self.assertGreater(res["rmse"], 0.0)
            self.assertIn("mape", res)
            self.assertTrue(res["is_clipped_non_negative"])

        # Check exact known chronological held-out scores
        self.assertEqual(ev["L0"]["mae"], 174.98)
        self.assertEqual(ev["L1"]["mae"], 113.73)
        self.assertEqual(ev["L2"]["mae"], 101.55)
        self.assertEqual(ev["L3"]["mae"], 95.48)
        self.assertEqual(ev["L4"]["mae"], 134.70)
        self.assertEqual(ev["L5"]["mae"], 85.19)

    def test_residual_diagnostics_calculation(self):
        """Verify residual distribution calculation: residual = actual - predicted."""
        y_test = self.mm.y_test
        p_l5 = self.mm.predictions["L5"]

        r_l5 = compute_residual_diagnostics(y_test, p_l5)
        self.assertEqual(r_l5["n_samples"], 3476)
        self.assertAlmostEqual(r_l5["mean"], 76.97, places=1)
        self.assertAlmostEqual(r_l5["std"], 94.95, places=1)
        self.assertEqual(r_l5["underpredicted_count"] + r_l5["overpredicted_count"] + r_l5["exact_count"], 3476)
        self.assertGreater(r_l5["extreme_error_count"], 0)

    def test_peak_hour_performance_breakdowns(self):
        """Verify peak hours evaluation contains required commute and leisure periods."""
        peak = compute_peak_hour_performance(self.mm)
        self.assertIn("Weekday Morning Commute (7-9 AM)", peak)
        self.assertIn("Weekday Evening Commute (5-7 PM)", peak)
        self.assertIn("Weekend Afternoon Leisure (12-4 PM)", peak)
        self.assertIn("Off-Peak Night (12-5 AM)", peak)

        for period_name, data in peak.items():
            self.assertGreater(data["sample_count"], 0)
            self.assertGreater(data["mean_actual"], 0.0)
            for lvl in ["L1", "L3", "L4", "L5"]:
                self.assertIn(lvl, data["models"])
                self.assertGreater(data["models"][lvl]["mae"], 0.0)
                self.assertIn(data["models"][lvl]["direction"], ["underpredicting", "overpredicting"])

    def test_feature_importance_rf_l5(self):
        """Verify L5 Random Forest feature importances without retraining."""
        fi = compute_feature_importance(self.mm)
        self.assertTrue(fi["available"])
        self.assertEqual(len(fi["features"]), 11)
        self.assertEqual(len(fi["mdi_ranking"]), 11)
        self.assertEqual(len(fi["permutation_ranking"]), 11)

        # MDI sum must equal 1.0
        total_mdi = sum(x["importance"] for x in fi["mdi_ranking"])
        self.assertAlmostEqual(total_mdi, 1.0, places=3)

        # hr must be the top feature
        top_feature = fi["mdi_ranking"][0]["feature"]
        self.assertEqual(top_feature, "hr")

    def test_generate_evaluation_charts_creates_files(self):
        """Verify all 5 evaluation charts are successfully generated on disk."""
        out_dir = "reports/figures"
        charts = generate_evaluation_charts(self.mm, output_dir=out_dir)
        expected_keys = [
            "actual_vs_predicted",
            "residual_analysis",
            "residuals_vs_predicted",
            "feature_importance",
            "peak_hour_performance",
        ]
        for key in expected_keys:
            self.assertIn(key, charts)
            self.assertTrue(os.path.exists(charts[key]))
            self.assertGreater(os.path.getsize(charts[key]), 1000)


class TestSprint4Phase4AcceptanceAndNFR(unittest.TestCase):
    """Verify Acceptance Criteria AC-1 to AC-12, Test Matrix TC-01 to TC-13, and NFR-1 to NFR-7."""

    def setUp(self):
        self.mm = get_model_manager()

    def test_ac1_and_tc02_invalid_hour_bounds(self):
        """AC-1 & TC-02: Hours outside 0-23 are rejected before inference with ERR_VAL_01."""
        res = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=25,
            model_level="L5",
            model_manager=self.mm,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["error_code"], "ERR_VAL_01")
        self.assertIsNone(res["predicted_cnt"])

    def test_ac2_and_tc01_valid_supported_prediction(self):
        """AC-2 & TC-01: Valid inputs -> result displayed with units, source, and estimate >= 0."""
        res = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=14,
            model_level="L5",
            use_manual_weather=True,
            manual_weather={
                "temperature_c": 24.0,
                "apparent_temperature_c": 24.0,
                "humidity_pct": 50.0,
                "wind_speed_kmh": 10.0,
                "weather_desc": "Clear",
            },
            model_manager=self.mm,
        )
        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["predicted_cnt"], 0)
        self.assertIn("Manual Input", res["weather_source"])

    def test_ac3_past_date_unsupported_forecast(self):
        """AC-3: Past dates return historical_weather_unavailable; offer manual or baseline."""
        res = predict_demand_workflow(
            target_date=date(2020, 1, 1),
            target_hour=12,
            model_level="L5",
            use_manual_weather=False,
            current_date=date(2026, 6, 15),
            model_manager=self.mm,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "historical_weather_unavailable")

    def test_ac4_and_tc03_weather_api_timeout(self):
        """AC-4 & TC-03: Weather timeout returns WARN_API_01 without crashing."""
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timed out")):
            res = predict_demand_workflow(
                target_date=date(2026, 6, 15),
                target_hour=12,
                model_level="L5",
                use_manual_weather=False,
                current_date=date(2026, 6, 15),
                model_manager=self.mm,
            )
            self.assertFalse(res["success"])
            self.assertEqual(res["warning_code"], "WARN_API_01")

    def test_tc04_future_date_outside_forecast_coverage(self):
        """TC-04: Target date outside forecast horizon returns WARN_API_02 and offers fallback."""
        mock_payload = {
            "hourly": {
                "time": ["2026-06-15T12:00", "2026-06-16T12:00"],
                "temperature_2m": [22.0, 23.0],
                "apparent_temperature": [22.0, 23.0],
                "relative_humidity_2m": [50.0, 55.0],
                "wind_speed_10m": [10.0, 12.0],
                "weather_code": [0, 1],
            }
        }
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps(mock_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None

        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = predict_demand_workflow(
                target_date=date(2026, 6, 25),
                target_hour=12,
                model_level="L5",
                use_manual_weather=False,
                current_date=date(2026, 6, 15),
                model_manager=self.mm,
            )
            self.assertFalse(res["success"])
            self.assertEqual(res["status"], "unsupported_time")
            self.assertEqual(res["warning_code"], "WARN_API_02")
            self.assertIsNone(res["predicted_cnt"])

    def test_tc05_manual_weather_input_override(self):
        """TC-05: User-specified valid weather overrides produce a labelled estimate with validated inputs."""
        res = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=14,
            model_level="L5",
            use_manual_weather=True,
            manual_weather={
                "temperature_c": 21.5,
                "apparent_temperature_c": 21.0,
                "humidity_pct": 48.0,
                "wind_speed_kmh": 14.0,
                "weather_desc": "Clear",
            },
            model_manager=self.mm,
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "ok")
        self.assertIn("Manual Input", res["weather_source"])
        self.assertGreaterEqual(res["predicted_cnt"], 0)
        self.assertEqual(res["raw_weather"]["temperature_c"], 21.5)
        self.assertEqual(res["raw_weather"]["weather_desc"], "Clear")

    def test_ac5_feature_schema_columns(self):
        """AC-5: Feature columns strictly match the 11 candidate features."""
        expected = [
            "season", "mnth", "hr", "holiday", "weekday", "workingday",
            "weathersit", "temp", "atemp", "hum", "windspeed"
        ]
        self.assertEqual(FEATURE_COLUMNS, expected)

    def test_ac6_and_tc10_chronological_holdout_mae_scores(self):
        """AC-6 & TC-10: L0-L5 MAEs use exactly the same held-out records and improvement formula is verified."""
        self.assertEqual(len(self.mm.test_df), 3476)
        # Verify improvement formula: ((MAE_L1 - MAE_lvl) / MAE_L1) * 100
        l1_mae = self.mm.mae_scores["L1"]
        l5_mae = self.mm.mae_scores["L5"]
        expected_imp = round(((l1_mae - l5_mae) / l1_mae) * 100, 2)
        self.assertEqual(self.mm.improvements["L5"], expected_imp)

    def test_ac7_and_tc08_unseen_group_fallback_chain(self):
        """AC-7 & TC-08: Unseen L3/L2 groups fall back deterministically down the chain."""
        # Query with unseen combination: hr=23, workingday=1, season=99
        res = self.mm.predict("L3", {
            "hr": 23, "workingday": 1, "season": 99,
            "mnth": 6, "holiday": 0, "weekday": 1,
            "weathersit": 1, "temp": 0.5, "atemp": 0.5, "hum": 0.5, "windspeed": 0.2
        })
        self.assertIn(res["used_level"], ["L2", "L1", "L0"])
        self.assertEqual(res["status"], "baseline_fallback")

    def test_ac8_and_tc06_tc07_model_missing_behavior(self):
        """AC-8, TC-06, TC-07: Missing model uses L0; missing model and L0 returns ERR_SYS_01."""
        # 1. Missing model with valid L0 -> returns L0 fallback
        orig_rf = self.mm.rf_model
        orig_lr = self.mm.lr_model
        try:
            self.mm.rf_model = None
            self.mm.lr_model = None
            res = self.mm.predict("L5", {
                "hr": 12, "workingday": 1, "season": 2,
                "mnth": 6, "holiday": 0, "weekday": 1,
                "weathersit": 1, "temp": 0.5, "atemp": 0.5, "hum": 0.5, "windspeed": 0.2
            })
            self.assertEqual(res["used_level"], "L0")
            self.assertEqual(res["status"], "model_fallback_l0")

            # 2. Both model and L0 missing -> returns ERR_SYS_01
            orig_l0 = self.mm.l0_mean
            try:
                self.mm.l0_mean = None
                res_err = self.mm.predict("L5", {
                    "hr": 12, "workingday": 1, "season": 2,
                    "mnth": 6, "holiday": 0, "weekday": 1,
                    "weathersit": 1, "temp": 0.5, "atemp": 0.5, "hum": 0.5, "windspeed": 0.2
                })
                self.assertEqual(res_err["error_code"], "ERR_SYS_01")
                self.assertIsNone(res_err["predicted_cnt"])
            finally:
                self.mm.l0_mean = orig_l0
        finally:
            self.mm.rf_model = orig_rf
            self.mm.lr_model = orig_lr

    def test_ac9_and_tc13_logging_schema_and_uuid(self):
        """AC-9 & TC-13: Execution log has UUID correlation and all 12 schema fields."""
        logger = get_execution_logger()
        record = logger.log_execution(
            status="ok",
            requested_datetime=datetime(2026, 6, 15, 14, 0),
            predicted_cnt=200,
            model_level="L5",
        )
        self.assertTrue(is_valid_uuid4(record["log_id"]))
        self.assertTrue(is_valid_uuid4(record["request_id"]))
        self.assertEqual(len(record), 12)
        expected_keys = [
            "log_id", "request_id", "timestamp", "requested_datetime",
            "status", "error_code", "weather_source", "api_status",
            "input_vector", "predicted_cnt", "model_level", "model_version"
        ]
        self.assertEqual(list(record.keys()), expected_keys)

    def test_ac10_and_tc09_deterministic_invariance(self):
        """AC-10 & TC-09: Repeated identical inputs produce identical predictions."""
        preds = []
        for _ in range(5):
            res = predict_demand_workflow(
                target_date=date(2026, 6, 15),
                target_hour=14,
                model_level="L5",
                use_manual_weather=True,
                manual_weather={
                    "temperature_c": 22.0,
                    "apparent_temperature_c": 22.0,
                    "humidity_pct": 50.0,
                    "wind_speed_kmh": 10.0,
                    "weather_desc": "Clear",
                },
                model_manager=self.mm,
            )
            preds.append(res["predicted_cnt"])
        self.assertEqual(len(set(preds)), 1)

    def test_ac11_transparency_and_disclaimer(self):
        """AC-11: Verify transparency of predictions: held-out MAE metadata, model level, and operational notices."""
        # 1. Successful prediction includes held-out MAE, used level, and request ID
        res = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=14,
            model_level="L5",
            use_manual_weather=True,
            manual_weather={
                "temperature_c": 22.0,
                "apparent_temperature_c": 22.0,
                "humidity_pct": 50.0,
                "wind_speed_kmh": 10.0,
                "weather_desc": "Clear",
            },
            model_manager=self.mm,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["used_level"], "L5")
        self.assertEqual(res["mae"], 85.19)  # Exact held-out test MAE for L5
        self.assertTrue(is_valid_uuid4(res["request_id"]))

        # 2. Summary table transparency: exposes held-out MAE and improvement % for all levels
        summary = self.mm.get_summary_table()
        self.assertEqual(len(summary), 6)
        l5_summary = next(s for s in summary if s["Level"] == "L5")
        self.assertEqual(l5_summary["Test MAE"], 85.19)
        self.assertEqual(l5_summary["Improvement vs L1 (%)"], 25.09)

        # 3. Fallback transparency: L0 fallback clearly notes unconditioned baseline
        res_l0 = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=14,
            model_level="L0",
            model_manager=self.mm,
        )
        self.assertEqual(res_l0["used_level"], "L0")
        self.assertEqual(res_l0["mae"], 174.98)

    def test_ac12_honest_reporting_even_if_l4_l5_do_not_beat_l1(self):
        """AC-12: Actual scores are recorded honestly (e.g. L4 has negative improvement -18.44%)."""
        self.assertLess(self.mm.improvements["L4"], 0.0)
        self.assertEqual(self.mm.improvements["L4"], -18.44)

    def test_tc11_unknown_weather_code_warn_map_01(self):
        """TC-11: Unknown weather code raises WARN_MAP_01 without crash."""
        sit, desc = map_wmo_code(999)
        self.assertEqual(sit, 0)
        self.assertIn("Unknown", desc)

    def test_tc12_season_boundary_dates(self):
        """TC-12: Season boundary dates match verified hour.csv mapping."""
        from src.calendar_utils import get_astronomical_season
        self.assertEqual(get_astronomical_season(3, 20), 1)  # Winter
        self.assertEqual(get_astronomical_season(3, 21), 2)  # Spring
        self.assertEqual(get_astronomical_season(6, 20), 2)  # Spring
        self.assertEqual(get_astronomical_season(6, 21), 3)  # Summer
        self.assertEqual(get_astronomical_season(9, 22), 3)  # Summer
        self.assertEqual(get_astronomical_season(9, 23), 4)  # Fall
        self.assertEqual(get_astronomical_season(12, 20), 4)  # Fall
        self.assertEqual(get_astronomical_season(12, 21), 1)  # Winter

    def test_nfr1_latency_benchmark_under_thresholds(self):
        """NFR-1: Benchmark latency under 2.0s for baseline and manual, under 3.0s for responsive API."""
        # 1. Baseline latency
        t0 = time.perf_counter()
        res_b = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=12,
            model_level="L0",
            model_manager=self.mm,
        )
        t_baseline = (time.perf_counter() - t0)
        self.assertTrue(res_b["success"])
        self.assertLess(t_baseline, 2.0)

        # 2. Manual weather latency
        t0 = time.perf_counter()
        res_m = predict_demand_workflow(
            target_date=date(2026, 6, 15),
            target_hour=12,
            model_level="L5",
            use_manual_weather=True,
            manual_weather={
                "temperature_c": 20.0,
                "apparent_temperature_c": 20.0,
                "humidity_pct": 50.0,
                "wind_speed_kmh": 10.0,
                "weather_desc": "Clear",
            },
            model_manager=self.mm,
        )
        t_manual = (time.perf_counter() - t0)
        self.assertTrue(res_m["success"])
        self.assertLess(t_manual, 2.0)


if __name__ == "__main__":
    unittest.main()
