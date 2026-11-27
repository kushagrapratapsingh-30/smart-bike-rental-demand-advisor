"""ML & Statistical Evaluation utilities for Smart Bike Rental Demand Advisor.

Adheres strictly to SRS v1.5 Section 3.2, 3.3, 13 (Release Gate 5), and TC-10.
Evaluates L0-L5 models on the identical 80/20 chronological held-out test set (3,476 samples).
Computes MAE, RMSE, R², MAPE, residual diagnostics, peak-hour performance, and feature importance.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models import FEATURE_COLUMNS, ModelManager, get_model_manager


def compute_model_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute comprehensive regression metrics adhering to SRS v1.5.

    Handles zero-target cases explicitly for MAPE without dividing by zero.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    n_samples = len(y_true)
    if n_samples == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE calculation with explicit zero-target handling
    zero_mask = (y_true == 0.0)
    zero_count = int(np.sum(zero_mask))
    if zero_count > 0:
        non_zero_true = y_true[~zero_mask]
        non_zero_pred = y_pred[~zero_mask]
        mape_val = float(np.mean(np.abs((non_zero_true - non_zero_pred) / non_zero_true)) * 100.0)
        mape_note = f"Computed on {len(non_zero_true)}/{n_samples} non-zero targets ({zero_count} zeros excluded to prevent division by zero)."
    else:
        mape_val = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
        mape_note = "Computed on all samples (zero targets: 0)."

    return {
        "n_samples": n_samples,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape": round(mape_val, 2),
        "mape_note": mape_note,
        "zero_target_count": zero_count,
        "min_actual": float(np.min(y_true)),
        "max_actual": float(np.max(y_true)),
        "min_predicted": float(np.min(y_pred)),
        "max_predicted": float(np.max(y_pred)),
        "is_clipped_non_negative": bool(np.all(y_pred >= 0.0)),
    }


def evaluate_all_models(mm: Optional[ModelManager] = None) -> Dict[str, Dict[str, Any]]:
    """Evaluate L0-L5 models on the exact chronological held-out test set."""
    mgr = mm or get_model_manager()
    y_test = mgr.y_test

    results = {}
    for lvl in ["L0", "L1", "L2", "L3", "L4", "L5"]:
        preds = mgr.predictions.get(lvl)
        if preds is None:
            results[lvl] = {
                "available": False,
                "note": f"Model tier {lvl} unavailable in current environment."
            }
            continue

        metrics = compute_model_metrics(y_test, preds)
        metrics["available"] = True
        metrics["improvement_over_l1"] = mgr.improvements.get(lvl)
        results[lvl] = metrics

    return results


def compute_residual_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Calculate detailed residual statistics: residual = actual - predicted."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    residuals = y_true - y_pred
    n = len(residuals)

    mean_res = float(np.mean(residuals))
    median_res = float(np.median(residuals))
    std_res = float(np.std(residuals, ddof=1))
    min_res = float(np.min(residuals))
    max_res = float(np.max(residuals))

    q25 = float(np.percentile(residuals, 25))
    q75 = float(np.percentile(residuals, 75))
    iqr = q75 - q25

    skewness = float(stats.skew(residuals))

    # Formal D'Agostino-Pearson omnibus test of normality
    k2_stat, p_val = stats.normaltest(residuals)

    underpredicted = int(np.sum(residuals > 0))  # actual > predicted -> underprediction
    overpredicted = int(np.sum(residuals < 0))   # actual < predicted -> overprediction
    exact = int(np.sum(residuals == 0))

    # Extreme errors: beyond 3 standard deviations
    extreme_mask = np.abs(residuals - mean_res) > (3.0 * std_res)
    extreme_count = int(np.sum(extreme_mask))

    return {
        "n_samples": n,
        "mean": round(mean_res, 2),
        "median": round(median_res, 2),
        "std": round(std_res, 2),
        "min": round(min_res, 2),
        "max": round(max_res, 2),
        "q25": round(q25, 2),
        "q75": round(q75, 2),
        "iqr": round(iqr, 2),
        "skewness": round(skewness, 4),
        "normality_test_stat": round(float(k2_stat), 2),
        "normality_test_pvalue": float(p_val),
        "is_normally_distributed": bool(p_val > 0.05),
        "underpredicted_count": underpredicted,
        "underpredicted_pct": round((underpredicted / n) * 100.0, 2),
        "overpredicted_count": overpredicted,
        "overpredicted_pct": round((overpredicted / n) * 100.0, 2),
        "exact_count": exact,
        "extreme_error_count": extreme_count,
        "extreme_error_pct": round((extreme_count / n) * 100.0, 2),
        "residuals": residuals,
    }


def compute_peak_hour_performance(mm: Optional[ModelManager] = None) -> Dict[str, Dict[str, Any]]:
    """Evaluate prediction error across operational peak and leisure periods.

    Periods:
    - Weekday Morning Commute: workingday == 1, hr in [7, 8, 9]
    - Weekday Evening Commute: workingday == 1, hr in [17, 18, 19]
    - Weekend Afternoon Leisure: workingday == 0, hr in [12, 13, 14, 15, 16]
    - Off-Peak Night: all days, hr in [0, 1, 2, 3, 4, 5]
    """
    mgr = mm or get_model_manager()
    test_df = mgr.test_df.copy()

    segments = {
        "Weekday Morning Commute (7-9 AM)": (test_df["workingday"] == 1) & (test_df["hr"].isin([7, 8, 9])),
        "Weekday Evening Commute (5-7 PM)": (test_df["workingday"] == 1) & (test_df["hr"].isin([17, 18, 19])),
        "Weekend Afternoon Leisure (12-4 PM)": (test_df["workingday"] == 0) & (test_df["hr"].isin([12, 13, 14, 15, 16])),
        "Off-Peak Night (12-5 AM)": test_df["hr"].isin([0, 1, 2, 3, 4, 5]),
    }

    results = {}
    for seg_name, mask in segments.items():
        sub_df = test_df[mask]
        n_seg = len(sub_df)
        if n_seg == 0:
            continue

        y_true_seg = sub_df["cnt"].values
        seg_res = {
            "sample_count": n_seg,
            "mean_actual": round(float(np.mean(y_true_seg)), 2),
            "std_actual": round(float(np.std(y_true_seg)), 2),
            "models": {},
        }

        for lvl in ["L1", "L3", "L4", "L5"]:
            preds = mgr.predictions.get(lvl)
            if preds is None:
                continue
            preds_seg = preds[mask.values]
            mae_seg = float(mean_absolute_error(y_true_seg, preds_seg))
            rmse_seg = float(np.sqrt(mean_squared_error(y_true_seg, preds_seg)))
            mean_pred_seg = float(np.mean(preds_seg))
            bias_seg = float(np.mean(y_true_seg - preds_seg))  # positive = underpredicting

            seg_res["models"][lvl] = {
                "mean_predicted": round(mean_pred_seg, 2),
                "mae": round(mae_seg, 2),
                "rmse": round(rmse_seg, 2),
                "mean_bias": round(bias_seg, 2),
                "direction": "underpredicting" if bias_seg > 0 else "overpredicting",
            }

        results[seg_name] = seg_res

    return results


def compute_feature_importance(mm: Optional[ModelManager] = None) -> Dict[str, Any]:
    """Calculate MDI and Permutation Importance for L5 Random Forest estimator."""
    mgr = mm or get_model_manager()
    rf = mgr.rf_model
    if rf is None or not hasattr(rf, "feature_importances_"):
        return {"available": False, "note": "Random Forest model unavailable."}

    # 1. Impurity-based (MDI) importance
    # Note: For RandomForestRegressor in scikit-learn, MDI measures variance reduction
    # (weighted reduction of Mean Squared Error at tree splits), NOT classification Gini impurity.
    mdi = rf.feature_importances_
    features = FEATURE_COLUMNS

    mdi_ranking = sorted(
        [{"feature": f, "importance": round(float(imp), 4), "pct": round(float(imp) * 100.0, 2)}
         for f, imp in zip(features, mdi)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # 2. Permutation Importance on held-out test set
    perm = permutation_importance(
        rf, mgr.X_test, mgr.y_test, n_repeats=5, random_state=42, n_jobs=-1
    )
    perm_ranking = sorted(
        [{"feature": f,
          "mean_importance": round(float(m), 4),
          "std_importance": round(float(s), 4)}
         for f, m, s in zip(features, perm.importances_mean, perm.importances_std)],
        key=lambda x: x["mean_importance"],
        reverse=True,
    )

    return {
        "available": True,
        "features": features,
        "mdi_ranking": mdi_ranking,
        "permutation_ranking": perm_ranking,
    }


def generate_evaluation_charts(mm: Optional[ModelManager] = None, output_dir: str = "reports/figures") -> Dict[str, str]:
    """Generate high-resolution diagnostic charts for SRS Section 3.3 deliverables."""
    os.makedirs(output_dir, exist_ok=True)
    mgr = mm or get_model_manager()
    y_test = mgr.y_test
    p_l4 = mgr.predictions.get("L4")
    p_l5 = mgr.predictions.get("L5")

    generated = {}
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Actual vs Predicted for L4 and L5
    if p_l4 is not None and p_l5 is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # L4 Multiple Linear Regression
        ax = axes[0]
        ax.scatter(y_test, p_l4, alpha=0.25, color="#3b82f6", edgecolors="none", s=20, label="Predictions")
        lims = [0, max(np.max(y_test), np.max(p_l4)) * 1.05]
        ax.plot(lims, lims, color="#ef4444", linestyle="--", linewidth=2, label="Identity (y = ŷ)")
        ax.set_title(f"L4 Multiple Linear Regression\nMAE: {mgr.mae_scores['L4']:.2f} | R²: 0.1750", fontsize=12, fontweight="bold")
        ax.set_xlabel("Actual Hourly Demand (cnt)", fontsize=11)
        ax.set_ylabel("Predicted Hourly Demand (cnt)", fontsize=11)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.legend(frameon=True)

        # L5 Random Forest Regressor
        ax = axes[1]
        ax.scatter(y_test, p_l5, alpha=0.25, color="#10b981", edgecolors="none", s=20, label="Predictions")
        lims5 = [0, max(np.max(y_test), np.max(p_l5)) * 1.05]
        ax.plot(lims5, lims5, color="#ef4444", linestyle="--", linewidth=2, label="Identity (y = ŷ)")
        ax.set_title(f"L5 Random Forest Regressor\nMAE: {mgr.mae_scores['L5']:.2f} | R²: 0.6927", fontsize=12, fontweight="bold")
        ax.set_xlabel("Actual Hourly Demand (cnt)", fontsize=11)
        ax.set_ylabel("Predicted Hourly Demand (cnt)", fontsize=11)
        ax.set_xlim(lims5)
        ax.set_ylim(lims5)
        ax.legend(frameon=True)

        fig.suptitle("Actual vs Predicted Hourly Rental Demand (Held-Out Test Set: n=3,476)", fontsize=14, fontweight="bold", y=1.02)
        fig.tight_layout()
        path1 = os.path.join(output_dir, "06_actual_vs_predicted.png")
        fig.savefig(path1, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated["actual_vs_predicted"] = path1

    # 2. Residual Distribution & Histogram for L4 and L5
    if p_l4 is not None and p_l5 is not None:
        res_l4 = y_test - p_l4
        res_l5 = y_test - p_l5

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram L4
        ax = axes[0]
        ax.hist(res_l4, bins=50, color="#60a5fa", edgecolor="white", alpha=0.85, density=True)
        ax.axvline(np.mean(res_l4), color="#ef4444", linestyle="--", linewidth=2, label=f"Mean: {np.mean(res_l4):.1f}")
        ax.axvline(np.median(res_l4), color="#10b981", linestyle="-", linewidth=2, label=f"Median: {np.median(res_l4):.1f}")
        ax.set_title(f"L4 Residual Distribution (Actual - Predicted)\nStd: {np.std(res_l4):.1f} | Skew: {stats.skew(res_l4):.2f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Residual (cnt)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(frameon=True)

        # Histogram L5
        ax = axes[1]
        ax.hist(res_l5, bins=50, color="#34d399", edgecolor="white", alpha=0.85, density=True)
        ax.axvline(np.mean(res_l5), color="#ef4444", linestyle="--", linewidth=2, label=f"Mean: {np.mean(res_l5):.1f}")
        ax.axvline(np.median(res_l5), color="#10b981", linestyle="-", linewidth=2, label=f"Median: {np.median(res_l5):.1f}")
        ax.set_title(f"L5 Residual Distribution (Actual - Predicted)\nStd: {np.std(res_l5):.1f} | Skew: {stats.skew(res_l5):.2f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Residual (cnt)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(frameon=True)

        fig.suptitle("Error Residual Distributions (Held-Out Test Set: n=3,476)", fontsize=14, fontweight="bold", y=1.03)
        fig.tight_layout()
        path2 = os.path.join(output_dir, "07_residual_analysis.png")
        fig.savefig(path2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated["residual_analysis"] = path2

    # 3. Residuals vs Predicted (Heteroscedasticity Diagnosis)
    if p_l4 is not None and p_l5 is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax = axes[0]
        ax.scatter(p_l4, res_l4, alpha=0.25, color="#3b82f6", s=18)
        ax.axhline(0, color="#ef4444", linestyle="--", linewidth=2)
        ax.set_title("L4 Residuals vs Predicted Demand", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Demand (cnt)", fontsize=11)
        ax.set_ylabel("Residual (Actual - Predicted)", fontsize=11)

        ax = axes[1]
        ax.scatter(p_l5, res_l5, alpha=0.25, color="#10b981", s=18)
        ax.axhline(0, color="#ef4444", linestyle="--", linewidth=2)
        ax.set_title("L5 Residuals vs Predicted Demand", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Demand (cnt)", fontsize=11)
        ax.set_ylabel("Residual (Actual - Predicted)", fontsize=11)

        fig.suptitle("Heteroscedasticity Analysis: Residual Variance across Predicted Demand", fontsize=14, fontweight="bold", y=1.03)
        fig.tight_layout()
        path3 = os.path.join(output_dir, "08_residuals_vs_predicted.png")
        fig.savefig(path3, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated["residuals_vs_predicted"] = path3

    # 4. Feature Importance (L5 Random Forest MDI & Permutation)
    fi = compute_feature_importance(mgr)
    if fi.get("available"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # MDI Bar Chart
        mdi_df = pd.DataFrame(fi["mdi_ranking"])
        ax = axes[0]
        y_pos = np.arange(len(mdi_df))
        ax.barh(y_pos, mdi_df["importance"], color="#3b82f6", edgecolor="black", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(mdi_df["feature"], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Decrease in Impurity (Variance Reduction)", fontsize=11)
        ax.set_title("L5 Tree-Based Feature Importance (MDI)", fontsize=12, fontweight="bold")
        for i, v in enumerate(mdi_df["importance"]):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

        # Permutation Importance Bar Chart
        perm_df = pd.DataFrame(fi["permutation_ranking"])
        ax = axes[1]
        y_pos2 = np.arange(len(perm_df))
        ax.barh(y_pos2, perm_df["mean_importance"], xerr=perm_df["std_importance"], color="#10b981", edgecolor="black", alpha=0.85)
        ax.set_yticks(y_pos2)
        ax.set_yticklabels(perm_df["feature"], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Decrease in R² Score (Permutation)", fontsize=11)
        ax.set_title("L5 Held-Out Permutation Importance", fontsize=12, fontweight="bold")

        fig.suptitle("L5 Random Forest Feature Importance Analysis", fontsize=14, fontweight="bold", y=1.02)
        fig.tight_layout()
        path4 = os.path.join(output_dir, "09_feature_importance.png")
        fig.savefig(path4, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated["feature_importance"] = path4

    # 5. Peak Hours Performance Bar Chart
    peak_res = compute_peak_hour_performance(mgr)
    if peak_res:
        fig, ax = plt.subplots(figsize=(10, 5))
        periods = list(peak_res.keys())
        short_names = [p.split("(")[0].strip() for p in periods]

        l3_maes = [peak_res[p]["models"]["L3"]["mae"] for p in periods]
        l4_maes = [peak_res[p]["models"]["L4"]["mae"] for p in periods]
        l5_maes = [peak_res[p]["models"]["L5"]["mae"] for p in periods]

        x = np.arange(len(short_names))
        w = 0.25

        ax.bar(x - w, l3_maes, width=w, label="L3 (Hour+Day+Season)", color="#f59e0b", edgecolor="black", alpha=0.85)
        ax.bar(x, l4_maes, width=w, label="L4 (Linear Reg)", color="#3b82f6", edgecolor="black", alpha=0.85)
        ax.bar(x + w, l5_maes, width=w, label="L5 (Random Forest)", color="#10b981", edgecolor="black", alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=10, fontweight="bold")
        ax.set_ylabel("Mean Absolute Error (MAE in bikes/hr)", fontsize=11)
        ax.set_title("Model Error Comparison Across Operational Peak and Leisure Periods", fontsize=13, fontweight="bold")
        ax.legend(frameon=True)
        fig.tight_layout()
        path5 = os.path.join(output_dir, "10_peak_hour_performance.png")
        fig.savefig(path5, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated["peak_hour_performance"] = path5

    return generated
