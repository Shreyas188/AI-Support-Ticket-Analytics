"""Statistical and SLA-based anomaly detection for customer support tickets."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import pandas as pd

from app.models import (
    AnomalyMethodology,
    AnomalyReport,
    OverdueHighCriticalRecord,
    PriorityBaseline,
    ResolutionOutlierRecord,
)

UNRESOLVED_STATUSES = ("Open", "Escalated")
HIGH_CRITICAL_PRIORITIES = ("High", "Critical")
OVERDUE_THRESHOLD_HRS = 24.0


def compute_tukey_iqr_bounds(values: Sequence[float] | pd.Series) -> dict[str, float]:
    """Compute Tukey Q1, median, Q3, IQR, and 1.5*IQR fences using linear quartiles."""
    arr = np.asarray([float(v) for v in values if v is not None and not pd.isna(v)], dtype=float)
    if arr.size == 0:
        return {
            "count": 0.0,
            "q1": 0.0,
            "median": 0.0,
            "q3": 0.0,
            "iqr": 0.0,
            "lower_fence": 0.0,
            "upper_fence": 0.0,
        }
    q1 = float(np.percentile(arr, 25))
    median = float(np.percentile(arr, 50))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    return {
        "count": float(arr.size),
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
    }


def detect_anomalies(df: pd.DataFrame, reference_timestamp: str) -> AnomalyReport:
    """Detect resolution-duration outliers (Tukey IQR) and overdue High/Critical tickets (>24h)."""
    t0 = time.perf_counter()

    resolved_df = df[
        (df["status"] == "Resolved") & df["resolution_time_hrs"].notna()
    ].copy()
    iqr_stats = compute_tukey_iqr_bounds(resolved_df["resolution_time_hrs"].tolist())
    upper_fence = round(iqr_stats["upper_fence"], 4)

    priority_baselines: list[PriorityBaseline] = []
    priority_stats_map: dict[str, dict[str, float]] = {}
    for priority_name in ("Critical", "High", "Medium", "Low"):
        p_subset = resolved_df[resolved_df["priority"] == priority_name]["resolution_time_hrs"]
        if len(p_subset) == 0:
            continue
        p_bounds = compute_tukey_iqr_bounds(p_subset.tolist())
        priority_stats_map[priority_name] = p_bounds
        priority_baselines.append(
            PriorityBaseline(
                priority=priority_name,
                resolved_count=int(p_bounds["count"]),
                q1_hrs=round(p_bounds["q1"], 2),
                median_hrs=round(p_bounds["median"], 2),
                q3_hrs=round(p_bounds["q3"], 2),
                iqr_hrs=round(p_bounds["iqr"], 2),
                priority_iqr_upper_fence_hrs=round(p_bounds["upper_fence"], 2),
            )
        )

    outliers_df = resolved_df[resolved_df["resolution_time_hrs"] > iqr_stats["upper_fence"]].sort_values(
        by=["resolution_time_hrs", "ticket_id"],
        ascending=[False, True],
    )

    resolution_outliers: list[ResolutionOutlierRecord] = []
    for row in outliers_df.itertuples(index=False):
        res_hrs = float(row.resolution_time_hrs)
        excess = round(res_hrs - upper_fence, 2)
        p_stats = priority_stats_map.get(str(row.priority))
        p_median = round(p_stats["median"], 2) if p_stats else None
        p_multiple = round(res_hrs / p_stats["median"], 2) if (p_stats and p_stats["median"] > 0) else None
        exceeds_p_fence = bool(p_stats and res_hrs > p_stats["upper_fence"])
        rating = int(row.customer_rating) if pd.notna(row.customer_rating) else None

        reason = (
            f"Resolution time {res_hrs:.1f} hrs exceeds global Tukey IQR upper fence "
            f"({upper_fence:.2f} hrs) by {excess:.2f} hrs"
        )
        if p_median is not None and p_multiple is not None:
            reason += f" ({p_multiple:.1f}x {row.priority} median of {p_median:.2f} hrs)"

        resolution_outliers.append(
            ResolutionOutlierRecord(
                ticket_id=str(row.ticket_id),
                created_at=str(row.created_at),
                resolved_at=str(row.resolved_at),
                category=str(row.category),
                priority=str(row.priority),
                agent_id=str(row.agent_id),
                resolution_time_hrs=round(res_hrs, 2),
                global_iqr_upper_fence_hrs=round(upper_fence, 2),
                excess_over_fence_hrs=excess,
                priority_median_hrs=p_median,
                multiple_of_priority_median=p_multiple,
                exceeds_priority_iqr_fence=exceeds_p_fence,
                customer_rating=rating,
                issue_summary=str(row.issue_summary),
                anomaly_reason=reason,
            )
        )

    overdue_df = df[
        df["status"].isin(UNRESOLVED_STATUSES)
        & df["priority"].isin(HIGH_CRITICAL_PRIORITIES)
        & df["open_age_hrs"].notna()
        & (df["open_age_hrs"] > OVERDUE_THRESHOLD_HRS)
    ].copy()

    severity_rank = {"Critical": 0, "High": 1}
    overdue_df["_sev"] = overdue_df["priority"].map(lambda p: severity_rank.get(str(p), 99))
    overdue_df = overdue_df.sort_values(
        by=["_sev", "open_age_hrs", "ticket_id"],
        ascending=[True, False, True],
    )

    overdue_records: list[OverdueHighCriticalRecord] = []
    overdue_by_priority: dict[str, int] = {"Critical": 0, "High": 0}
    overdue_by_status: dict[str, int] = {"Open": 0, "Escalated": 0}

    for row in overdue_df.itertuples(index=False):
        age_hrs = float(row.open_age_hrs)
        overdue_hrs = round(age_hrs - OVERDUE_THRESHOLD_HRS, 2)
        resp_hrs = float(row.response_time_hrs) if pd.notna(row.response_time_hrs) else None
        priority_str = str(row.priority)
        status_str = str(row.status)
        overdue_by_priority[priority_str] = overdue_by_priority.get(priority_str, 0) + 1
        overdue_by_status[status_str] = overdue_by_status.get(status_str, 0) + 1

        overdue_records.append(
            OverdueHighCriticalRecord(
                ticket_id=str(row.ticket_id),
                created_at=str(row.created_at),
                category=str(row.category),
                priority=priority_str,
                status=status_str,
                agent_id=str(row.agent_id),
                response_time_hrs=round(resp_hrs, 2) if resp_hrs is not None else None,
                elapsed_age_hrs=round(age_hrs, 2),
                hours_overdue_beyond_24h=overdue_hrs,
                issue_summary=str(row.issue_summary),
                anomaly_reason=(
                    f"Unresolved ({status_str}) {priority_str} ticket open for "
                    f"{age_hrs:.2f} hrs ({overdue_hrs:.2f} hrs past 24h threshold as of {reference_timestamp})"
                ),
            )
        )

    methodology = AnomalyMethodology(
        resolution_outlier_method="Tukey Interquartile Range (Q3 + 1.5 * IQR) on Resolved tickets",
        resolved_sample_size=int(iqr_stats["count"]),
        q1_hrs=round(iqr_stats["q1"], 2),
        median_hrs=round(iqr_stats["median"], 2),
        q3_hrs=round(iqr_stats["q3"], 2),
        iqr_hrs=round(iqr_stats["iqr"], 2),
        lower_fence_hrs=round(iqr_stats["lower_fence"], 2),
        upper_fence_hrs=round(iqr_stats["upper_fence"], 2),
        unresolved_sla_rule=(
            "Unresolved (status IN ('Open', 'Escalated')) AND priority IN ('High', 'Critical') "
            "AND elapsed age > 24.0 hours relative to reference_timestamp"
        ),
        reference_timestamp=reference_timestamp,
        justification=(
            "Resolution durations are strongly right-skewed (mean > median). Tukey's non-parametric "
            "1.5*IQR upper fence resists distortion from extreme tail values unlike z-scores, and cleanly "
            "separates upper-tail anomalies from normal SLA durations across all priorities."
        ),
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return AnomalyReport(
        methodology=methodology,
        priority_baselines=priority_baselines,
        resolution_outlier_count=len(resolution_outliers),
        resolution_outliers=resolution_outliers,
        overdue_high_critical_count=len(overdue_records),
        overdue_high_critical_tickets=overdue_records,
        overdue_by_priority=overdue_by_priority,
        overdue_by_status=overdue_by_status,
        execution_time_ms=elapsed_ms,
    )
