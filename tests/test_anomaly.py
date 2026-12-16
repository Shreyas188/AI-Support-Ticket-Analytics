"""Unit tests for statistical IQR outlier detection and overdue High/Critical detection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.anomaly import detect_anomalies
from app.ingestion import load_and_validate_csv

DATA_CSV = Path(__file__).resolve().parent.parent / "data" / "support_tickets.csv"

EXPECTED_IQR_OUTLIER_IDS = {
    "TKT-023",
    "TKT-059",
    "TKT-071",
    "TKT-092",
    "TKT-108",
    "TKT-128",
    "TKT-130",
    "TKT-158",
    "TKT-238",
    "TKT-255",
    "TKT-256",
    "TKT-280",
    "TKT-300",
    "TKT-369",
    "TKT-379",
    "TKT-398",
    "TKT-400",
    "TKT-409",
    "TKT-446",
    "TKT-466",
    "TKT-472",
}


def test_real_dataset_anomalies_match_independent_calculation() -> None:
    ingested = load_and_validate_csv(DATA_CSV, reference_timestamp_cfg="auto")
    report = detect_anomalies(ingested.df, ingested.reference_dates.reference_timestamp)

    # Verify Tukey IQR stats on 327 resolved tickets
    m = report.methodology
    assert m.resolved_sample_size == 327
    assert m.q1_hrs == pytest.approx(6.15)
    assert m.median_hrs == pytest.approx(12.0)
    assert m.q3_hrs == pytest.approx(22.95)
    assert m.iqr_hrs == pytest.approx(16.8)
    assert m.upper_fence_hrs == pytest.approx(48.15)

    assert report.resolution_outlier_count == 21
    actual_outlier_ids = {r.ticket_id for r in report.resolution_outliers}
    assert actual_outlier_ids == EXPECTED_IQR_OUTLIER_IDS

    # Highest outlier must be TKT-108 (119.7 hrs)
    assert report.resolution_outliers[0].ticket_id == "TKT-108"
    assert report.resolution_outliers[0].resolution_time_hrs == pytest.approx(119.7)

    # Verify unresolved High/Critical > 24h includes BOTH Open and Escalated
    df = ingested.df
    expected_overdue_ids = set(
        df.loc[
            df["status"].isin(["Open", "Escalated"])
            & df["priority"].isin(["High", "Critical"])
            & (df["open_age_hrs"] > 24.0),
            "ticket_id",
        ]
    )
    assert report.overdue_high_critical_count == 80
    assert {r.ticket_id for r in report.overdue_high_critical_tickets} == expected_overdue_ids
    assert report.overdue_by_priority == {"Critical": 31, "High": 49}
    assert sum(report.overdue_by_status.values()) == 80


def test_overdue_boundary_and_priority_filtering(tmp_path: Path) -> None:
    csv_file = tmp_path / "boundary.csv"
    csv_file.write_text(
        "\n".join(
            [
                "ticket_id,created_at,category,priority,status,response_time_hrs,resolution_time_hrs,agent_id,customer_rating,issue_summary",
                # Exactly 24.0h old (not > 24h)
                "TKT-001,2024-03-29 12:00:00,Technical,Critical,Open,1.0,,AGT-01,,Exact 24h boundary",
                # 24.5h old High Escalated -> should be flagged
                "TKT-002,2024-03-29 11:30:00,Technical,High,Escalated,1.0,,AGT-01,,Overdue Escalated High",
                # 48h old Low Open -> should NOT be flagged in High/Critical overdue
                "TKT-003,2024-03-28 12:00:00,General,Low,Open,1.0,,AGT-01,,Old Low priority",
                # 48h old Critical Resolved -> should NOT be flagged in unresolved overdue
                "TKT-004,2024-03-28 12:00:00,Billing,Critical,Resolved,0.5,2.0,AGT-01,5,Quickly resolved",
            ]
        ),
        encoding="utf-8",
    )

    ingested = load_and_validate_csv(csv_file, reference_timestamp_cfg="2024-03-30 12:00:00")
    report = detect_anomalies(ingested.df, "2024-03-30 12:00:00")

    assert report.overdue_high_critical_count == 1
    assert report.overdue_high_critical_tickets[0].ticket_id == "TKT-002"
    assert report.overdue_high_critical_tickets[0].hours_overdue_beyond_24h == pytest.approx(0.5)
