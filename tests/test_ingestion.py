"""Unit tests for CSV ingestion, data quality auditing, and derived field accuracy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.ingestion import load_and_validate_csv

DATA_CSV = Path(__file__).resolve().parent.parent / "data" / "support_tickets.csv"


def test_real_dataset_ingestion_and_derived_fields() -> None:
    ingested = load_and_validate_csv(DATA_CSV, reference_timestamp_cfg="auto")
    df = ingested.df
    audit = ingested.audit

    assert audit.total_raw_rows == 500
    assert audit.loaded_rows == 500
    assert audit.skipped_rows == 0
    assert audit.duplicate_ticket_ids == []
    assert audit.invalid_timestamp_rows == 0
    assert audit.invalid_numeric_fields == 0
    assert audit.inconsistent_status_rows == 0
    assert audit.reference_timestamp == "2024-03-30 18:06:00"

    # Verify resolved ticket derived fields (TKT-001: 2024-02-05 11:14:00 + 7.8 hrs = 19:02:00)
    t1 = df.loc[df["ticket_id"] == "TKT-001"].iloc[0]
    assert t1["status"] == "Resolved"
    assert int(t1["is_resolved"]) == 1
    assert int(t1["is_unresolved"]) == 0
    assert t1["resolved_at"] == "2024-02-05 19:02:00"
    assert pd.isna(t1["open_age_hrs"])
    assert float(t1["effective_elapsed_hrs"]) == pytest.approx(7.8)

    # Verify long ticket crossing into April (TKT-108: 2024-03-30 12:41:00 + 119.7 hrs = 2024-04-04 12:23:00)
    t108 = df.loc[df["ticket_id"] == "TKT-108"].iloc[0]
    assert t108["resolved_at"] == "2024-04-04 12:23:00"
    assert int(t108["is_resolution_outlier"]) == 1

    # Verify unresolved ticket derived fields (TKT-005: Open, created 2024-03-25 11:49:00)
    t5 = df.loc[df["ticket_id"] == "TKT-005"].iloc[0]
    assert t5["status"] == "Open"
    assert int(t5["is_resolved"]) == 0
    assert int(t5["is_unresolved"]) == 1
    assert pd.isna(t5["resolved_at"])
    assert pd.isna(t5["resolution_time_hrs"])
    assert pd.isna(t5["customer_rating"])
    assert float(t5["open_age_hrs"]) == pytest.approx(126.2833, abs=1e-3)
    assert float(t5["effective_elapsed_hrs"]) == pytest.approx(float(t5["open_age_hrs"]))

    # Verify Escalated is also marked is_unresolved=1 (TKT-025)
    t25 = df.loc[df["ticket_id"] == "TKT-025"].iloc[0]
    assert t25["status"] == "Escalated"
    assert int(t25["is_unresolved"]) == 1


def test_messy_csv_handling_without_fabricating_values(tmp_path: Path) -> None:
    csv_file = tmp_path / "messy.csv"
    csv_file.write_text(
        "\n".join(
            [
                "ticket_id,created_at,category,priority,status,response_time_hrs,resolution_time_hrs,agent_id,customer_rating,issue_summary",
                "tkt-001,2024-03-10 10:00:00, billing , high , resolved ,1.5,5.0,agt-01,5,Valid normalized row",
                "TKT-001,2024-03-10 11:00:00,Billing,Low,Open,1.0,,AGT-02,,Duplicate ID row",
                "TKT-002,not-a-date,Technical,Low,Open,1.0,,AGT-02,,Bad timestamp",
                ",2024-03-11 08:00:00,General,Low,Open,1.0,,AGT-02,,Missing ID",
                "TKT-003,2024-03-11 09:00:00,Technical,Critical,Open,-2.0,12.0,AGT-03,9,Invalid numeric & inconsistent status",
                "TKT-004,2024-03-12 12:00:00,General,Medium,Resolved,2.0,bad_float,AGT-04,3,Resolved missing resolution time",
            ]
        ),
        encoding="utf-8",
    )

    ingested = load_and_validate_csv(csv_file, reference_timestamp_cfg="2024-03-15 12:00:00")
    audit = ingested.audit
    df = ingested.df

    assert audit.total_raw_rows == 6
    assert audit.loaded_rows == 3  # TKT-001 (first), TKT-003, TKT-004
    assert audit.skipped_rows == 3  # duplicate TKT-001, bad timestamp TKT-002, missing ID
    assert audit.duplicate_ticket_ids == ["TKT-001"]
    assert audit.invalid_timestamp_rows == 1
    assert audit.invalid_numeric_fields >= 3  # negative response, rating=9, bad_float
    assert audit.inconsistent_status_rows == 2  # TKT-003 Open w/ res_time, TKT-004 Resolved missing res_time
    assert audit.reference_timestamp == "2024-03-15 12:00:00"

    t1 = df.loc[df["ticket_id"] == "TKT-001"].iloc[0]
    assert t1["category"] == "Billing"
    assert t1["priority"] == "High"
    assert t1["status"] == "Resolved"
    assert t1["agent_id"] == "AGT-01"

    t3 = df.loc[df["ticket_id"] == "TKT-003"].iloc[0]
    assert pd.isna(t3["response_time_hrs"])
    assert pd.isna(t3["customer_rating"])

    t4 = df.loc[df["ticket_id"] == "TKT-004"].iloc[0]
    assert pd.isna(t4["resolution_time_hrs"])
    assert pd.isna(t4["resolved_at"])


def test_missing_required_columns_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "missing_cols.csv"
    bad_csv.write_text("ticket_id,created_at\nTKT-001,2024-01-01 00:00:00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_and_validate_csv(bad_csv)
