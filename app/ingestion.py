"""CSV data ingestion, defensive validation, normalization, and derived field computation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from app.anomaly import compute_tukey_iqr_bounds
from app.models import IngestionAuditReport

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "created_at",
    "category",
    "priority",
    "status",
    "response_time_hrs",
    "resolution_time_hrs",
    "agent_id",
    "customer_rating",
    "issue_summary",
)

CANONICAL_CATEGORIES = {"billing": "Billing", "technical": "Technical", "general": "General"}
CANONICAL_PRIORITIES = {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"}
CANONICAL_STATUSES = {"open": "Open", "resolved": "Resolved", "escalated": "Escalated"}


@dataclass(frozen=True)
class ReferenceDates:
    """Relative calendar and rolling window boundaries derived from reference_timestamp."""

    reference_timestamp: str
    reference_dt: datetime
    today_start: str
    today_end: str
    this_week_start: str
    this_week_end: str
    last_7d_start: str
    this_month_start: str
    this_month_end: str
    last_month_start: str
    last_month_end: str
    iqr_upper_fence_hrs: float


@dataclass
class IngestedDataset:
    """Validated dataframe plus ingestion audit metadata and relative date windows."""

    df: pd.DataFrame
    audit: IngestionAuditReport
    reference_dates: ReferenceDates


def compute_reference_dates(reference_ts: datetime, iqr_upper_fence_hrs: float) -> ReferenceDates:
    """Derive deterministic calendar and rolling date boundaries from a reference timestamp."""
    today_start_dt = reference_ts.replace(hour=0, minute=0, second=0, microsecond=0)
    today_end_dt = today_start_dt + timedelta(days=1)

    # ISO week (Monday 00:00:00 through Sunday 23:59:59 -> exclusive Monday next week)
    week_start_dt = today_start_dt - timedelta(days=today_start_dt.weekday())
    week_end_dt = week_start_dt + timedelta(days=7)

    last_7d_start_dt = reference_ts - timedelta(days=7)

    this_month_start_dt = today_start_dt.replace(day=1)
    if this_month_start_dt.month == 12:
        this_month_end_dt = this_month_start_dt.replace(year=this_month_start_dt.year + 1, month=1)
    else:
        this_month_end_dt = this_month_start_dt.replace(month=this_month_start_dt.month + 1)

    last_month_end_dt = this_month_start_dt
    last_month_start_dt = (this_month_start_dt - timedelta(days=1)).replace(day=1)

    fmt = "%Y-%m-%d %H:%M:%S"
    return ReferenceDates(
        reference_timestamp=reference_ts.strftime(fmt),
        reference_dt=reference_ts,
        today_start=today_start_dt.strftime(fmt),
        today_end=today_end_dt.strftime(fmt),
        this_week_start=week_start_dt.strftime(fmt),
        this_week_end=week_end_dt.strftime(fmt),
        last_7d_start=last_7d_start_dt.strftime(fmt),
        this_month_start=this_month_start_dt.strftime(fmt),
        this_month_end=this_month_end_dt.strftime(fmt),
        last_month_start=last_month_start_dt.strftime(fmt),
        last_month_end=last_month_end_dt.strftime(fmt),
        iqr_upper_fence_hrs=round(iqr_upper_fence_hrs, 4),
    )


def _clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def _normalize_enum(value: object, canonical_map: dict[str, str], field_name: str, ticket_id: str, warnings: list[str]) -> str:
    cleaned = _clean_text(value)
    if not cleaned:
        warnings.append(f"{ticket_id}: missing {field_name}; preserved as 'Unknown'.")
        return "Unknown"
    mapped = canonical_map.get(cleaned.lower())
    if mapped is not None:
        return mapped
    warnings.append(f"{ticket_id}: non-standard {field_name} '{cleaned}' preserved verbatim.")
    return cleaned


def _parse_float_field(
    raw_value: object,
    field_name: str,
    ticket_id: str,
    allow_zero: bool,
    warnings: list[str],
    counters: dict[str, int],
) -> float | None:
    cleaned = _clean_text(raw_value)
    if not cleaned:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        counters["invalid_numeric"] += 1
        warnings.append(f"{ticket_id}: invalid numeric {field_name} '{cleaned}' set to null.")
        return None
    if pd.isna(parsed) or parsed < 0 or (not allow_zero and parsed == 0):
        counters["invalid_numeric"] += 1
        warnings.append(f"{ticket_id}: invalid range for {field_name} ({parsed}) set to null.")
        return None
    return parsed


def _parse_rating_field(
    raw_value: object,
    ticket_id: str,
    warnings: list[str],
    counters: dict[str, int],
) -> int | None:
    cleaned = _clean_text(raw_value)
    if not cleaned:
        return None
    try:
        parsed_float = float(cleaned)
    except ValueError:
        counters["invalid_numeric"] += 1
        warnings.append(f"{ticket_id}: invalid numeric customer_rating '{cleaned}' set to null.")
        return None
    if pd.isna(parsed_float) or not parsed_float.is_integer() or not (1 <= int(parsed_float) <= 5):
        counters["invalid_numeric"] += 1
        warnings.append(f"{ticket_id}: out-of-range customer_rating ({cleaned}) set to null.")
        return None
    return int(parsed_float)


def load_and_validate_csv(csv_path: Path, reference_timestamp_cfg: str = "auto") -> IngestedDataset:
    """Load, validate, audit, and derive analytical fields for the support ticket CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Dataset CSV missing required columns: {missing_cols}")

    total_raw_rows = len(raw_df)
    seen_ticket_ids: set[str] = set()
    duplicate_ticket_ids: list[str] = []
    warnings: list[str] = []
    counters = {"invalid_timestamps": 0, "invalid_numeric": 0, "inconsistent_status": 0, "skipped": 0}
    records: list[dict[str, object]] = []

    for row_idx, raw_row in raw_df.iterrows():
        ticket_id = _clean_text(raw_row["ticket_id"]).upper()
        if not ticket_id:
            counters["skipped"] += 1
            warnings.append(f"Row {row_idx + 2}: missing ticket_id; row skipped.")
            continue

        if ticket_id in seen_ticket_ids:
            duplicate_ticket_ids.append(ticket_id)
            counters["skipped"] += 1
            warnings.append(f"Row {row_idx + 2}: duplicate ticket_id '{ticket_id}'; duplicate skipped.")
            continue

        created_raw = _clean_text(raw_row["created_at"])
        created_ts = pd.to_datetime(created_raw, errors="coerce")
        if pd.isna(created_ts):
            counters["invalid_timestamps"] += 1
            counters["skipped"] += 1
            warnings.append(f"{ticket_id}: malformed created_at '{created_raw}'; row skipped.")
            continue

        seen_ticket_ids.add(ticket_id)
        created_dt = created_ts.to_pydatetime().replace(microsecond=0)

        category = _normalize_enum(raw_row["category"], CANONICAL_CATEGORIES, "category", ticket_id, warnings)
        priority = _normalize_enum(raw_row["priority"], CANONICAL_PRIORITIES, "priority", ticket_id, warnings)
        status = _normalize_enum(raw_row["status"], CANONICAL_STATUSES, "status", ticket_id, warnings)

        response_hrs = _parse_float_field(
            raw_row["response_time_hrs"], "response_time_hrs", ticket_id, True, warnings, counters
        )
        resolution_hrs = _parse_float_field(
            raw_row["resolution_time_hrs"], "resolution_time_hrs", ticket_id, False, warnings, counters
        )
        rating = _parse_rating_field(raw_row["customer_rating"], ticket_id, warnings, counters)
        agent_id = _clean_text(raw_row["agent_id"]).upper() or "UNASSIGNED"
        issue_summary = _clean_text(raw_row["issue_summary"])

        # Audit consistency without fabricating or silently altering valid records
        if status == "Resolved" and resolution_hrs is None:
            counters["inconsistent_status"] += 1
            warnings.append(f"{ticket_id}: Resolved ticket is missing resolution_time_hrs.")
        elif status in ("Open", "Escalated") and (resolution_hrs is not None or rating is not None):
            counters["inconsistent_status"] += 1
            warnings.append(
                f"{ticket_id}: Unresolved ({status}) ticket unexpectedly has resolution/rating values."
            )

        resolved_dt: datetime | None = None
        if status == "Resolved" and resolution_hrs is not None:
            # Convert hours to integer seconds to avoid floating-point microsecond truncation
            resolved_dt = created_dt + timedelta(seconds=round(resolution_hrs * 3600))

        records.append(
            {
                "ticket_id": ticket_id,
                "created_at": created_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "_created_dt": created_dt,
                "resolved_at": resolved_dt.strftime("%Y-%m-%d %H:%M:%S") if resolved_dt else None,
                "category": category,
                "priority": priority,
                "status": status,
                "is_resolved": 1 if status == "Resolved" else 0,
                "is_unresolved": 1 if status in ("Open", "Escalated") else 0,
                "response_time_hrs": response_hrs,
                "resolution_time_hrs": resolution_hrs,
                "agent_id": agent_id,
                "customer_rating": rating,
                "issue_summary": issue_summary,
            }
        )

    if not records:
        raise ValueError("Dataset contains no valid rows after ingestion validation.")

    df = pd.DataFrame(records)

    if reference_timestamp_cfg.lower() == "auto":
        ref_dt = max(df["_created_dt"])
        ref_source = "auto (MAX(created_at) from ingested dataset)"
    else:
        parsed_ref = pd.to_datetime(reference_timestamp_cfg, errors="coerce")
        if pd.isna(parsed_ref):
            raise ValueError(f"Invalid REFERENCE_TIMESTAMP: '{reference_timestamp_cfg}'")
        ref_dt = parsed_ref.to_pydatetime().replace(microsecond=0)
        ref_source = "configured via REFERENCE_TIMESTAMP"

    def _compute_open_age(row: pd.Series) -> float | None:
        if int(row["is_unresolved"]) != 1:
            return None
        age = (ref_dt - row["_created_dt"]).total_seconds() / 3600.0
        return round(max(0.0, age), 4)

    df["open_age_hrs"] = df.apply(_compute_open_age, axis=1)
    df["effective_elapsed_hrs"] = df.apply(
        lambda r: r["resolution_time_hrs"] if int(r["is_resolved"]) == 1 else r["open_age_hrs"],
        axis=1,
    )

    resolved_durations = df.loc[
        (df["is_resolved"] == 1) & df["resolution_time_hrs"].notna(),
        "resolution_time_hrs",
    ].tolist()
    iqr_bounds = compute_tukey_iqr_bounds(resolved_durations)
    iqr_upper_fence = iqr_bounds["upper_fence"]

    df["is_resolution_outlier"] = df.apply(
        lambda r: (
            1
            if (
                int(r["is_resolved"]) == 1
                and pd.notna(r["resolution_time_hrs"])
                and float(r["resolution_time_hrs"]) > iqr_upper_fence
            )
            else 0
        ),
        axis=1,
    )

    df = df.drop(columns=["_created_dt"])
    ref_dates = compute_reference_dates(ref_dt, iqr_upper_fence)

    audit = IngestionAuditReport(
        total_raw_rows=total_raw_rows,
        loaded_rows=len(df),
        skipped_rows=counters["skipped"],
        duplicate_ticket_ids=duplicate_ticket_ids,
        invalid_timestamp_rows=counters["invalid_timestamps"],
        invalid_numeric_fields=counters["invalid_numeric"],
        inconsistent_status_rows=counters["inconsistent_status"],
        warnings=warnings[:50],
        reference_timestamp=ref_dates.reference_timestamp,
        reference_timestamp_source=ref_source,
    )
    return IngestedDataset(df=df, audit=audit, reference_dates=ref_dates)
