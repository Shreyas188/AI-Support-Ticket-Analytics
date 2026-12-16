"""Deterministic grounded answer formatter over verified SQLite query results."""

from __future__ import annotations

from typing import Any

from app.models import LLMQueryPlan


def _fmt_value(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if val.is_integer():
            return f"{int(val):,}"
        return f"{val:.2f}".rstrip("0").rstrip(".") if abs(val) >= 0.01 else f"{val:.4f}"
    return str(val)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _format_row_kv(row: dict[str, Any], exclude_cols: set[str] | None = None) -> str:
    skip = exclude_cols or set()
    parts = [f"{col}={_fmt_value(val)}" for col, val in row.items() if col not in skip]
    return ", ".join(parts)


def format_grounded_answer(
    plan: LLMQueryPlan,
    columns: list[str],
    rows: list[dict[str, Any]],
) -> str:
    """Format a concise, factually grounded natural-language answer from SQLite rows."""
    subject = plan.answer_subject.strip().rstrip(".")
    row_count = len(rows)

    if row_count == 0:
        if plan.query_type == "yes_no_with_evidence":
            return f"No — 0 records matched for {subject}."
        return f"No matching records were found for {subject}."

    # Single-row aggregate / scalar / percentage case
    if row_count == 1 and "ticket_id" not in columns:
        row = rows[0]
        if plan.query_type == "yes_no_with_evidence":
            first_val = next(iter(row.values()))
            if _is_number(first_val) and float(first_val) == 0.0:
                return f"No — 0 records matched for {subject} ({_format_row_kv(row)})."
            return f"Yes — {_format_row_kv(row)} for {subject}."

        if plan.query_type == "percentage" or any("pct" in c.lower() or "percent" in c.lower() for c in columns):
            pct_cols = [c for c in columns if "pct" in c.lower() or "percent" in c.lower()]
            primary_col = pct_cols[0] if pct_cols else columns[0]
            pct_val = _fmt_value(row[primary_col])
            extra = _format_row_kv(row, exclude_cols={primary_col})
            suffix = f" ({extra})" if extra else ""
            return f"{subject.capitalize()}: {pct_val}%{suffix}."

        if len(columns) == 1:
            col = columns[0]
            return f"The result for {subject} is {_fmt_value(row[col])} ({col})."

        return f"Result for {subject}: {_format_row_kv(row)}."

    # Yes/No with ticket-level evidence rows
    if plan.query_type == "yes_no_with_evidence":
        if "ticket_id" in columns:
            ids = [str(r["ticket_id"]) for r in rows]
            preview = ", ".join(ids[:60])
            if len(ids) > 60:
                preview += f", ... (+{len(ids) - 60} more)"
            return f"Yes — found {row_count} matching ticket(s) for {subject}: {preview}."
        return f"Yes — found {row_count} matching row(s) for {subject}. Top row: {_format_row_kv(rows[0])}."

    # Ranking query (detect rank #1 and any ties cleanly)
    if plan.query_type == "ranking":
        label_col = columns[0]
        metric_cols = [c for c in columns[1:] if _is_number(rows[0].get(c))]
        metric_col = metric_cols[0] if metric_cols else (columns[1] if len(columns) > 1 else columns[0])

        top_metric = rows[0].get(metric_col)
        tied_top = [r for r in rows if r.get(metric_col) == top_metric]
        if len(tied_top) > 1:
            winners = ", ".join(str(r[label_col]) for r in tied_top)
            return (
                f"Tie at #1 for {subject}: {winners} "
                f"({metric_col}={_fmt_value(top_metric)}; {row_count} row(s) returned)."
            )

        top_desc = _format_row_kv(rows[0])
        runner_up = ""
        if row_count > 1:
            runner_up = f" Next: {_format_row_kv(rows[1])}."
        return f"Top result for {subject}: {top_desc}.{runner_up}"

    # Grouped aggregation / comparison
    if plan.query_type in ("grouped_aggregation", "comparison"):
        lines = [f"- {_format_row_kv(r)}" for r in rows[:25]]
        extra_note = f"\n(Showing first 25 of {row_count} groups.)" if row_count > 25 else ""
        return f"Breakdown for {subject} ({row_count} group(s)):\n" + "\n".join(lines) + extra_note

    # Record list (default)
    if "ticket_id" in columns:
        ids = [str(r["ticket_id"]) for r in rows]
        shown = ", ".join(ids[:60])
        if len(ids) > 60:
            shown += f", ... (+{len(ids) - 60} more in the results table)"
        return f"Found {row_count} ticket(s) for {subject}: {shown}."

    lines = [f"- {_format_row_kv(r)}" for r in rows[:20]]
    extra_note = f"\n(Showing first 20 of {row_count} rows.)" if row_count > 20 else ""
    return f"Found {row_count} row(s) for {subject}:\n" + "\n".join(lines) + extra_note
