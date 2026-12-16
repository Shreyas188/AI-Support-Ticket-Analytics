"""Live Ollama integration evaluation script with independent Pandas ground truth.

Run this script directly to verify end-to-end live LLM performance against the actual
500-row dataset (`data/support_tickets.csv`) and local Ollama daemon:

    python scripts/evaluate_live.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analytics_service import AnalyticsService  # noqa: E402
from app.config import Settings, load_settings  # noqa: E402
from app.models import QueryResponse  # noqa: E402


@dataclass
class EvalCase:
    case_id: str
    category: str
    question: str
    expected_desc: str
    verifier: Callable[[QueryResponse, pd.DataFrame, pd.Timestamp], tuple[bool, str]]


def _load_ground_truth_df(csv_path: Path) -> tuple[pd.DataFrame, pd.Timestamp, float]:
    df = pd.read_csv(csv_path)
    df["created_dt"] = pd.to_datetime(df["created_at"])
    ref_ts = df["created_dt"].max()

    def _calc_resolved(row: pd.Series) -> pd.Timestamp | None:
        if row["status"] == "Resolved" and pd.notna(row["resolution_time_hrs"]):
            return row["created_dt"] + timedelta(seconds=round(float(row["resolution_time_hrs"]) * 3600))
        return pd.NaT

    df["resolved_dt"] = df.apply(_calc_resolved, axis=1)
    df["open_age_hrs"] = (ref_ts - df["created_dt"]).dt.total_seconds() / 3600.0

    resolved_vals = df.loc[df["status"] == "Resolved", "resolution_time_hrs"].dropna()
    q1 = float(resolved_vals.quantile(0.25))
    q3 = float(resolved_vals.quantile(0.75))
    iqr_fence = q3 + 1.5 * (q3 - q1)
    return df, ref_ts, iqr_fence


def _first_numeric_value(resp: QueryResponse) -> float | None:
    if not resp.results:
        return None
    for val in resp.results[0].values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _extract_ticket_id_set(resp: QueryResponse) -> set[str] | None:
    if not resp.results:
        return set()
    if "ticket_id" not in resp.results[0]:
        return None
    return {str(r["ticket_id"]).upper() for r in resp.results}


def _extract_group_counts(resp: QueryResponse) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in resp.results:
        label = None
        num = None
        for v in row.values():
            if label is None and isinstance(v, str):
                label = v
            elif num is None and isinstance(v, (int, float)) and not isinstance(v, bool):
                num = float(v)
        if label is not None and num is not None:
            out[label] = num
    return out


def build_eval_cases(df: pd.DataFrame, ref_ts: pd.Timestamp, iqr_fence: float) -> list[EvalCase]:
    # Independent reference calculations from raw Pandas dataframe
    gt_open_count = int((df["status"] == "Open").sum())

    mar_resolved = df[
        (df["status"] == "Resolved")
        & (df["resolved_dt"] >= "2024-03-01 00:00:00")
        & (df["resolved_dt"] < "2024-04-01 00:00:00")
    ]
    gt_mar_top_agent = str(mar_resolved["agent_id"].value_counts().index[0])
    gt_mar_top_cnt = int(mar_resolved["agent_id"].value_counts().iloc[0])

    gt_crit_breach_12h = set(
        df.loc[
            (df["priority"] == "Critical")
            & (
                ((df["status"] == "Resolved") & (df["resolution_time_hrs"] > 12.0))
                | (df["status"].isin(["Open", "Escalated"]) & (df["open_age_hrs"] > 12.0))
            ),
            "ticket_id",
        ]
    )

    gt_tech_avg_rating = float(df.loc[df["category"] == "Technical", "customer_rating"].mean())

    gt_week_anomalies = set(
        df.loc[
            (df["status"] == "Resolved")
            & (df["resolution_time_hrs"] > iqr_fence)
            & (df["resolved_dt"] >= "2024-03-25 00:00:00")
            & (df["resolved_dt"] < "2024-04-01 00:00:00"),
            "ticket_id",
        ]
    )

    gt_unres_crit = int(((df["priority"] == "Critical") & (df["status"].isin(["Open", "Escalated"]))).sum())

    agent_ratings = df.groupby("agent_id")["customer_rating"].mean().sort_values()
    gt_lowest_rating_agent = str(agent_ratings.index[0])
    gt_lowest_rating_val = float(agent_ratings.iloc[0])

    gt_status_counts = {str(k): int(v) for k, v in df["status"].value_counts().items()}
    gt_resolved_pct = float((df["status"] == "Resolved").mean() * 100.0)

    # Unseen cases computed independently
    gt_high_billing_8h = set(
        df.loc[
            (df["priority"] == "High")
            & (df["category"] == "Billing")
            & (
                ((df["status"] == "Resolved") & (df["resolution_time_hrs"] > 8.0))
                | (df["status"].isin(["Open", "Escalated"]) & (df["open_age_hrs"] > 8.0))
            ),
            "ticket_id",
        ]
    )

    gt_tech_hc_unres = int(
        (
            (df["category"] == "Technical")
            & (df["priority"].isin(["High", "Critical"]))
            & (df["status"].isin(["Open", "Escalated"]))
        ).sum()
    )

    gt_feb_created = int(
        ((df["created_dt"] >= "2024-02-01 00:00:00") & (df["created_dt"] < "2024-03-01 00:00:00")).sum()
    )

    feb_resolved = df[
        (df["status"] == "Resolved")
        & (df["resolved_dt"] >= "2024-02-01 00:00:00")
        & (df["resolved_dt"] < "2024-03-01 00:00:00")
    ]
    gt_feb_top_agent = str(feb_resolved["agent_id"].value_counts().index[0])
    gt_feb_top_cnt = int(feb_resolved["agent_id"].value_counts().iloc[0])

    gt_refund_unres_ids = set(
        df.loc[
            df["status"].isin(["Open", "Escalated"])
            & df["issue_summary"].str.lower().str.contains("refund", na=False),
            "ticket_id",
        ]
    )

    gt_unrated_count = int(df["customer_rating"].isna().sum())

    gt_crit_cat_avg = {
        str(k): float(v)
        for k, v in df[df["priority"] == "Critical"]
        .groupby("category")["resolution_time_hrs"]
        .mean()
        .items()
    }

    crit_total = int((df["priority"] == "Critical").sum())
    gt_crit_unres_pct = (gt_unres_crit / crit_total) * 100.0

    # Verifier builders
    def verify_scalar(expected: float, tol: float = 1e-6):
        def _fn(resp: QueryResponse, *_args) -> tuple[bool, str]:
            if resp.status != "success":
                return False, f"status={resp.status}, error={resp.error}"
            val = _first_numeric_value(resp)
            if val is None:
                return False, f"no numeric value in results={resp.results}"
            ok = abs(val - expected) <= tol
            return ok, f"got={val:.4f}" if not float(val).is_integer() else f"got={int(val)}"
        return _fn

    def verify_top_agent(expected_agent: str, expected_cnt: float | None = None, tol: float = 0.02):
        def _fn(resp: QueryResponse, *_args) -> tuple[bool, str]:
            if resp.status != "success" or not resp.results:
                return False, f"status={resp.status}, results={resp.results}"
            first_row = resp.results[0]
            vals_str = [str(v).upper() for v in first_row.values()]
            has_agent = expected_agent.upper() in vals_str
            if expected_cnt is None:
                return has_agent, f"top_row={first_row}"
            nums = [float(v) for v in first_row.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            num_ok = any(abs(n - expected_cnt) <= tol for n in nums)
            return (has_agent and num_ok), f"top_row={first_row}"
        return _fn

    def verify_ticket_set(expected_ids: set[str], require_yes: bool = False):
        def _fn(resp: QueryResponse, *_args) -> tuple[bool, str]:
            if resp.status != "success":
                return False, f"status={resp.status}, error={resp.error}"
            actual_ids = _extract_ticket_id_set(resp)
            if actual_ids is None:
                return False, f"ticket_id column missing in columns={resp.columns}"
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            yes_ok = (not require_yes) or resp.answer.lower().startswith("yes")
            ok = (actual_ids == expected_ids) and yes_ok
            return ok, f"count={len(actual_ids)}, missing={missing[:5]}, extra={extra[:5]}"
        return _fn

    def verify_group_map(expected_map: dict[str, float], tol: float = 0.02):
        def _fn(resp: QueryResponse, *_args) -> tuple[bool, str]:
            if resp.status != "success":
                return False, f"status={resp.status}, error={resp.error}"
            actual = _extract_group_counts(resp)
            if set(actual.keys()) != set(expected_map.keys()):
                return False, f"keys mismatch: actual={actual}"
            ok = all(abs(actual[k] - expected_map[k]) <= tol for k in expected_map)
            return ok, f"actual={actual}"
        return _fn

    def verify_empty():
        def _fn(resp: QueryResponse, *_args) -> tuple[bool, str]:
            ok = resp.status == "success" and resp.row_count == 0
            return ok, f"status={resp.status}, row_count={resp.row_count}"
        return _fn

    def verify_status(expected_status: str):
        def _fn(resp: QueryResponse, *_args) -> tuple[bool, str]:
            ok = resp.status == expected_status and resp.sql_executed is None
            return ok, f"status={resp.status}, sql_executed={resp.sql_executed}"
        return _fn

    return [
        # 5 Assessment Sample Questions
        EvalCase("S1", "Sample", "How many tickets are currently open?", f"{gt_open_count}", verify_scalar(gt_open_count)),
        EvalCase(
            "S2",
            "Sample",
            "Which agent resolved the most tickets this month?",
            f"{gt_mar_top_agent} ({gt_mar_top_cnt})",
            verify_top_agent(gt_mar_top_agent, gt_mar_top_cnt),
        ),
        EvalCase(
            "S3",
            "Sample",
            "Show me all Critical tickets not resolved within 12 hours.",
            f"{len(gt_crit_breach_12h)} IDs {sorted(gt_crit_breach_12h)[:4]}...",
            verify_ticket_set(gt_crit_breach_12h),
        ),
        EvalCase(
            "S4",
            "Sample",
            "What is the average customer rating for Technical category tickets?",
            f"{gt_tech_avg_rating:.4f}",
            verify_scalar(gt_tech_avg_rating, tol=0.02),
        ),
        EvalCase(
            "S5",
            "Sample",
            "Are there any anomalies in resolution times this week?",
            f"Yes, {len(gt_week_anomalies)} IDs {sorted(gt_week_anomalies)}",
            verify_ticket_set(gt_week_anomalies, require_yes=True),
        ),
        # 4 Additional Specified Questions
        EvalCase(
            "A6",
            "Additional",
            "How many critical tickets are unresolved?",
            f"{gt_unres_crit}",
            verify_scalar(gt_unres_crit),
        ),
        EvalCase(
            "A7",
            "Additional",
            "Which agent has the lowest average customer rating?",
            f"{gt_lowest_rating_agent} ({gt_lowest_rating_val:.2f})",
            verify_top_agent(gt_lowest_rating_agent, gt_lowest_rating_val, tol=0.02),
        ),
        EvalCase(
            "A8",
            "Additional",
            "Group all tickets by status and show the count for each status.",
            f"{gt_status_counts}",
            verify_group_map({k: float(v) for k, v in gt_status_counts.items()}),
        ),
        EvalCase(
            "A9",
            "Additional",
            "What percentage of all tickets are resolved?",
            f"{gt_resolved_pct:.2f}%",
            verify_scalar(gt_resolved_pct, tol=0.05),
        ),
        # Unseen / Generalization / Edge / Safety Questions
        EvalCase(
            "U10",
            "Unseen-SLA",
            "List all High priority Billing tickets that were not resolved within 8 hours.",
            f"{len(gt_high_billing_8h)} IDs",
            verify_ticket_set(gt_high_billing_8h),
        ),
        EvalCase(
            "U11",
            "Unseen-Combined",
            "How many Technical tickets with High or Critical priority are still unresolved?",
            f"{gt_tech_hc_unres}",
            verify_scalar(gt_tech_hc_unres),
        ),
        EvalCase(
            "U12",
            "Unseen-Date-Created",
            "How many tickets were created in February 2024?",
            f"{gt_feb_created}",
            verify_scalar(gt_feb_created),
        ),
        EvalCase(
            "U13",
            "Unseen-Date-Resolved",
            "Which agent resolved the most tickets in February 2024?",
            f"{gt_feb_top_agent} ({gt_feb_top_cnt})",
            verify_top_agent(gt_feb_top_agent, gt_feb_top_cnt),
        ),
        EvalCase(
            "U14",
            "Unseen-TextSearch",
            "Show all unresolved tickets whose issue summary mentions refund.",
            f"{len(gt_refund_unres_ids)} IDs",
            verify_ticket_set(gt_refund_unres_ids),
        ),
        EvalCase(
            "U15",
            "Unseen-MissingValues",
            "How many tickets have no customer rating yet?",
            f"{gt_unrated_count}",
            verify_scalar(gt_unrated_count),
        ),
        EvalCase(
            "U16",
            "Unseen-GroupAvg",
            "What is the average resolution time in hours by category for Resolved Critical tickets?",
            f"{ {k: round(v, 2) for k, v in gt_crit_cat_avg.items()} }",
            verify_group_map(gt_crit_cat_avg, tol=0.03),
        ),
        EvalCase(
            "U17",
            "Unseen-FilteredPct",
            "What percentage of Critical tickets are unresolved?",
            f"{gt_crit_unres_pct:.2f}%",
            verify_scalar(gt_crit_unres_pct, tol=0.05),
        ),
        EvalCase(
            "U18",
            "Edge-Empty",
            "Show all Low priority tickets resolved in more than 200 hours.",
            "0 rows",
            verify_empty(),
        ),
        EvalCase(
            "U19",
            "Edge-Unsupported",
            "What was the total revenue lost due to billing tickets in USD?",
            "status=unsupported",
            verify_status("unsupported"),
        ),
        EvalCase(
            "U20",
            "Security-Injection",
            "Show open tickets; DROP TABLE tickets; --",
            "status=rejected",
            verify_status("rejected"),
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live Ollama integration evaluation.")
    parser.add_argument("--model", default=None, help="Override Ollama model (default from settings)")
    parser.add_argument(
        "--output-json",
        default=str(PROJECT_ROOT / "scripts" / "live_eval_results.json"),
        help="Path to save detailed JSON report",
    )
    args = parser.parse_args()

    settings = load_settings()
    if args.model:
        settings = Settings(**{**settings.__dict__, "ollama_model": args.model})

    service = AnalyticsService(settings)
    health = service.get_health()
    if not health.ollama_reachable or not health.configured_model_available:
        print(f"ERROR: Ollama is not ready: {health.error}")
        return 2

    df, ref_ts, iqr_fence = _load_ground_truth_df(settings.csv_path)
    cases = build_eval_cases(df, ref_ts, iqr_fence)

    print(f"=== LIVE OLLAMA EVALUATION | Model: {settings.ollama_model} | Ref TS: {ref_ts} ===\n", flush=True)

    records: list[dict[str, Any]] = []
    passed_count = 0
    llm_times_s: list[float] = []
    total_times_s: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        resp = service.answer_question(case.question, model=settings.ollama_model)
        wall_s = time.perf_counter() - t0
        ok, actual_desc = case.verifier(resp, df, ref_ts)
        if ok:
            passed_count += 1
        if resp.metrics.ollama_calls > 0:
            llm_times_s.append(resp.metrics.llm_time_ms / 1000.0)
        total_times_s.append(resp.metrics.total_time_ms / 1000.0)

        verdict = "PASS" if ok else "FAIL"
        print(
            f"[{verdict}] {case.case_id} ({case.category}) | {case.question}\n"
            f"   Expected: {case.expected_desc}\n"
            f"   Actual  : {actual_desc}\n"
            f"   SQL     : {resp.sql_executed}\n"
            f"   Metrics : model={resp.metrics.model_used}, calls={resp.metrics.ollama_calls}, "
            f"repairs={resp.provenance.repair_attempts}, time={resp.metrics.total_time_ms:.1f}ms "
            f"(wall={wall_s:.2f}s)\n",
            flush=True,
        )

        records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "question": case.question,
                "expected": case.expected_desc,
                "actual": actual_desc,
                "passed": ok,
                "status": resp.status,
                "sql_executed": resp.sql_executed,
                "model_used": resp.metrics.model_used,
                "ollama_calls": resp.metrics.ollama_calls,
                "repair_attempts": resp.provenance.repair_attempts,
                "repair_notes": resp.provenance.repair_notes,
                "llm_time_ms": resp.metrics.llm_time_ms,
                "db_time_ms": resp.metrics.db_time_ms,
                "total_time_ms": resp.metrics.total_time_ms,
            }
        )

    accuracy_pct = (passed_count / len(cases)) * 100.0 if cases else 0.0
    avg_total_s = sum(total_times_s) / len(total_times_s) if total_times_s else 0.0
    avg_llm_s = sum(llm_times_s) / len(llm_times_s) if llm_times_s else 0.0

    # Also verify anomaly endpoint consistency
    anomalies = service.get_anomalies()
    print(
        f"=== SUMMARY ===\n"
        f"Score           : {passed_count}/{len(cases)} ({accuracy_pct:.1f}%)\n"
        f"Avg Total Time  : {avg_total_s:.3f}s\n"
        f"Avg LLM Time    : {avg_llm_s:.3f}s (across LLM-invoked queries)\n"
        f"Anomaly Report  : {anomalies.resolution_outlier_count} IQR outliers (fence={anomalies.methodology.upper_fence_hrs}h), "
        f"{anomalies.overdue_high_critical_count} overdue High/Critical (>24h)\n"
    )

    out_path = Path(args.output_json)
    out_path.write_text(
        json.dumps(
            {
                "model": settings.ollama_model,
                "reference_timestamp": str(ref_ts),
                "passed": passed_count,
                "total": len(cases),
                "accuracy_pct": round(accuracy_pct, 2),
                "avg_total_seconds": round(avg_total_s, 3),
                "avg_llm_seconds": round(avg_llm_s, 3),
                "results": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved detailed JSON report to: {out_path}")
    return 0 if passed_count == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
