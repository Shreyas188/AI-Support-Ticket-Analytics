"""End-to-end analytics orchestrator connecting ingestion, SQLite, Ollama, validation, and telemetry."""

from __future__ import annotations

import time
from typing import Any

from app.anomaly import detect_anomalies
from app.config import Settings
from app.database import DatabaseQueryError, TicketDatabase
from app.answer_formatter import format_grounded_answer
from app.ingestion import IngestedDataset, ReferenceDates, load_and_validate_csv
from app.models import (
    AnomalyReport,
    DatasetSummary,
    ExecutionMetrics,
    HealthResponse,
    LLMQueryPlan,
    QueryProvenance,
    QueryResponse,
)
from app.ollama_client import OllamaClient, OllamaInferenceError, OllamaUnavailableError
from app.query_validator import (
    check_user_input_safety,
    validate_sql_safety,
    validate_sql_semantics,
)


def build_system_prompt(ref: ReferenceDates, sample_categories: list[str], sample_priorities: list[str], sample_statuses: list[str]) -> str:
    """Build schema-aware, reference-date-grounded system instructions without hardcoded query answers."""
    return (
        "You are a precision SQLite data analyst for a customer support ticket database.\n"
        "Translate the user's natural-language question into a single read-only SQLite SELECT query against `tickets_view`.\n\n"
        "SCHEMA (`tickets_view`):\n"
        "- ticket_id (TEXT): unique ID e.g. 'TKT-001'\n"
        "- created_at (TEXT): creation timestamp 'YYYY-MM-DD HH:MM:SS'\n"
        "- resolved_at (TEXT or NULL): resolution timestamp 'YYYY-MM-DD HH:MM:SS' for Resolved tickets; NULL if unresolved\n"
        f"- category (TEXT): {', '.join(repr(c) for c in sample_categories)}\n"
        f"- priority (TEXT): {', '.join(repr(p) for p in sample_priorities)}\n"
        f"- status (TEXT): {', '.join(repr(s) for s in sample_statuses)}\n"
        "- is_resolved (INTEGER): 1 if status = 'Resolved', else 0\n"
        "- is_unresolved (INTEGER): 1 if status IN ('Open', 'Escalated'), else 0\n"
        "- response_time_hrs (REAL): hours from creation to first agent response\n"
        "- resolution_time_hrs (REAL or NULL): completed resolution duration in hours (NULL if unresolved)\n"
        f"- open_age_hrs (REAL or NULL): elapsed hours from created_at to reference_timestamp '{ref.reference_timestamp}' for unresolved ('Open'/'Escalated') tickets ONLY (NULL if Resolved)\n"
        "- effective_elapsed_hrs (REAL): resolution_time_hrs when Resolved, else open_age_hrs when Open or Escalated\n"
        f"- is_resolution_outlier (INTEGER): 1 if Resolved AND resolution_time_hrs > {ref.iqr_upper_fence_hrs:.2f} (Tukey Q3 + 1.5*IQR upper fence), else 0\n"
        "- agent_id (TEXT): assigned agent e.g. 'AGT-01'..'AGT-12'\n"
        "- customer_rating (INTEGER or NULL): satisfaction score 1..5 (NULL if unresolved)\n"
        "- issue_summary (TEXT): issue description (use LOWER(issue_summary) LIKE '%term%' for keyword search)\n\n"
        f"HISTORICAL REFERENCE TIMESTAMP: '{ref.reference_timestamp}'\n"
        "NEVER use SQLite DATE('now'), DATETIME('now'), or CURRENT_TIMESTAMP. Always use half-open bounds `col >= start AND col < end` (never `BETWEEN`):\n"
        f"- today: >= '{ref.today_start}' AND < '{ref.today_end}'\n"
        f"- this week (ISO week Mon-Sun): >= '{ref.this_week_start}' AND < '{ref.this_week_end}'\n"
        f"- last 7 days: >= '{ref.last_7d_start}' AND <= '{ref.reference_timestamp}'\n"
        f"- this month (calendar month): >= '{ref.this_month_start}' AND < '{ref.this_month_end}'\n"
        f"- last month: >= '{ref.last_month_start}' AND < '{ref.last_month_end}'\n\n"
        "BUSINESS LOGIC RULES:\n"
        "1. Open vs Unresolved: 'open' means strictly status = 'Open'. 'unresolved' / 'not resolved' / 'pending' means BOTH 'Open' and 'Escalated' (is_unresolved = 1).\n"
        "2. Deadline Breaches ('not resolved within N hours' / 'exceeded N hours'): MUST cover BOTH completed tickets with resolution_time_hrs > N AND unresolved (Open + Escalated) tickets with open_age_hrs > N. Filter with `effective_elapsed_hrs > N` alone and do NOT add `is_unresolved = 1` or `status = ...` (since `effective_elapsed_hrs` already covers all 3 statuses appropriately). NEVER apply open_age_hrs to Resolved tickets. Always parenthesize OR clauses inside AND.\n"
        "3. Resolution vs Creation Timestamps: When asked about tickets resolved in a period or resolution-time anomalies in a period, filter on `resolved_at` (with status = 'Resolved'). Only filter on `created_at` when asked about tickets created/opened in a period.\n"
        "4. No timestamp string subtraction: NEVER write `a - b` on timestamp columns/strings; use `open_age_hrs`, `effective_elapsed_hrs`, `resolution_time_hrs`, or `julianday(...)`.\n"
        "5. Percentages: Always use float arithmetic `ROUND(100.0 * SUM(CASE WHEN <numerator_cond> THEN 1 ELSE 0 END) / COUNT(*), 2)`. Put any subset population scope (e.g. 'of Critical tickets') in `WHERE`, and put ONLY the target condition inside `CASE WHEN` (do not filter out the denominator with `WHERE <numerator_cond>`).\n"
        "6. Complete lists, evidence & exact rankings: Do NOT add LIMIT on list queries unless the user explicitly requested a Top-N number. For questions asking 'Are there any ...?' (`yes_no_with_evidence`), select ticket-level evidence rows including `ticket_id` (NOT `SELECT COUNT(*)`). For rankings (most/lowest/highest), include grouped rows ordered by exact unrounded aggregate (`ORDER BY metric DESC/ASC`).\n"
        "7. Anomalies: Resolution time anomalies use `is_resolution_outlier = 1` (Tukey IQR fence > "
        f"{ref.iqr_upper_fence_hrs:.2f} hrs). Unresolved High/Critical overdue anomalies use `is_unresolved = 1 AND priority IN ('High', 'Critical') AND open_age_hrs > 24`.\n"
        "8. JSON Output Fields:\n"
        "   - Set `supported = true` and provide a valid SQLite SELECT query in `sql` for ANY question answerable using `tickets_view` columns.\n"
        "   - Choose `query_type` accurately: `scalar_metric` (single number/avg/count), `ranking` (which agent/category has most/lowest), `record_list` (list/show tickets), `grouped_aggregation` (group by breakdown), `percentage` (ratio * 100), `yes_no_with_evidence` (are there any... returning ticket rows), or `comparison`.\n"
        "   - ONLY set `supported = false` (and `sql = \"\"`, with `unsupported_reason`) when the question requires data NOT in `tickets_view` (e.g., revenue in dollars, weather, customer email/names, future predictions)."
    )


class AnalyticsService:
    """Shared business service powering both FastAPI endpoints and the Gradio UI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ingested: IngestedDataset = load_and_validate_csv(
            csv_path=settings.csv_path,
            reference_timestamp_cfg=settings.reference_timestamp,
        )
        self.db = TicketDatabase(settings.db_path)
        self.db.initialize(self.ingested)
        self.anomaly_report: AnomalyReport = detect_anomalies(
            df=self.ingested.df,
            reference_timestamp=self.ingested.reference_dates.reference_timestamp,
        )
        self.ollama = OllamaClient(
            base_url=settings.ollama_base_url,
            default_model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
        )

        df = self.ingested.df
        self._system_prompt = build_system_prompt(
            ref=self.ingested.reference_dates,
            sample_categories=sorted(df["category"].dropna().unique().tolist()),
            sample_priorities=["Low", "Medium", "High", "Critical"],
            sample_statuses=["Open", "Resolved", "Escalated"],
        )

    def get_health(self) -> HealthResponse:
        """Return database readiness, dataset metadata, and live Ollama health."""
        summary = self.db.get_summary()
        ollama_health = self.ollama.check_health(self.settings.ollama_model)
        overall_status = "healthy" if (ollama_health.reachable and ollama_health.configured_model_available) else "degraded"
        return HealthResponse(
            status=overall_status,
            database_ready=True,
            total_tickets=summary.total_tickets,
            reference_timestamp=summary.reference_timestamp,
            ollama_reachable=ollama_health.reachable,
            configured_model=self.settings.ollama_model,
            available_models=ollama_health.available_models,
            configured_model_available=ollama_health.configured_model_available,
            error=ollama_health.error,
        )

    def get_summary(self) -> DatasetSummary:
        """Return aggregate dataset metrics and ingestion audit."""
        return self.db.get_summary()

    def get_anomalies(self) -> AnomalyReport:
        """Return statistical IQR outliers and >24h unresolved High/Critical tickets."""
        return self.anomaly_report

    def answer_question(self, question: str, model: str | None = None) -> QueryResponse:
        """Execute a natural-language analytics question through the live LLM + SQLite pipeline."""
        total_t0 = time.perf_counter()
        target_model = (model or self.settings.ollama_model).strip() or self.settings.ollama_model
        ref_dates = self.ingested.reference_dates

        llm_time_ms = 0.0
        db_time_ms = 0.0
        ollama_calls = 0
        ollama_succeeded = False
        repair_attempts = 0
        validation_checks: list[str] = []
        repair_notes: list[str] = []

        # Stage 1: Input safety validation
        input_check = check_user_input_safety(question)
        validation_checks.extend(input_check.checks_passed)
        if not input_check.ok:
            total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
            return QueryResponse(
                question=question,
                status="rejected",
                answer=input_check.error or "Query rejected by security policy.",
                error=input_check.error,
                provenance=QueryProvenance(
                    reference_timestamp=ref_dates.reference_timestamp,
                    iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                    repair_attempts=0,
                    validation_checks=["input_safety_failed"],
                    query_type="rejected",
                    status_scope="none",
                ),
                metrics=ExecutionMetrics(
                    llm_time_ms=0.0,
                    db_time_ms=0.0,
                    total_time_ms=total_ms,
                    ollama_calls=0,
                    model_used=target_model,
                    ollama_succeeded=False,
                ),
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": question.strip()},
        ]

        plan: LLMQueryPlan | None = None
        last_error: str | None = None
        columns: list[str] = []
        rows: list[dict[str, Any]] = []
        executed_sql: str | None = None

        max_attempts = 1 + self.settings.max_repair_attempts
        for attempt_idx in range(max_attempts):
            try:
                plan, call_ms = self.ollama.generate_structured_plan(messages=messages, model=target_model)
                llm_time_ms = round(llm_time_ms + call_ms, 3)
                ollama_calls += 1
                ollama_succeeded = True
            except OllamaUnavailableError as exc:
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="error",
                    answer=f"LLM service unavailable: {exc}",
                    error=str(exc),
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks,
                        repair_notes=repair_notes,
                        query_type="error",
                        status_scope="none",
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=False,
                    ),
                )
            except OllamaInferenceError as exc:
                last_error = str(exc)
                if attempt_idx < max_attempts - 1:
                    repair_attempts += 1
                    repair_notes.append(f"Attempt {attempt_idx + 1} inference error: {last_error}")
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your previous output could not be parsed ({last_error}). Return strictly valid JSON matching the schema.",
                        }
                    )
                    continue
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="error",
                    answer=f"Failed to obtain valid structured output from {target_model}: {last_error}",
                    error=last_error,
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks,
                        repair_notes=repair_notes,
                        query_type="error",
                        status_scope="none",
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=False,
                    ),
                )

            # Unsupported question explicitly flagged by LLM
            if not plan.supported:
                reason = plan.unsupported_reason.strip() or (
                    "This question cannot be answered from the available support ticket dataset schema."
                )
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="unsupported",
                    answer=reason,
                    sql_executed=None,
                    results=[],
                    row_count=0,
                    columns=[],
                    error=reason,
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks + ["llm_marked_unsupported"],
                        repair_notes=repair_notes,
                        query_type="unsupported",
                        status_scope=plan.status_scope,
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=ollama_succeeded,
                    ),
                )

            if not (plan.sql or "").strip():
                last_error = "Model marked supported=true but returned empty SQL."
                if attempt_idx < max_attempts - 1:
                    repair_attempts += 1
                    repair_notes.append(f"Attempt {attempt_idx + 1} empty SQL: {last_error}")
                    messages.append({"role": "assistant", "content": plan.model_dump_json()})
                    messages.append(
                        {
                            "role": "user",
                            "content": "You set supported=true but left `sql` empty. Provide a valid read-only SQLite SELECT query against `tickets_view` in `sql`.",
                        }
                    )
                    continue
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="error",
                    answer=f"Failed to generate SQL: {last_error}",
                    error=last_error,
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks + ["empty_sql_failed"],
                        repair_notes=repair_notes,
                        query_type=plan.query_type,
                        status_scope=plan.status_scope,
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=ollama_succeeded,
                    ),
                )

            # Stage 2: Read-only SQL safety validation
            safety = validate_sql_safety(plan.sql)
            if not safety.ok or not safety.sql:
                last_error = safety.error or "SQL failed read-only safety validation."
                if attempt_idx < max_attempts - 1:
                    repair_attempts += 1
                    repair_notes.append(f"Attempt {attempt_idx + 1} safety failure: {last_error}")
                    messages.append({"role": "assistant", "content": plan.model_dump_json()})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Safety check rejected your SQL: {last_error}\nGenerate a safe read-only SELECT query on `tickets_view`.",
                        }
                    )
                    continue
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="rejected",
                    answer=f"Generated SQL was rejected by safety policy: {last_error}",
                    sql_executed=plan.sql,
                    error=last_error,
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks + ["sql_safety_failed"],
                        repair_notes=repair_notes,
                        query_type=plan.query_type,
                        status_scope=plan.status_scope,
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=ollama_succeeded,
                    ),
                )

            # Stage 3: Semantic business-logic validation
            semantic = validate_sql_semantics(question=question, plan=plan, safe_sql=safety.sql)
            if not semantic.ok or not semantic.sql:
                last_error = semantic.error or "SQL failed semantic validation."
                if attempt_idx < max_attempts - 1:
                    repair_attempts += 1
                    repair_notes.append(f"Attempt {attempt_idx + 1} semantic repair: {last_error}")
                    messages.append({"role": "assistant", "content": plan.model_dump_json()})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Fix this semantic issue in your SQL: {last_error}\nReturn corrected JSON.",
                        }
                    )
                    continue
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="error",
                    answer=f"Generated SQL failed semantic validation after retries: {last_error}",
                    sql_executed=safety.sql,
                    error=last_error,
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks + list(safety.checks_passed) + ["semantic_validation_failed"],
                        repair_notes=repair_notes,
                        query_type=plan.query_type,
                        status_scope=plan.status_scope,
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=ollama_succeeded,
                    ),
                )

            # Stage 4: Read-only SQLite execution
            try:
                columns, rows, exec_ms = self.db.execute_readonly_query(
                    semantic.sql,
                    max_rows=self.settings.max_result_rows,
                )
                db_time_ms = round(db_time_ms + exec_ms, 3)
                executed_sql = semantic.sql
                validation_checks.extend(safety.checks_passed)
                validation_checks.extend(semantic.checks_passed)
                validation_checks.append("sqlite_readonly_execution_passed")
                break
            except DatabaseQueryError as exc:
                last_error = str(exc)
                if attempt_idx < max_attempts - 1:
                    repair_attempts += 1
                    repair_notes.append(f"Attempt {attempt_idx + 1} SQLite error: {last_error}")
                    messages.append({"role": "assistant", "content": plan.model_dump_json()})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"SQLite execution failed with error: {last_error}\nFix the SQL query and return valid JSON.",
                        }
                    )
                    continue
                total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
                return QueryResponse(
                    question=question,
                    status="error",
                    answer=f"Database execution failed after retries: {last_error}",
                    sql_executed=semantic.sql,
                    error=last_error,
                    provenance=QueryProvenance(
                        reference_timestamp=ref_dates.reference_timestamp,
                        iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                        repair_attempts=repair_attempts,
                        validation_checks=validation_checks + list(safety.checks_passed) + list(semantic.checks_passed),
                        repair_notes=repair_notes,
                        query_type=plan.query_type,
                        status_scope=plan.status_scope,
                    ),
                    metrics=ExecutionMetrics(
                        llm_time_ms=llm_time_ms,
                        db_time_ms=db_time_ms,
                        total_time_ms=total_ms,
                        ollama_calls=ollama_calls,
                        model_used=target_model,
                        ollama_succeeded=ollama_succeeded,
                    ),
                )

        assert plan is not None and executed_sql is not None
        synthesis_mode = "deterministic_grounded"
        if self.settings.enable_llm_answer_synthesis:
            try:
                answer_text, synth_ms = self.ollama.synthesize_answer(
                    question=question,
                    sql_executed=executed_sql,
                    rows=rows,
                    model=target_model,
                )
                llm_time_ms = round(llm_time_ms + synth_ms, 3)
                ollama_calls += 1
                synthesis_mode = "llm_synthesized"
            except OllamaInferenceError:
                answer_text = format_grounded_answer(plan=plan, columns=columns, rows=rows)
        else:
            answer_text = format_grounded_answer(plan=plan, columns=columns, rows=rows)

        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 3)
        return QueryResponse(
            question=question,
            status="success",
            answer=answer_text,
            sql_executed=executed_sql,
            results=rows,
            row_count=len(rows),
            columns=columns,
            error=None,
            provenance=QueryProvenance(
                reference_timestamp=ref_dates.reference_timestamp,
                iqr_upper_fence_hrs=round(ref_dates.iqr_upper_fence_hrs, 2),
                repair_attempts=repair_attempts,
                validation_checks=validation_checks,
                repair_notes=repair_notes,
                query_type=plan.query_type,
                status_scope=plan.status_scope,
                answer_synthesis_mode=synthesis_mode,
            ),
            metrics=ExecutionMetrics(
                llm_time_ms=llm_time_ms,
                db_time_ms=db_time_ms,
                total_time_ms=total_ms,
                ollama_calls=ollama_calls,
                model_used=target_model,
                ollama_succeeded=ollama_succeeded,
            ),
        )
