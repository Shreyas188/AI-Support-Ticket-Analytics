"""Pydantic schemas for data ingestion, LLM query planning, API contracts, and telemetry."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class IngestionAuditReport(BaseModel):
    """Audit summary produced during CSV validation and normalization."""

    total_raw_rows: int
    loaded_rows: int
    skipped_rows: int
    duplicate_ticket_ids: list[str] = Field(default_factory=list)
    invalid_timestamp_rows: int = 0
    invalid_numeric_fields: int = 0
    inconsistent_status_rows: int = 0
    warnings: list[str] = Field(default_factory=list)
    reference_timestamp: str
    reference_timestamp_source: str


class PriorityBaseline(BaseModel):
    """Per-priority resolution time statistics used for diagnostic context."""

    priority: str
    resolved_count: int
    q1_hrs: float
    median_hrs: float
    q3_hrs: float
    iqr_hrs: float
    priority_iqr_upper_fence_hrs: float


class ResolutionOutlierRecord(BaseModel):
    """A resolved ticket flagged for abnormally long resolution duration."""

    ticket_id: str
    created_at: str
    resolved_at: str
    category: str
    priority: str
    agent_id: str
    resolution_time_hrs: float
    global_iqr_upper_fence_hrs: float
    excess_over_fence_hrs: float
    priority_median_hrs: float | None = None
    multiple_of_priority_median: float | None = None
    exceeds_priority_iqr_fence: bool
    customer_rating: int | None = None
    issue_summary: str
    anomaly_reason: str


class OverdueHighCriticalRecord(BaseModel):
    """An unresolved High or Critical ticket older than 24 hours."""

    ticket_id: str
    created_at: str
    category: str
    priority: str
    status: str
    agent_id: str
    response_time_hrs: float | None = None
    elapsed_age_hrs: float
    hours_overdue_beyond_24h: float
    issue_summary: str
    anomaly_reason: str


class AnomalyMethodology(BaseModel):
    """Statistical definition and justification of the anomaly detectors."""

    resolution_outlier_method: str
    resolved_sample_size: int
    q1_hrs: float
    median_hrs: float
    q3_hrs: float
    iqr_hrs: float
    lower_fence_hrs: float
    upper_fence_hrs: float
    unresolved_sla_rule: str
    reference_timestamp: str
    justification: str


class AnomalyReport(BaseModel):
    """Full response returned by GET /anomalies and the UI Anomaly tab."""

    methodology: AnomalyMethodology
    priority_baselines: list[PriorityBaseline]
    resolution_outlier_count: int
    resolution_outliers: list[ResolutionOutlierRecord]
    overdue_high_critical_count: int
    overdue_high_critical_tickets: list[OverdueHighCriticalRecord]
    overdue_by_priority: dict[str, int]
    overdue_by_status: dict[str, int]
    execution_time_ms: float = 0.0


class LLMQueryPlan(BaseModel):
    """Structured output enforced on the Ollama LLM via JSON schema."""

    supported: bool = Field(
        description="True if the question can be answered from tickets_view; False only for out-of-domain questions."
    )
    query_type: Literal[
        "scalar_metric",
        "ranking",
        "record_list",
        "grouped_aggregation",
        "percentage",
        "yes_no_with_evidence",
        "comparison",
    ] = Field(
        description="Analytical shape: scalar_metric (single count/avg), ranking (top/lowest entity), record_list (ticket rows), grouped_aggregation (GROUP BY counts/avgs), percentage (ratio*100), yes_no_with_evidence (are there any...), comparison."
    )
    status_scope: Literal[
        "all",
        "open_only",
        "escalated_only",
        "unresolved",
        "resolved_only",
        "mixed_sla",
    ] = Field(
        default="all",
        description="Population scope: open_only, escalated_only, unresolved (Open+Escalated), resolved_only, mixed_sla (both Resolved duration and Open/Escalated age), or all.",
    )
    uses_resolution_time_window: bool = Field(
        default=False,
        description="True if filtering when tickets were resolved or resolution-time anomalies in a time window.",
    )
    is_deadline_breach_query: bool = Field(
        default=False,
        description="True if checking tickets not resolved within N hours / exceeding an SLA threshold.",
    )
    answer_subject: str = Field(
        description="Short noun phrase describing what the query measures, e.g. 'currently open tickets'."
    )
    sql: str = Field(
        default="",
        description="Valid read-only SQLite SELECT query against tickets_view when supported=true; empty string when supported=false.",
    )
    unsupported_reason: str = Field(
        default="",
        description="Explanation when supported=false; empty string when supported=true.",
    )


class ExecutionMetrics(BaseModel):
    """Real wall-clock timing and Ollama execution telemetry via perf_counter."""

    llm_time_ms: float
    db_time_ms: float
    total_time_ms: float
    ollama_calls: int
    model_used: str
    ollama_succeeded: bool


class QueryProvenance(BaseModel):
    """Transparent metadata explaining how the query was interpreted and validated."""

    reference_timestamp: str
    iqr_upper_fence_hrs: float
    repair_attempts: int
    validation_checks: list[str] = Field(default_factory=list)
    repair_notes: list[str] = Field(default_factory=list)
    query_type: str
    status_scope: str
    answer_synthesis_mode: str = "deterministic_grounded"


class QueryRequest(BaseModel):
    """Incoming payload for POST /query."""

    question: str = Field(..., min_length=1, max_length=1000)
    model: str | None = Field(default=None, max_length=128)


class QueryResponse(BaseModel):
    """Structured response for POST /query."""

    question: str
    status: Literal["success", "unsupported", "rejected", "error"]
    answer: str
    sql_executed: str | None = None
    results: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    columns: list[str] = Field(default_factory=list)
    error: str | None = None
    provenance: QueryProvenance
    metrics: ExecutionMetrics


class AgentSummaryRow(BaseModel):
    """Per-agent summary metrics displayed in GET /summary and the UI."""

    agent_id: str
    total_tickets: int
    resolved_tickets: int
    open_tickets: int
    escalated_tickets: int
    avg_resolution_time_hrs: float | None = None
    avg_customer_rating: float | None = None


class DatasetSummary(BaseModel):
    """Aggregate dataset overview for GET /summary and UI cards."""

    total_tickets: int
    reference_timestamp: str
    created_at_min: str
    created_at_max: str
    resolved_at_max: str | None = None
    iqr_upper_fence_hrs: float
    status_counts: dict[str, int]
    priority_counts: dict[str, int]
    category_counts: dict[str, int]
    avg_response_time_hrs: float | None = None
    avg_resolution_time_hrs: float | None = None
    avg_customer_rating: float | None = None
    rated_ticket_count: int
    agent_count: int
    agent_leaderboard: list[AgentSummaryRow]
    ingestion_audit: IngestionAuditReport


class HealthResponse(BaseModel):
    """Structured response for GET /health."""

    status: Literal["healthy", "degraded"]
    database_ready: bool
    total_tickets: int
    reference_timestamp: str
    ollama_reachable: bool
    configured_model: str
    available_models: list[str] = Field(default_factory=list)
    configured_model_available: bool
    error: str | None = None
