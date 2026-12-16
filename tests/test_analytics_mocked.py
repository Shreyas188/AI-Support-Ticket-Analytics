"""Mocked-LLM and database integration tests for AnalyticsService orchestration and recovery."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.analytics_service import AnalyticsService
from app.config import Settings
from app.database import DatabaseQueryError
from app.models import LLMQueryPlan
from app.ollama_client import OllamaUnavailableError

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = BASE_DIR / "data" / "support_tickets.csv"


def _make_service(tmp_path: Path) -> AnalyticsService:
    settings = Settings(
        base_dir=BASE_DIR,
        csv_path=DATA_CSV,
        db_path=tmp_path / "tickets.db",
        reference_timestamp="auto",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="qwen2.5-coder:7b",
        ollama_timeout_seconds=10.0,
        ollama_keep_alive="5m",
        max_repair_attempts=2,
        max_result_rows=1000,
        api_host="127.0.0.1",
        api_port=8000,
        enable_llm_answer_synthesis=False,
    )
    return AnalyticsService(settings)


def test_readonly_sqlite_blocks_writes_at_engine_level(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    with pytest.raises(DatabaseQueryError):
        svc.db.execute_readonly_query("DELETE FROM tickets")


def test_mocked_semantic_repair_recovers_and_counts_calls(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    bad_plan = LLMQueryPlan(
        supported=True,
        query_type="scalar_metric",
        status_scope="open_only",
        answer_subject="unresolved critical tickets",
        sql="SELECT COUNT(*) AS cnt FROM tickets_view WHERE priority = 'Critical' AND status = 'Open'",
    )
    repaired_plan = LLMQueryPlan(
        supported=True,
        query_type="scalar_metric",
        status_scope="unresolved",
        answer_subject="unresolved critical tickets",
        sql="SELECT COUNT(*) AS cnt FROM tickets_view WHERE priority = 'Critical' AND is_unresolved = 1",
    )
    svc.ollama.generate_structured_plan = MagicMock(
        side_effect=[(bad_plan, 120.0), (repaired_plan, 95.0)]
    )

    resp = svc.answer_question("How many critical tickets are unresolved?")
    assert resp.status == "success"
    assert resp.results == [{"cnt": 31}]
    assert resp.metrics.ollama_calls == 2
    assert resp.metrics.ollama_succeeded is True
    assert resp.provenance.repair_attempts == 1
    assert "Escalated" in resp.provenance.repair_notes[0]
    assert "Open" in resp.provenance.repair_notes[0]


def test_mocked_sqlite_error_triggers_repair_loop(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    broken_sql_plan = LLMQueryPlan(
        supported=True,
        query_type="scalar_metric",
        answer_subject="open tickets",
        sql="SELECT COUNT(*) AS cnt FROM tickets_view WHERE nonexistent_col = 'Open'",
    )
    fixed_sql_plan = LLMQueryPlan(
        supported=True,
        query_type="scalar_metric",
        status_scope="open_only",
        answer_subject="open tickets",
        sql="SELECT COUNT(*) AS cnt FROM tickets_view WHERE status = 'Open'",
    )
    svc.ollama.generate_structured_plan = MagicMock(
        side_effect=[(broken_sql_plan, 50.0), (fixed_sql_plan, 60.0)]
    )

    resp = svc.answer_question("How many tickets are currently open?")
    assert resp.status == "success"
    assert resp.results == [{"cnt": 111}]
    assert resp.metrics.ollama_calls == 2
    assert resp.provenance.repair_attempts == 1


def test_mocked_empty_results_unsupported_and_ollama_down(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)

    # Empty result
    empty_plan = LLMQueryPlan(
        supported=True,
        query_type="record_list",
        answer_subject="critical tickets resolved in over 500 hours",
        sql="SELECT ticket_id FROM tickets_view WHERE priority = 'Critical' AND resolution_time_hrs > 500",
    )
    svc.ollama.generate_structured_plan = MagicMock(return_value=(empty_plan, 40.0))
    resp_empty = svc.answer_question("Show Critical tickets with resolution time over 500 hours.")
    assert resp_empty.status == "success"
    assert resp_empty.row_count == 0
    assert "No matching records" in resp_empty.answer

    # Unsupported
    unsup_plan = LLMQueryPlan(
        supported=False,
        unsupported_reason="Revenue data is not present in the support ticket schema.",
        query_type="scalar_metric",
        answer_subject="total revenue",
        sql="",
    )
    svc.ollama.generate_structured_plan = MagicMock(return_value=(unsup_plan, 35.0))
    resp_unsup = svc.answer_question("What was our Q1 SaaS revenue in USD?")
    assert resp_unsup.status == "unsupported"
    assert resp_unsup.sql_executed is None
    assert resp_unsup.metrics.ollama_calls == 1

    # Ollama offline
    svc.ollama.generate_structured_plan = MagicMock(
        side_effect=OllamaUnavailableError("Ollama service is unreachable")
    )
    resp_down = svc.answer_question("How many tickets are currently open?")
    assert resp_down.status == "error"
    assert resp_down.metrics.ollama_succeeded is False
    assert "unreachable" in (resp_down.error or "").lower()


def test_sql_injection_rejected_without_touching_db(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    resp = svc.answer_question("How many tickets?; DROP TABLE tickets; --")
    assert resp.status == "rejected"
    assert resp.sql_executed is None
    assert resp.metrics.ollama_calls == 0
    assert svc.get_summary().total_tickets == 500
