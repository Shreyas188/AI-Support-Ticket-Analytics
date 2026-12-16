"""FastAPI endpoint and mounted Gradio UI integration tests (mocked Ollama)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.analytics_service import AnalyticsService
from app.config import Settings
from app.main import create_app
from app.models import LLMQueryPlan
from app.ollama_client import OllamaHealth, OllamaUnavailableError

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = BASE_DIR / "data" / "support_tickets.csv"


def _build_test_client(tmp_path: Path, mount_ui: bool = True) -> tuple[TestClient, AnalyticsService]:
    settings = Settings(
        base_dir=BASE_DIR,
        csv_path=DATA_CSV,
        db_path=tmp_path / "api_test.db",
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
    svc = AnalyticsService(settings)
    svc.ollama.check_health = MagicMock(
        return_value=OllamaHealth(
            reachable=True,
            available_models=["qwen2.5-coder:7b"],
            configured_model_available=True,
        )
    )
    fastapi_app = create_app(settings=settings, analytics_service=svc, mount_ui=mount_ui)
    return TestClient(fastapi_app), svc


def test_health_summary_anomalies_and_ui_endpoints(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path, mount_ui=True)
    with client:
        h = client.get("/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["status"] == "healthy"
        assert h_body["database_ready"] is True
        assert h_body["total_tickets"] == 500
        assert h_body["reference_timestamp"] == "2024-03-30 18:06:00"

        s = client.get("/summary")
        assert s.status_code == 200
        s_body = s.json()
        assert s_body["status_counts"] == {"Resolved": 327, "Open": 111, "Escalated": 62}
        assert s_body["agent_count"] == 12

        a = client.get("/anomalies")
        assert a.status_code == 200
        a_body = a.json()
        assert a_body["resolution_outlier_count"] == 21
        assert a_body["overdue_high_critical_count"] == 80

        ui_resp = client.get("/ui")
        assert ui_resp.status_code == 200

        root_resp = client.get("/", follow_redirects=False)
        assert root_resp.status_code == 307
        assert root_resp.headers["location"] == "/ui"


def test_query_endpoint_validation_and_error_codes(tmp_path: Path) -> None:
    client, svc = _build_test_client(tmp_path, mount_ui=False)
    with client:
        # Blank question -> 422
        blank = client.post("/query", json={"question": "   "})
        assert blank.status_code == 422

        # SQL injection -> 400
        inj = client.post("/query", json={"question": "'; DROP TABLE tickets; --"})
        assert inj.status_code == 400
        assert inj.json()["status"] == "rejected"

        # Valid mocked query -> 200
        svc.ollama.generate_structured_plan = MagicMock(
            return_value=(
                LLMQueryPlan(
                    supported=True,
                    query_type="scalar_metric",
                    status_scope="open_only",
                    answer_subject="currently open tickets",
                    sql="SELECT COUNT(*) AS open_count FROM tickets_view WHERE status = 'Open'",
                ),
                85.0,
            )
        )
        ok = client.post("/query", json={"question": "How many tickets are currently open?"})
        assert ok.status_code == 200
        body = ok.json()
        assert body["status"] == "success"
        assert body["results"] == [{"open_count": 111}]
        assert body["metrics"]["ollama_calls"] == 1
        assert body["metrics"]["ollama_succeeded"] is True

        # Ollama unavailable -> 503 with structured JSON error
        svc.ollama.generate_structured_plan = MagicMock(
            side_effect=OllamaUnavailableError("Cannot connect to Ollama")
        )
        down = client.post("/query", json={"question": "How many tickets are currently open?"})
        assert down.status_code == 503
        down_body = down.json()
        assert down_body["status"] == "error"
        assert down_body["metrics"]["ollama_succeeded"] is False
