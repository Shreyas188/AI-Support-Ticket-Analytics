"""FastAPI application and mounted Gradio UI entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse

from app.analytics_service import AnalyticsService
from app.config import Settings, load_settings
from app.models import (
    AnomalyReport,
    DatasetSummary,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from app.ui import CUSTOM_CSS, UI_JS, UI_THEME, build_ui


def create_app(
    settings: Settings | None = None,
    analytics_service: AnalyticsService | None = None,
    mount_ui: bool = True,
) -> FastAPI:
    """Construct the FastAPI app with REST endpoints and optional Gradio UI mount."""
    active_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if getattr(fastapi_app.state, "analytics_service", None) is None:
            fastapi_app.state.analytics_service = analytics_service or AnalyticsService(active_settings)
        yield

    fastapi_app = FastAPI(
        title="Customer Support Ticket Analytics AI",
        description=(
            "End-to-end local LLM-powered analytics, semantic SQL validation, "
            "and statistical anomaly detection over support tickets."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    if analytics_service is not None:
        fastapi_app.state.analytics_service = analytics_service

    def get_service() -> AnalyticsService:
        svc = getattr(fastapi_app.state, "analytics_service", None)
        if svc is None:
            svc = analytics_service or AnalyticsService(active_settings)
            fastapi_app.state.analytics_service = svc
        return svc

    @fastapi_app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/ui", status_code=307)

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        try:
            return get_service().get_health()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Health check failed: {exc}") from exc

    @fastapi_app.get("/summary", response_model=DatasetSummary, tags=["Analytics"])
    def dataset_summary() -> DatasetSummary:
        try:
            return get_service().get_summary()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to compute dataset summary: {exc}") from exc

    @fastapi_app.get("/anomalies", response_model=AnomalyReport, tags=["Analytics"])
    def anomaly_report() -> AnomalyReport:
        try:
            return get_service().get_anomalies()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {exc}") from exc

    @fastapi_app.post("/query", response_model=QueryResponse, tags=["Natural Language Query"])
    def query_tickets(payload: QueryRequest):
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question must not be blank.")

        result = get_service().answer_question(question=question, model=payload.model)
        if result.status == "rejected":
            return JSONResponse(status_code=400, content=result.model_dump())
        if result.status == "error" and not result.metrics.ollama_succeeded:
            return JSONResponse(status_code=503, content=result.model_dump())
        if result.status == "error":
            return JSONResponse(status_code=500, content=result.model_dump())
        return result

    if mount_ui:
        blocks = build_ui(get_service)
        fastapi_app = gr.mount_gradio_app(
            fastapi_app,
            blocks,
            path="/ui",
            theme=UI_THEME,
            css=CUSTOM_CSS,
            js=UI_JS,
        )

    return fastapi_app


app = create_app()
