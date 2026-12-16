"""Modern dark-mode SaaS Gradio interface bound directly to the shared AnalyticsService."""

from __future__ import annotations

import html
import json
from typing import Any, Callable

import gradio as gr
import pandas as pd

from app.analytics_service import AnalyticsService

SAMPLE_QUESTIONS = [
    "How many tickets are currently open?",
    "Which agent resolved the most tickets this month?",
    "Show me all Critical tickets not resolved within 12 hours.",
    "What is the average customer rating for Technical category tickets?",
    "Are there any anomalies in resolution times this week?",
    "How many critical tickets are unresolved?",
    "Which agent has the lowest average customer rating?",
    "Group all tickets by status and show the count for each status.",
    "What percentage of all tickets are resolved?",
]

UI_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate,
    text_size=gr.themes.sizes.text_md,
    spacing_size=gr.themes.sizes.spacing_md,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
).set(
    body_background_fill="#080c17",
    body_background_fill_dark="#080c17",
    body_text_color="#e2e8f0",
    body_text_color_dark="#e2e8f0",
    body_text_color_subdued="#94a3b8",
    body_text_color_subdued_dark="#94a3b8",
    background_fill_primary="#10172a",
    background_fill_primary_dark="#10172a",
    background_fill_secondary="#141d35",
    background_fill_secondary_dark="#141d35",
    border_color_primary="#1e2947",
    border_color_primary_dark="#1e2947",
    border_color_accent="#6366f1",
    border_color_accent_dark="#6366f1",
    color_accent="#6366f1",
    color_accent_soft="rgba(99, 102, 241, 0.14)",
    color_accent_soft_dark="rgba(99, 102, 241, 0.16)",
    block_background_fill="#10172a",
    block_background_fill_dark="#10172a",
    block_border_color="#1e2947",
    block_border_color_dark="#1e2947",
    block_border_width="1px",
    block_label_background_fill="#141d35",
    block_label_background_fill_dark="#141d35",
    block_label_text_color="#cbd5e1",
    block_label_text_color_dark="#cbd5e1",
    block_title_text_color="#f8fafc",
    block_title_text_color_dark="#f8fafc",
    input_background_fill="#0b1120",
    input_background_fill_dark="#0b1120",
    input_border_color="#243154",
    input_border_color_dark="#243154",
    input_border_color_focus="#6366f1",
    input_border_color_focus_dark="#6366f1",
    input_placeholder_color="#64748b",
    input_placeholder_color_dark="#64748b",
    code_background_fill="#0b1120",
    code_background_fill_dark="#0b1120",
    button_primary_background_fill="#4f46e5",
    button_primary_background_fill_dark="#4f46e5",
    button_primary_background_fill_hover="#6366f1",
    button_primary_background_fill_hover_dark="#6366f1",
    button_primary_border_color="#6366f1",
    button_primary_border_color_dark="#6366f1",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#141d35",
    button_secondary_background_fill_dark="#141d35",
    button_secondary_background_fill_hover="#1d2847",
    button_secondary_background_fill_hover_dark="#1d2847",
    button_secondary_border_color="#2a375e",
    button_secondary_border_color_dark="#2a375e",
    button_secondary_text_color="#e2e8f0",
    button_secondary_text_color_dark="#e2e8f0",
    table_even_background_fill="#0d1426",
    table_even_background_fill_dark="#0d1426",
    table_odd_background_fill="#11192f",
    table_odd_background_fill_dark="#11192f",
    table_border_color="#1e2947",
    table_border_color_dark="#1e2947",
    table_row_focus="#1c2747",
    table_row_focus_dark="#1c2747",
    shadow_drop="0 8px 24px rgba(2, 6, 23, 0.35)",
    shadow_drop_lg="0 12px 32px rgba(2, 6, 23, 0.45)",
)

UI_JS = """
() => {
    document.documentElement.classList.add('dark');
    document.body.classList.add('dark');
}
"""

CUSTOM_CSS = """
:root, .dark {
    color-scheme: dark;
}
body, .gradio-container {
    background-color: #080c17 !important;
    color: #e2e8f0 !important;
}
.gradio-container {
    max-width: 1380px !important;
    margin: 0 auto !important;
    padding: 18px 24px 36px 24px !important;
}

/* Header Bar */
.saas-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    background: #10172a;
    border: 1px solid #1f2b4d;
    border-top: 2px solid #6366f1;
    border-radius: 14px;
    padding: 18px 22px;
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
    margin-bottom: 14px;
}
.saas-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}
.saas-logo {
    width: 42px;
    height: 42px;
    border-radius: 11px;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(129, 140, 248, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.saas-title {
    margin: 0;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.saas-subtitle {
    margin: 2px 0 0 0;
    font-size: 0.85rem;
    color: #94a3b8;
}
.saas-status-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: #141d35;
    border: 1px solid #253359;
    color: #cbd5e1;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}
.status-pill.ok {
    background: rgba(16, 185, 129, 0.1);
    border-color: rgba(16, 185, 129, 0.32);
    color: #6ee7b7;
}
.status-pill.warn {
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.35);
    color: #fcd34d;
}
.status-pill.err {
    background: rgba(239, 68, 68, 0.12);
    border-color: rgba(239, 68, 68, 0.35);
    color: #fca5a5;
}
.status-pill.accent {
    background: rgba(99, 102, 241, 0.12);
    border-color: rgba(139, 92, 246, 0.32);
    color: #c7d2fe;
}
.dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}
.dot.ok {
    background: #10b981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
}
.dot.warn {
    background: #f59e0b;
    box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
}
.dot.err {
    background: #ef4444;
    box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.22);
}

/* KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.kpi-card {
    background: #10172a;
    border: 1px solid #1e2947;
    border-radius: 12px;
    padding: 15px 17px;
    box-shadow: 0 6px 18px rgba(2, 6, 23, 0.3);
    transition: transform 0.18s ease, border-color 0.2s ease;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: #6366f1;
    opacity: 0.85;
}
.kpi-card.purple::before { background: #8b5cf6; }
.kpi-card.emerald::before { background: #10b981; }
.kpi-card.amber::before { background: #f59e0b; }
.kpi-card.rose::before { background: #ef4444; }
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: #334373;
}
.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
}
.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.kpi-meta {
    margin-top: 6px;
    font-size: 0.78rem;
    color: #94a3b8;
}

/* Tabs */
.tabs > .tab-nav {
    border-bottom: 1px solid #1e2947 !important;
    margin-bottom: 14px !important;
    gap: 6px !important;
}
.tabs > .tab-nav button {
    border-radius: 8px 8px 0 0 !important;
    padding: 10px 16px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    color: #94a3b8 !important;
    border: 1px solid transparent !important;
    transition: color 0.18s ease, background-color 0.18s ease !important;
}
.tabs > .tab-nav button:hover {
    color: #e2e8f0 !important;
    background: rgba(99, 102, 241, 0.08) !important;
}
.tabs > .tab-nav button.selected {
    color: #ffffff !important;
    background: #141d35 !important;
    border-color: #253359 #253359 transparent #253359 !important;
    box-shadow: inset 0 2px 0 #8b5cf6 !important;
}

/* Composer Card */
.composer-shell {
    background: #10172a !important;
    border: 1px solid #1f2b4d !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35) !important;
    margin-bottom: 12px !important;
}
.composer-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
}
.composer-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #f8fafc;
}
.composer-hint {
    font-size: 0.78rem;
    color: #94a3b8;
}
button.primary-btn {
    border-radius: 10px !important;
    font-weight: 600 !important;
    min-height: 42px !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.32) !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease, background-color 0.2s ease !important;
}
button.primary-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.42) !important;
}
button.ghost-btn {
    border-radius: 10px !important;
    font-weight: 500 !important;
    min-height: 42px !important;
    transition: background-color 0.2s ease, border-color 0.2s ease !important;
}

/* Animated Loading Card */
.loading-card {
    display: flex;
    align-items: center;
    gap: 14px;
    background: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 12px;
    padding: 14px 18px;
    margin: 8px 0 12px 0;
}
.spinner-ring {
    width: 22px;
    height: 22px;
    border: 2.5px solid rgba(165, 180, 252, 0.25);
    border-top-color: #818cf8;
    border-right-color: #a855f7;
    border-radius: 50%;
    animation: saas-spin 0.8s linear infinite;
    flex-shrink: 0;
}
@keyframes saas-spin {
    to { transform: rotate(360deg); }
}
.loading-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #e0e7ff;
}
.loading-sub {
    font-size: 0.78rem;
    color: #a5b4fc;
    margin-top: 2px;
}

/* Answer & Info Cards */
.saas-card {
    background: #10172a;
    border: 1px solid #1f2b4d;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.32);
    margin: 8px 0 12px 0;
}
.answer-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-bottom: 12px;
    border-bottom: 1px solid #1e2947;
    margin-bottom: 14px;
}
.answer-question {
    font-size: 0.86rem;
    color: #94a3b8;
    font-weight: 500;
}
.answer-badge {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 999px;
}
.badge-success { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.32); }
.badge-unsupported { background: rgba(245, 158, 11, 0.14); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.32); }
.badge-rejected, .badge-error { background: rgba(239, 68, 68, 0.14); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.32); }
.answer-body {
    font-size: 0.98rem;
    line-height: 1.65;
    color: #f8fafc;
}
.answer-body ul {
    margin: 8px 0 0 18px;
    padding: 0;
}
.answer-body li {
    margin-bottom: 4px;
}
.telemetry-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 8px;
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid #1e2947;
}
.telemetry-chip {
    background: #0b1120;
    border: 1px solid #1d2846;
    border-radius: 8px;
    padding: 8px 10px;
}
.telemetry-k {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
}
.telemetry-v {
    font-size: 0.84rem;
    font-weight: 600;
    color: #cbd5e1;
    font-family: "JetBrains Mono", Consolas, monospace;
    margin-top: 2px;
}

/* Alert Banner */
.alert-card {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    border-radius: 12px;
    padding: 13px 16px;
    margin: 8px 0 10px 0;
    font-size: 0.88rem;
}
.alert-card.error {
    background: rgba(239, 68, 68, 0.1);
    border: 1px solid rgba(239, 68, 68, 0.35);
    color: #fecaca;
}
.alert-card.warn {
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #fde68a;
}

/* Methodology / Audit Grid */
.info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-top: 12px;
}
.info-tile {
    background: #0b1120;
    border: 1px solid #1d2846;
    border-radius: 10px;
    padding: 12px 14px;
}
.info-tile-title {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #a5b4fc;
    margin-bottom: 6px;
}
.info-tile-body {
    font-size: 0.84rem;
    color: #cbd5e1;
    line-height: 1.5;
}

/* Accordions & Charts */
.accordion {
    background: #10172a !important;
    border: 1px solid #1e2947 !important;
    border-radius: 12px !important;
}
.section-heading {
    font-size: 0.95rem;
    font-weight: 600;
    color: #f8fafc;
    margin: 8px 0 6px 0;
}
"""


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _render_header_html(service: AnalyticsService) -> tuple[str, list[str], str]:
    health = service.get_health()
    summary = service.get_summary()
    models = health.available_models or [health.configured_model]
    default_model = health.configured_model if health.configured_model in models else models[0]

    sys_cls = "ok" if health.status == "healthy" else "warn"
    sys_label = "System Healthy" if health.status == "healthy" else "System Degraded"

    if health.ollama_reachable and health.configured_model_available:
        ollama_cls = "ok"
        ollama_label = f"Ollama Connected ({len(models)} model{'s' if len(models) != 1 else ''})"
    elif health.ollama_reachable:
        ollama_cls = "warn"
        ollama_label = f"Ollama Up · Model Missing"
    else:
        ollama_cls = "err"
        ollama_label = "Ollama Offline"

    html_block = f"""
    <div class="saas-header">
        <div class="saas-brand">
            <div class="saas-logo" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#818cf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 3v18h18"></path>
                    <path d="M18 9l-5 5-4-4-3 3"></path>
                </svg>
            </div>
            <div>
                <h1 class="saas-title">SupportLens AI — Ticket Analytics &amp; Anomaly Suite</h1>
                <p class="saas-subtitle">Local Ollama NL-to-SQL Engine · Semantic Validation · Read-Only SQLite &amp; Statistical Monitoring</p>
            </div>
        </div>
        <div class="saas-status-group">
            <span class="status-pill {sys_cls}"><span class="dot {sys_cls}"></span>{_esc(sys_label)}</span>
            <span class="status-pill {ollama_cls}"><span class="dot {ollama_cls}"></span>{_esc(ollama_label)}</span>
            <span class="status-pill accent">Model: {_esc(default_model)}</span>
            <span class="status-pill">Ref Anchor: {_esc(summary.reference_timestamp)}</span>
        </div>
    </div>
    """
    return html_block, models, default_model


def _render_kpi_strip_html(service: AnalyticsService) -> str:
    summary = service.get_summary()
    anomalies = service.get_anomalies()

    total = summary.total_tickets
    resolved = summary.status_counts.get("Resolved", 0)
    open_cnt = summary.status_counts.get("Open", 0)
    esc_cnt = summary.status_counts.get("Escalated", 0)
    unresolved = open_cnt + esc_cnt
    resolved_pct = (resolved / total * 100.0) if total else 0.0
    total_anomalies = anomalies.resolution_outlier_count + anomalies.overdue_high_critical_count

    return f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Total Tickets</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#818cf8" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 8h10M7 12h6"/></svg>
            </div>
            <div class="kpi-value">{total:,}</div>
            <div class="kpi-meta">{_esc(summary.created_at_min[:10])} to {_esc(summary.created_at_max[:10])} · {summary.agent_count} agents</div>
        </div>
        <div class="kpi-card amber">
            <div class="kpi-top">
                <span class="kpi-label">Open / Escalated</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#f59e0b" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg>
            </div>
            <div class="kpi-value">{open_cnt} / {esc_cnt}</div>
            <div class="kpi-meta">{unresolved} total unresolved ({(unresolved / total * 100.0) if total else 0.0:.1f}%)</div>
        </div>
        <div class="kpi-card emerald">
            <div class="kpi-top">
                <span class="kpi-label">Resolution Rate</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2"><path d="M20 6L9 17l-5-5"/></svg>
            </div>
            <div class="kpi-value">{resolved_pct:.1f}%</div>
            <div class="kpi-meta">{resolved} resolved · avg {_esc(summary.avg_resolution_time_hrs)}h</div>
        </div>
        <div class="kpi-card purple">
            <div class="kpi-top">
                <span class="kpi-label">Avg Customer Rating</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#a855f7" stroke-width="2"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>
            </div>
            <div class="kpi-value">{_esc(summary.avg_customer_rating)} / 5</div>
            <div class="kpi-meta">{summary.rated_ticket_count} rated · {summary.avg_response_time_hrs}h avg response</div>
        </div>
        <div class="kpi-card rose">
            <div class="kpi-top">
                <span class="kpi-label">Flagged Anomalies</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
            </div>
            <div class="kpi-value">{total_anomalies}</div>
            <div class="kpi-meta">{anomalies.resolution_outlier_count} IQR (&gt;{anomalies.methodology.upper_fence_hrs}h) · {anomalies.overdue_high_critical_count} overdue &gt;24h</div>
        </div>
    </div>
    """


def _format_answer_body_html(answer_text: str) -> str:
    lines = [ln.strip() for ln in answer_text.splitlines() if ln.strip()]
    if not lines:
        return "<p>No response generated.</p>"

    bullet_lines = [ln for ln in lines if ln.startswith("- ")]
    if bullet_lines and len(bullet_lines) >= 1 and lines[0].endswith(":"):
        heading = f"<p>{_esc(lines[0])}</p>"
        items = "".join(f"<li>{_esc(ln[2:])}</li>" for ln in lines[1:] if ln.startswith("- "))
        tail = "".join(f"<p>{_esc(ln)}</p>" for ln in lines[1:] if not ln.startswith("- "))
        return f"{heading}<ul>{items}</ul>{tail}"

    return "".join(f"<p>{_esc(ln)}</p>" for ln in lines)


def _render_answer_card_html(
    question: str,
    status: str,
    answer: str,
    row_count: int,
    metrics: dict[str, Any],
    repair_attempts: int,
) -> str:
    badge_map = {
        "success": ("badge-success", "Verified Grounded Answer"),
        "unsupported": ("badge-unsupported", "Unsupported Question"),
        "rejected": ("badge-rejected", "Blocked by Policy"),
        "error": ("badge-error", "Execution Error"),
    }
    badge_cls, badge_text = badge_map.get(status, ("badge-error", status.upper()))

    llm_ms = float(metrics.get("llm_time_ms", 0.0))
    db_ms = float(metrics.get("db_time_ms", 0.0))
    total_ms = float(metrics.get("total_time_ms", 0.0))
    calls = int(metrics.get("ollama_calls", 0))
    model_used = str(metrics.get("model_used", ""))
    ollama_ok = bool(metrics.get("ollama_succeeded", False))

    return f"""
    <div class="saas-card">
        <div class="answer-top">
            <div class="answer-question">Query: &ldquo;{_esc(question)}&rdquo;</div>
            <span class="answer-badge {badge_cls}">{_esc(badge_text)}</span>
        </div>
        <div class="answer-body">{_format_answer_body_html(answer)}</div>
        <div class="telemetry-bar">
            <div class="telemetry-chip">
                <div class="telemetry-k">Model</div>
                <div class="telemetry-v">{_esc(model_used)}</div>
            </div>
            <div class="telemetry-chip">
                <div class="telemetry-k">Ollama Calls</div>
                <div class="telemetry-v">{calls} ({'OK' if ollama_ok else 'FAIL'})</div>
            </div>
            <div class="telemetry-chip">
                <div class="telemetry-k">LLM Latency</div>
                <div class="telemetry-v">{llm_ms:.1f} ms</div>
            </div>
            <div class="telemetry-chip">
                <div class="telemetry-k">SQLite Time</div>
                <div class="telemetry-v">{db_ms:.2f} ms</div>
            </div>
            <div class="telemetry-chip">
                <div class="telemetry-k">Total Time</div>
                <div class="telemetry-v">{total_ms:.1f} ms</div>
            </div>
            <div class="telemetry-chip">
                <div class="telemetry-k">Rows / Repairs</div>
                <div class="telemetry-v">{row_count} rows · {repair_attempts} repair</div>
            </div>
        </div>
    </div>
    """


def _render_loading_html(selected_model: str) -> str:
    return f"""
    <div class="loading-card">
        <div class="spinner-ring" aria-hidden="true"></div>
        <div>
            <div class="loading-title">Running live inference via {_esc(selected_model)}...</div>
            <div class="loading-sub">Interpreting intent, validating SQL safety &amp; business rules, and querying read-only SQLite.</div>
        </div>
    </div>
    """


def _build_anomaly_payload(
    service: AnalyticsService,
) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    report = service.get_anomalies()
    m = report.methodology

    crit_overdue = report.overdue_by_priority.get("Critical", 0)
    high_overdue = report.overdue_by_priority.get("High", 0)
    open_overdue = report.overdue_by_status.get("Open", 0)
    esc_overdue = report.overdue_by_status.get("Escalated", 0)

    anomaly_html = f"""
    <div class="saas-card">
        <div class="answer-top">
            <div class="answer-question">Statistical &amp; SLA Anomaly Intelligence · Computed in {report.execution_time_ms:.2f} ms</div>
            <span class="answer-badge badge-unsupported">{report.resolution_outlier_count + report.overdue_high_critical_count} Total Flags</span>
        </div>
        <div class="info-grid">
            <div class="info-tile">
                <div class="info-tile-title">Detector 1 · Tukey IQR Resolution Outliers</div>
                <div class="info-tile-body">
                    <strong>{report.resolution_outlier_count}</strong> resolved tickets exceed the upper fence of
                    <strong>{m.upper_fence_hrs} hrs</strong>
                    (N={m.resolved_sample_size}, Q1={m.q1_hrs}h, Median={m.median_hrs}h, Q3={m.q3_hrs}h, IQR={m.iqr_hrs}h).
                </div>
            </div>
            <div class="info-tile">
                <div class="info-tile-title">Detector 2 · Overdue High &amp; Critical (&gt;24h)</div>
                <div class="info-tile-body">
                    <strong>{report.overdue_high_critical_count}</strong> unresolved urgent tickets as of
                    <code>{_esc(m.reference_timestamp)}</code> —
                    Critical: <strong>{crit_overdue}</strong>, High: <strong>{high_overdue}</strong> |
                    Open: <strong>{open_overdue}</strong>, Escalated: <strong>{esc_overdue}</strong>.
                </div>
            </div>
            <div class="info-tile">
                <div class="info-tile-title">Statistical Rationale</div>
                <div class="info-tile-body">{_esc(m.justification)}</div>
            </div>
        </div>
    </div>
    """

    outliers_df = (
        pd.DataFrame([r.model_dump() for r in report.resolution_outliers])
        if report.resolution_outliers
        else pd.DataFrame(columns=["ticket_id", "priority", "resolution_time_hrs", "anomaly_reason"])
    )
    overdue_df = (
        pd.DataFrame([r.model_dump() for r in report.overdue_high_critical_tickets])
        if report.overdue_high_critical_tickets
        else pd.DataFrame(columns=["ticket_id", "priority", "status", "elapsed_age_hrs", "anomaly_reason"])
    )

    outliers_chart_df = (
        outliers_df[["ticket_id", "priority", "resolution_time_hrs"]].copy()
        if not outliers_df.empty
        else pd.DataFrame(columns=["ticket_id", "priority", "resolution_time_hrs"])
    )
    if not overdue_df.empty:
        overdue_chart_df = (
            overdue_df.groupby(["priority", "status"], as_index=False)
            .size()
            .rename(columns={"size": "ticket_count"})
        )
    else:
        overdue_chart_df = pd.DataFrame(columns=["priority", "status", "ticket_count"])

    return anomaly_html, outliers_chart_df, overdue_chart_df, outliers_df, overdue_df


def _build_summary_payload(
    service: AnalyticsService,
) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = service.get_summary()
    audit = summary.ingestion_audit

    summary_html = f"""
    <div class="saas-card">
        <div class="answer-top">
            <div class="answer-question">Dataset Overview &amp; Ingestion Integrity Audit</div>
            <span class="answer-badge badge-success">{audit.loaded_rows} / {audit.total_raw_rows} Rows Verified</span>
        </div>
        <div class="info-grid">
            <div class="info-tile">
                <div class="info-tile-title">Temporal Coverage &amp; Reference Anchor</div>
                <div class="info-tile-body">
                    Created range: <code>{_esc(summary.created_at_min)}</code> to <code>{_esc(summary.created_at_max)}</code><br/>
                    Max resolved timestamp: <code>{_esc(summary.resolved_at_max or 'N/A')}</code><br/>
                    Active reference anchor: <code>{_esc(summary.reference_timestamp)}</code> ({_esc(audit.reference_timestamp_source)})
                </div>
            </div>
            <div class="info-tile">
                <div class="info-tile-title">Operational Averages</div>
                <div class="info-tile-body">
                    First response avg: <strong>{_esc(summary.avg_response_time_hrs)} hrs</strong><br/>
                    Completed resolution avg: <strong>{_esc(summary.avg_resolution_time_hrs)} hrs</strong><br/>
                    Customer rating avg: <strong>{_esc(summary.avg_customer_rating)} / 5.0</strong> ({summary.rated_ticket_count} rated)
                </div>
            </div>
            <div class="info-tile">
                <div class="info-tile-title">Data Quality &amp; Audit Counters</div>
                <div class="info-tile-body">
                    Skipped rows: <strong>{audit.skipped_rows}</strong> · Duplicates: <strong>{len(audit.duplicate_ticket_ids)}</strong><br/>
                    Invalid timestamps: <strong>{audit.invalid_timestamp_rows}</strong> · Invalid numerics: <strong>{audit.invalid_numeric_fields}</strong><br/>
                    Inconsistent status rows: <strong>{audit.inconsistent_status_rows}</strong> · IQR Fence: <strong>{summary.iqr_upper_fence_hrs:.2f} hrs</strong>
                </div>
            </div>
        </div>
    </div>
    """

    status_chart_df = pd.DataFrame(
        [{"status": k, "count": v} for k, v in summary.status_counts.items()]
    )
    category_chart_df = pd.DataFrame(
        [{"category": k, "count": v} for k, v in summary.category_counts.items()]
    )
    agent_df = pd.DataFrame([row.model_dump() for row in summary.agent_leaderboard])

    breakdown_rows = (
        [{"Dimension": "Status", "Value": k, "Count": v} for k, v in summary.status_counts.items()]
        + [{"Dimension": "Priority", "Value": k, "Count": v} for k, v in summary.priority_counts.items()]
        + [{"Dimension": "Category", "Value": k, "Count": v} for k, v in summary.category_counts.items()]
    )
    breakdown_df = pd.DataFrame(breakdown_rows)

    return (
        summary_html,
        status_chart_df,
        category_chart_df,
        agent_df,
        agent_df,
        breakdown_df,
        agent_df,
    )


def build_ui(get_service: Callable[[], AnalyticsService]) -> gr.Blocks:
    """Build the dark SaaS Gradio interface using the shared AnalyticsService."""
    with gr.Blocks(title="SupportLens AI · Ticket Analytics", analytics_enabled=False) as demo:
        header_html = gr.HTML("<div>Loading system health...</div>")
        kpi_strip_html = gr.HTML("")

        with gr.Tabs():
            with gr.Tab("Ask AI · NL Analytics"):
                with gr.Column(elem_classes=["composer-shell"]):
                    gr.HTML(
                        """
                        <div class="composer-header">
                            <span class="composer-title">Natural Language Analytics Assistant</span>
                            <span class="composer-hint">Every question is parsed live by Ollama and validated before read-only SQLite execution</span>
                        </div>
                        """
                    )
                    with gr.Row(equal_height=False):
                        question_input = gr.Textbox(
                            label="Question",
                            show_label=False,
                            placeholder="Ask anything about open/escalated tickets, SLA breaches, agent ratings, date windows, or anomalies...",
                            lines=2,
                            scale=4,
                        )
                        model_dropdown = gr.Dropdown(
                            label="Ollama Model",
                            choices=["qwen2.5-coder:7b"],
                            value="qwen2.5-coder:7b",
                            allow_custom_value=True,
                            scale=1,
                        )
                    with gr.Row():
                        submit_btn = gr.Button(
                            "Analyze Question",
                            variant="primary",
                            scale=3,
                            elem_classes=["primary-btn"],
                        )
                        clear_btn = gr.Button(
                            "Clear",
                            variant="secondary",
                            scale=1,
                            elem_classes=["ghost-btn"],
                        )

                with gr.Accordion("Sample & Benchmark Questions (Click to Autofill)", open=False):
                    gr.Examples(
                        examples=[[q] for q in SAMPLE_QUESTIONS],
                        inputs=[question_input],
                        label="Click any question below to populate the prompt box",
                    )

                loading_banner = gr.HTML("", visible=False)
                error_banner = gr.HTML("", visible=False)
                answer_card = gr.HTML("", visible=False)

                results_table = gr.Dataframe(
                    label="Query Results",
                    interactive=False,
                    wrap=True,
                    max_height=380,
                    show_search="filter",
                    buttons=["copy", "fullscreen"],
                    visible=False,
                )

                with gr.Accordion("Executed SQL & Technical Provenance", open=False):
                    with gr.Row():
                        sql_output = gr.Code(label="Executed SQLite Query (Read-Only)", language="sql")
                        provenance_output = gr.Code(label="Validation & Provenance Metadata", language="json")

            with gr.Tab("Anomaly Detection"):
                with gr.Row():
                    refresh_anomalies_btn = gr.Button(
                        "Refresh Anomaly Detection",
                        variant="secondary",
                        elem_classes=["ghost-btn"],
                    )
                anomaly_summary_html = gr.HTML("Loading anomaly report...")

                with gr.Row():
                    outliers_chart = gr.BarPlot(
                        x="ticket_id",
                        y="resolution_time_hrs",
                        color="priority",
                        sort="-y",
                        title="Long Resolution Outliers (Hours by Ticket & Priority)",
                        x_title="Ticket ID",
                        y_title="Resolution Time (hrs)",
                        x_label_angle=-45,
                        height=300,
                        color_map={
                            "Critical": "#ef4444",
                            "High": "#f59e0b",
                            "Medium": "#8b5cf6",
                            "Low": "#6366f1",
                        },
                        buttons=["fullscreen", "export"],
                    )
                    overdue_chart = gr.BarPlot(
                        x="priority",
                        y="ticket_count",
                        color="status",
                        title="Unresolved Urgent Tickets > 24h (Priority & Status)",
                        x_title="Priority",
                        y_title="Ticket Count",
                        height=300,
                        color_map={
                            "Open": "#6366f1",
                            "Escalated": "#f59e0b",
                        },
                        buttons=["fullscreen", "export"],
                    )

                gr.HTML('<div class="section-heading">Abnormally Long Resolution Times (Tukey IQR Outliers)</div>')
                outliers_table = gr.Dataframe(
                    interactive=False,
                    wrap=True,
                    max_height=320,
                    show_search="filter",
                    buttons=["copy", "fullscreen"],
                )

                gr.HTML('<div class="section-heading">Unresolved High &amp; Critical Tickets Older Than 24 Hours</div>')
                overdue_table = gr.Dataframe(
                    interactive=False,
                    wrap=True,
                    max_height=340,
                    show_search="filter",
                    buttons=["copy", "fullscreen"],
                )

            with gr.Tab("Dataset Summary & Audit"):
                with gr.Row():
                    refresh_summary_btn = gr.Button(
                        "Refresh Dataset Summary",
                        variant="secondary",
                        elem_classes=["ghost-btn"],
                    )
                dataset_summary_html = gr.HTML("Loading dataset summary...")

                with gr.Row():
                    status_chart = gr.BarPlot(
                        x="status",
                        y="count",
                        color="status",
                        sort="-y",
                        title="Ticket Volume by Status",
                        x_title="Status",
                        y_title="Tickets",
                        height=280,
                        color_map={
                            "Resolved": "#10b981",
                            "Open": "#6366f1",
                            "Escalated": "#f59e0b",
                        },
                        buttons=["fullscreen", "export"],
                    )
                    category_chart = gr.BarPlot(
                        x="category",
                        y="count",
                        color="category",
                        sort="-y",
                        title="Ticket Volume by Category",
                        x_title="Category",
                        y_title="Tickets",
                        height=280,
                        color_map={
                            "General": "#6366f1",
                            "Billing": "#8b5cf6",
                            "Technical": "#06b6d4",
                        },
                        buttons=["fullscreen", "export"],
                    )

                with gr.Row():
                    agent_resolved_chart = gr.BarPlot(
                        x="agent_id",
                        y="resolved_tickets",
                        sort="-y",
                        title="Resolved Tickets by Agent",
                        x_title="Agent ID",
                        y_title="Resolved Tickets",
                        height=280,
                        buttons=["fullscreen", "export"],
                    )
                    agent_rating_chart = gr.BarPlot(
                        x="agent_id",
                        y="avg_customer_rating",
                        sort="y",
                        title="Average Customer Rating by Agent",
                        x_title="Agent ID",
                        y_title="Avg Rating (1–5)",
                        y_lim=[0, 5],
                        height=280,
                        buttons=["fullscreen", "export"],
                    )

                with gr.Row():
                    breakdown_table = gr.Dataframe(
                        label="Category / Priority / Status Breakdown",
                        interactive=False,
                        max_height=340,
                        buttons=["copy", "fullscreen"],
                    )
                    agent_table = gr.Dataframe(
                        label="Agent Performance Leaderboard",
                        interactive=False,
                        max_height=340,
                        show_search="filter",
                        buttons=["copy", "fullscreen"],
                    )

        def on_load():
            service = get_service()
            hdr, models, default_model = _render_header_html(service)
            kpis = _render_kpi_strip_html(service)
            anom_html, out_chart_df, ov_chart_df, out_df, ov_df = _build_anomaly_payload(service)
            (
                sum_html,
                st_chart_df,
                cat_chart_df,
                ag_res_df,
                ag_rat_df,
                brk_df,
                ag_df,
            ) = _build_summary_payload(service)
            return (
                hdr,
                kpis,
                gr.update(choices=models, value=default_model),
                anom_html,
                out_chart_df,
                ov_chart_df,
                out_df,
                ov_df,
                sum_html,
                st_chart_df,
                cat_chart_df,
                ag_res_df,
                ag_rat_df,
                brk_df,
                ag_df,
            )

        def on_start_loading(question: str, selected_model: str):
            if not question or not question.strip():
                return gr.update(value="", visible=False), gr.update(value="", visible=False)
            model_name = (selected_model or "Ollama").strip()
            return (
                gr.update(value=_render_loading_html(model_name), visible=True),
                gr.update(value="", visible=False),
            )

        def on_submit(question: str, selected_model: str):
            service = get_service()
            if not question or not question.strip():
                return (
                    gr.update(value="", visible=False),
                    gr.update(
                        value=(
                            "<div class='alert-card warn'>"
                            "<div><strong>Empty Input:</strong> Please enter a natural-language question before analyzing.</div>"
                            "</div>"
                        ),
                        visible=True,
                    ),
                    gr.update(value="", visible=False),
                    gr.update(value=pd.DataFrame(), visible=False),
                    "-- No SQL executed",
                    "{}",
                )

            resp = service.answer_question(question=question, model=selected_model)
            prov_json = json.dumps(resp.provenance.model_dump(), indent=2)
            df_results = (
                pd.DataFrame(resp.results, columns=resp.columns)
                if resp.results
                else pd.DataFrame(columns=resp.columns)
            )

            answer_html = _render_answer_card_html(
                question=resp.question,
                status=resp.status,
                answer=resp.answer,
                row_count=resp.row_count,
                metrics=resp.metrics.model_dump(),
                repair_attempts=resp.provenance.repair_attempts,
            )

            if resp.status in ("error", "rejected", "unsupported"):
                alert_cls = "warn" if resp.status == "unsupported" else "error"
                err_msg = resp.error or resp.answer
                err_update = gr.update(
                    value=(
                        f"<div class='alert-card {alert_cls}'>"
                        f"<div><strong>{_esc(resp.status.upper())}:</strong> {_esc(err_msg)}</div>"
                        f"</div>"
                    ),
                    visible=True,
                )
            else:
                err_update = gr.update(value="", visible=False)

            show_table = bool(resp.columns)
            return (
                gr.update(value="", visible=False),
                err_update,
                gr.update(value=answer_html, visible=True),
                gr.update(value=df_results, visible=show_table),
                resp.sql_executed or "-- No SQL executed",
                prov_json,
            )

        def on_clear():
            return (
                "",
                gr.update(value="", visible=False),
                gr.update(value="", visible=False),
                gr.update(value="", visible=False),
                gr.update(value=pd.DataFrame(), visible=False),
                "",
                "{}",
            )

        def on_refresh_anomalies():
            return _build_anomaly_payload(get_service())

        def on_refresh_summary():
            return _build_summary_payload(get_service())

        demo.load(
            fn=on_load,
            outputs=[
                header_html,
                kpi_strip_html,
                model_dropdown,
                anomaly_summary_html,
                outliers_chart,
                overdue_chart,
                outliers_table,
                overdue_table,
                dataset_summary_html,
                status_chart,
                category_chart,
                agent_resolved_chart,
                agent_rating_chart,
                breakdown_table,
                agent_table,
            ],
        )

        submit_btn.click(
            fn=on_start_loading,
            inputs=[question_input, model_dropdown],
            outputs=[loading_banner, error_banner],
            show_progress="hidden",
        ).then(
            fn=on_submit,
            inputs=[question_input, model_dropdown],
            outputs=[loading_banner, error_banner, answer_card, results_table, sql_output, provenance_output],
            show_progress="minimal",
        )

        question_input.submit(
            fn=on_start_loading,
            inputs=[question_input, model_dropdown],
            outputs=[loading_banner, error_banner],
            show_progress="hidden",
        ).then(
            fn=on_submit,
            inputs=[question_input, model_dropdown],
            outputs=[loading_banner, error_banner, answer_card, results_table, sql_output, provenance_output],
            show_progress="minimal",
        )

        clear_btn.click(
            fn=on_clear,
            outputs=[
                question_input,
                loading_banner,
                error_banner,
                answer_card,
                results_table,
                sql_output,
                provenance_output,
            ],
        )

        refresh_anomalies_btn.click(
            fn=on_refresh_anomalies,
            outputs=[anomaly_summary_html, outliers_chart, overdue_chart, outliers_table, overdue_table],
        )

        refresh_summary_btn.click(
            fn=on_refresh_summary,
            outputs=[
                dataset_summary_html,
                status_chart,
                category_chart,
                agent_resolved_chart,
                agent_rating_chart,
                breakdown_table,
                agent_table,
            ],
        )

    return demo
