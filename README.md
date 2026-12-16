# Customer Support Ticket Analytics AI

An end-to-end, zero-cost, locally runnable AI analytics system built for the **DOTMappers IT Pvt. Ltd. — AI Intern Technical Assessment**. It ingests 500 historical customer support tickets into SQLite, translates natural-language questions into validated read-only SQLite queries via a local Ollama LLM (`qwen2.5-coder:7b`), detects statistical and SLA anomalies, and exposes both a **FastAPI REST API** and a **Gradio web UI** from a single command.

---

## 1. Project Overview & Problem Statement

Support teams generate hundreds of tickets spanning multiple categories (`Billing`, `Technical`, `General`), priorities (`Low`, `Medium`, `High`, `Critical`), and lifecycle statuses (`Open`, `Escalated`, `Resolved`). Manually writing SQL for ad-hoc operational questions or detecting SLA breaches is slow and error-prone.

This system solves four core operational problems:
1. **Reliable Ingestion & Data Hygiene**: Validates, audits, and loads `data/support_tickets.csv` (500 rows) into SQLite without mutating or fabricating original values, while deriving query-safe temporal and SLA columns.
2. **Accurate Natural-Language Analytics**: Uses a live local Ollama LLM with structured JSON output, general business-logic semantic validation, an automated self-repair loop, and strict read-only SQLite execution.
3. **Statistical & SLA Anomaly Detection**: Flags abnormally long resolution times via Tukey's non-parametric Interquartile Range (IQR) rule and detects unresolved `High`/`Critical` tickets older than 24 hours.
4. **Unified API & UI**: Serves REST endpoints (`/health`, `/query`, `/anomalies`, `/summary`) and an interactive Gradio dashboard (`/ui`) inside one FastAPI process.

---

## 2. System Architecture

```mermaid
flowchart TD
    UI["Gradio Dashboard (/ui)"] --> SVC["AnalyticsService (Shared Pipeline)"]
    API["FastAPI REST API (/query, /anomalies, /summary, /health)"] --> SVC

    CSV["data/support_tickets.csv (500 rows)"] --> ING["Ingestion & Audit (app/ingestion.py)"]
    ING --> DBINIT["SQLite Builder (tickets + tickets_view)"]
    ING --> ANOM["Anomaly Engine (app/anomaly.py)"]

    SVC --> GUARD1["1. Input Safety Guard (Injection Filter)"]
    GUARD1 --> OLLAMA["2. Ollama Client (/api/chat + Pydantic JSON Schema)"]
    OLLAMA --> UNSUP{"supported == false?"}
    UNSUP -- Yes --> RET_U["Return Unsupported Explanation"]
    UNSUP -- No --> GUARD2["3. SQL Safety & Read-Only Guard"]
    GUARD2 --> SEM["4. Business-Logic Semantic Validator"]
    SEM -- "Violation + Retries left" --> OLLAMA
    GUARD2 -- "Unsafe SQL + Retries left" --> OLLAMA
    SEM -- Pass --> EXEC["5. Read-Only SQLite Execution (?mode=ro)"]
    EXEC -- "SQLite Error + Retries left" --> OLLAMA
    EXEC -- Pass --> FMT["6. Grounded Answer Formatter + perf_counter Telemetry"]
```

### Key Architectural Decisions & Why They Eliminate Common Failures

1. **Enriched Analytical View (`tickets_view`)**:
   - Raw CSV timestamps (`created_at`) and durations (`resolution_time_hrs`) require multi-step arithmetic that small 7B LLMs frequently miswrite in raw SQLite (e.g., string subtraction `'2024-03-30' - created_at`, applying current age to already resolved tickets, or breaking `AND`/`OR` precedence).
   - At ingestion, we compute deterministic derived columns once without modifying original values:
     - `resolved_at`: `created_at + resolution_time_hrs` (rounded to exact integer seconds) when `status = 'Resolved'`; `NULL` otherwise.
     - `is_resolved` / `is_unresolved`: `1`/`0` flags where `is_unresolved = 1` strictly covers **both** `Open` and `Escalated`.
     - `open_age_hrs`: `(reference_timestamp - created_at)` in hours for unresolved (`Open`/`Escalated`) tickets only (`NULL` for `Resolved`).
     - `effective_elapsed_hrs`: `resolution_time_hrs` when `Resolved`, else `open_age_hrs` when `Open`/`Escalated`.
     - `is_resolution_outlier`: `1` when `status = 'Resolved'` and `resolution_time_hrs > 48.15` (Tukey IQR upper fence).
   - Categorical columns (`ticket_id`, `category`, `priority`, `status`, `agent_id`) use `COLLATE NOCASE` in SQLite so case differences never cause false empty results.

2. **Structured LLM Output (`LLMQueryPlan`) + General Semantic Validator**:
   - Rather than hardcoding questions or SQL templates, every natural-language question goes through Ollama (`/api/chat` with `format=LLMQueryPlan.model_json_schema()`, `temperature=0.0`).
   - Before execution, `app/query_validator.py` enforces general domain invariants:
     - Read-only `SELECT`/`WITH` single-statement enforcement + table whitelist (`tickets_view`, `tickets`).
     - `Open` vs `Unresolved` (`Open` + `Escalated`) status distinction.
     - Mixed SLA breach completeness (`effective_elapsed_hrs > N` without contradictory `is_unresolved = 1`, or both `Resolved` and `Open`/`Escalated` branches properly parenthesized).
     - Resolution-time window queries filtering `resolved_at` rather than `created_at`.
     - Half-open interval checks (preventing inclusive `BETWEEN ... AND '... 00:00:00'` midnight bleed).
     - Ticket-level evidence enforcement on existence checks (`Are there any ...?`) and no unsolicited `LIMIT` on list queries.
     - Floating-point percentage math (`100.0 *`), denominator sanity, and domain enum column checks (catching `category = 'Critical'`).
   - Any violation or SQLite error triggers an automatic Ollama self-repair call (up to `MAX_REPAIR_ATTEMPTS=2`), with exact diagnostics recorded in `provenance.repair_notes`.

3. **Defense-in-Depth Database Safety**:
   - All LLM-generated queries execute over a strict SQLite read-only URI connection (`file:...?mode=ro`) with a VM step `progress_handler` guard and row cap (`MAX_RESULT_ROWS=1000`).

4. **Grounded Answer Synthesis & Zero-Hallucination Trade-off**:
   - The LLM performs semantic parsing (NL -> structured `LLMQueryPlan` + SQL) and repair; factual numbers and ticket IDs in the final prose are rendered deterministically from the verified SQLite rows (`app/answer_formatter.py`). This avoids second-pass numeric hallucinations on multi-row results and cuts latency roughly in half. Optional second-pass LLM narration can be enabled via `ENABLE_LLM_ANSWER_SYNTHESIS=true`.

5. **Defensible Historical Reference Timestamp**:
   - The CSV covers Q1 2024 tickets (`created_at` from `2024-01-01 08:54:00` to `2024-03-30 18:06:00`, with one long ticket `TKT-108` finishing resolution on `2024-04-04 12:23:00`).
   - `REFERENCE_TIMESTAMP=auto` defaults to **`MAX(created_at)` = `2024-03-30 18:06:00`** (configurable via `.env`). Using `MAX(created_at)` rather than the 2026 system clock or `2024-04-04` keeps relative windows (`this month` = March 2024, `this week` = ISO Week 13 `2024-03-25`..`< 2024-04-01`) anchored to the active Q1 dataset while leaving 3 genuinely recent unresolved tickets (`TKT-049`, `TKT-335`, `TKT-410`) under 24 hours old.

---

## 3. Technology Stack

| Component | Choice | Reasoning |
|---|---|---|
| Language | Python 3.10+ (tested on 3.14.11) | Required by assessment; rich AI/data ecosystem |
| REST API | FastAPI + Uvicorn | Async-ready, automatic OpenAPI `/docs`, Pydantic v2 contracts |
| UI | Gradio 6.5.1 | Mounted directly on FastAPI via `gr.mount_gradio_app` for single-command startup |
| Storage | SQLite (read-only URI execution) | Zero-setup embedded relational SQL engine for 500-row analytical queries |
| Local LLM | Ollama (`qwen2.5-coder:7b` primary/default; optional `qwen2.5:3b`, `qwen2.5:1.5b`) | Zero-cost local inference with native JSON-schema structured output and lightweight model flexibility |
| HTTP Client | HTTPX | Clean synchronous/timeout-safe REST client for Ollama `/api/tags` & `/api/chat` |
| Data / Math | Pandas + NumPy | Defensive CSV parsing, timestamp normalization, and quartile calculations |
| Testing | Pytest + FastAPI TestClient | Automated unit, database, validator, API, and mocked-LLM regression tests |

---

## 4. Project Structure

```text
AI-Support-Ticket-Analytics/
├── .env.example
├── .gitignore
├── README.md
├── pytest.ini
├── requirements.txt
├── run.py                          # Single-command launcher
├── data/
│   └── support_tickets.csv         # Provided 500-row dataset (unmodified)
├── docs/
│   └── screenshots/                # UI verification screenshots
├── app/
│   ├── __init__.py
│   ├── analytics_service.py        # End-to-end NL query pipeline, prompt, repair loop, perf_counter
│   ├── anomaly.py                  # Tukey IQR resolution outliers & >24h High/Critical overdue detector
│   ├── answer_formatter.py         # Deterministic grounded answer builder
│   ├── config.py                   # Environment & .env settings loader
│   ├── database.py                 # SQLite schema/view setup & strict ?mode=ro executor
│   ├── ingestion.py                # CSV validation, audit report, derived columns
│   ├── main.py                     # FastAPI endpoints & mounted Gradio UI
│   ├── models.py                   # Pydantic v2 schemas
│   ├── ollama_client.py            # HTTPX Ollama /api/tags & /api/chat client
│   ├── query_validator.py          # Input safety, read-only SQL checks, semantic invariants
│   └── ui.py                       # Gradio dashboard sharing AnalyticsService
├── scripts/
│   ├── evaluate_live.py            # 20-query live Ollama benchmark with independent Pandas truth
│   └── live_eval_results.json      # Measured live evaluation output
└── tests/
    ├── __init__.py
    ├── test_analytics_mocked.py    # Mocked-LLM orchestration, repair loop, offline & injection tests
    ├── test_anomaly.py             # Tukey IQR and >24h SLA detector unit tests
    ├── test_api.py                 # FastAPI endpoint & Gradio mount tests
    ├── test_ingestion.py           # Clean + messy CSV ingestion & derived timestamp tests
    └── test_query_validator.py     # SQL safety and semantic guardrail tests
```

---

## 5. Setup & Installation (Windows PowerShell)

### 5.1 Install Ollama & Pull Models (Zero Cost)

1. Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).
2. Ensure Ollama is running (`ollama serve` if not already running in the system tray).

#### Primary Model (Required)

`qwen2.5-coder:7b` is the **primary and default** model configured for the application. **You do not need to download all three models**—pulling this single model is sufficient for full evaluation:

```powershell
ollama pull qwen2.5-coder:7b
ollama list
```

#### Optional Lightweight Alternative Models

The smaller models `qwen2.5:3b` and `qwen2.5:1.5b` are **optional** alternatives that provide flexibility on machines with limited RAM, VRAM, or CPU resources. You may skip them entirely or pull one only if you want faster, lower-memory inference (switchable at runtime via `OLLAMA_MODEL` in `.env`, the UI **Ollama Model** dropdown, or the `model` field in `POST /query`):

```powershell
# Optional — only needed for resource-constrained hardware
ollama pull qwen2.5:3b
ollama pull qwen2.5:1.5b
```

### 5.2 Python Environment Setup

```powershell
git clone https://github.com/Shreyas188/AI-Support-Ticket-Analytics.git
cd AI-Support-Ticket-Analytics
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

*(Optional: edit `.env` to change `OLLAMA_MODEL`, `API_PORT`, or `REFERENCE_TIMESTAMP`.)*

---

## 6. Single-Command Startup

Start both the **REST API** and **Gradio UI** together with a single command:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Or equivalently:

```powershell
python run.py
```

Once running:
- **Gradio Web UI**: `http://127.0.0.1:8000/ui` (visiting `http://127.0.0.1:8000/` redirects to `/ui`)
- **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`
- **Health Endpoint**: `http://127.0.0.1:8000/health`

*(If port `8000` is already occupied on your machine, pass `--port 8001` or set `API_PORT=8001` in `.env`.)*

---

## 7. API Documentation

### `GET /health`
Verifies SQLite readiness, loaded ticket count, reference timestamp, Ollama daemon reachability, and installed models.

### `GET /summary`
Returns aggregate counts by `status`, `priority`, `category`, overall averages, agent leaderboard, and the CSV `ingestion_audit`.

### `GET /anomalies`
Returns statistical anomaly detection results, methodology parameters, priority baselines, and full ticket-level evidence for both detectors.

### `POST /query`
Processes a natural-language question via the live Ollama LLM pipeline.

**Request Body:**
```json
{
  "question": "Show me all Critical tickets not resolved within 12 hours.",
  "model": "qwen2.5-coder:7b"
}
```
(`model` is optional and defaults to `OLLAMA_MODEL`.)

**Response Fields:**
- `status`: `"success" | "unsupported" | "rejected" | "error"`
- `answer`: Grounded natural-language summary
- `sql_executed`: Verified read-only SQLite query (or `null` if rejected/unsupported)
- `results`, `row_count`, `columns`: Structured DB output
- `provenance`: `reference_timestamp`, `iqr_upper_fence_hrs`, `repair_attempts`, `validation_checks`, `repair_notes`, `query_type`, `status_scope`
- `metrics`: `llm_time_ms`, `db_time_ms`, `total_time_ms`, `ollama_calls`, `model_used`, `ollama_succeeded`

**Status Codes:** `200` (success/unsupported), `400` (rejected injection), `422` (invalid input), `503` (Ollama unreachable).

---

## 8. Anomaly Detection Methodology

1. **Abnormally Long Resolution Times (Tukey IQR Fence)**:
   - Evaluated across all $N = 327$ `Resolved` tickets with valid `resolution_time_hrs`.
   - Observed quartiles: $Q_1 = 6.15\text{ hrs}$, $\text{Median} = 12.00\text{ hrs}$, $Q_3 = 22.95\text{ hrs}$, $\text{IQR} = 16.80\text{ hrs}$.
   - **Upper Fence**: $Q_3 + 1.5 \times \text{IQR} = 48.15\text{ hrs}$.
   - **Why Tukey IQR**: Support resolution times are strongly right-skewed ($\text{mean} = 19.16\text{ hrs} > \text{median} = 12.00\text{ hrs}$, $\text{std} = 20.04\text{ hrs}$). A parametric mean + $k\sigma$ rule is inflated by extreme outliers, whereas Tukey's non-parametric IQR fence cleanly separates all **21 long-tail outliers** ($\ge 51.9\text{ hrs}$, peaking at `TKT-108` with `119.7 hrs`) from the 306 normal tickets ($\le 47.7\text{ hrs}$). Per-priority IQR baselines are also computed as diagnostic context.

2. **Unresolved High & Critical Tickets Older Than 24 Hours**:
   - Filters `status IN ('Open', 'Escalated')` AND `priority IN ('High', 'Critical')` AND `open_age_hrs > 24.0` relative to `2024-03-30 18:06:00`.
   - Flags **80 overdue tickets** (`31 Critical`, `49 High`; across `Open` and `Escalated` statuses), ranked by severity and elapsed age.

---

## 9. Testing & Verification

### Automated Unit, Validator, Database & Mocked-LLM Tests
Run without requiring live Ollama inference:

```powershell
python -m pytest
```
- **Observed Result**: `32 passed` (`tests/test_ingestion.py`, `tests/test_anomaly.py`, `tests/test_query_validator.py`, `tests/test_analytics_mocked.py`, `tests/test_api.py`).

### Live Ollama Integration Evaluation
Requires Ollama running locally with `qwen2.5-coder:7b`. Computes independent Pandas ground truth directly from `data/support_tickets.csv` and verifies exact values and full `ticket_id` sets across 20 queries (5 assessment sample + 4 additional + 11 unseen/paraphrased/edge/security cases):

```powershell
python -u scripts/evaluate_live.py
```

---

## 10. Verified Live Evaluation Results (`qwen2.5-coder:7b`)

> **Model Attribution:** All accuracy and response-time measurements below were obtained using the **primary 7B model (`qwen2.5-coder:7b`)**. The optional lightweight models (`qwen2.5:3b` and `qwen2.5:1.5b`) are supported for constrained hardware but were not included in this benchmark run.

Measured on `2026-12-15` using `python -u scripts/evaluate_live.py` (`scripts/live_eval_results.json`):
- **Accuracy**: **20 / 20 (100.0%)**
- **Average Total Response Time**: **14.402s** (includes 2 queries that triggered 1 automatic semantic repair pass)
- **Average LLM Time**: **15.153s** (across LLM-invoked queries; SQLite execution is typically **< 10 ms**)

| ID | Question | Expected | Generated SQL | Calls (Repairs) | Result |
|---|---|---|---|---|---|
| S1 | How many tickets are currently open? | `111` | `SELECT COUNT(*) FROM tickets_view WHERE status = 'Open'` | 1 (0) | PASS (`111`) |
| S2 | Which agent resolved the most tickets this month? | `AGT-01 (16)` | `SELECT agent_id, COUNT(*) AS resolved_tickets FROM tickets_view WHERE status = 'Resolved' AND resolved_at >= '2024-03-01 00:00:00' AND resolved_at < '2024-04-01 00:00:00' GROUP BY agent_id ORDER BY resolved_tickets DESC LIMIT 1` | 1 (0) | PASS (`AGT-01`, `16`) |
| S3 | Show me all Critical tickets not resolved within 12 hours. | `34` ticket IDs (3 Resolved >12h + 10 Open + 21 Escalated) | `SELECT ticket_id, ... FROM tickets_view WHERE priority = 'Critical' AND effective_elapsed_hrs > 12` | 2 (1) | PASS (`34/34` exact IDs) |
| S4 | What is the average customer rating for Technical category tickets? | `3.7404` | `SELECT AVG(customer_rating) AS avg_customer_rating FROM tickets_view WHERE category = 'Technical'` | 1 (0) | PASS (`3.7404`) |
| S5 | Are there any anomalies in resolution times this week? | Yes, `5` IDs (`TKT-059`, `TKT-130`, `TKT-158`, `TKT-255`, `TKT-400`) | `SELECT ticket_id, category, priority, resolution_time_hrs, is_resolution_outlier FROM tickets_view WHERE resolved_at >= '2024-03-25 00:00:00' AND resolved_at < '2024-04-01 00:00:00' AND is_resolution_outlier = 1` | 1 (0) | PASS (`5/5` exact IDs) |
| A6 | How many critical tickets are unresolved? | `31` | `SELECT COUNT(*) FROM tickets_view WHERE priority = 'Critical' AND is_unresolved = 1` | 1 (0) | PASS (`31`) |
| A7 | Which agent has the lowest average customer rating? | `AGT-08 (3.48)` | `SELECT agent_id, AVG(customer_rating) AS avg_rating FROM tickets_view WHERE customer_rating IS NOT NULL GROUP BY agent_id ORDER BY avg_rating ASC LIMIT 1` | 1 (0) | PASS (`AGT-08`, `3.48`) |
| A8 | Group all tickets by status and show the count for each status. | `Resolved: 327, Open: 111, Escalated: 62` | `SELECT status, COUNT(*) AS ticket_count FROM tickets_view GROUP BY status` | 1 (0) | PASS |
| A9 | What percentage of all tickets are resolved? | `65.40%` | `SELECT ROUND(100.0 * SUM(CASE WHEN is_resolved = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS percentage_resolved FROM tickets_view` | 1 (0) | PASS (`65.4%`) |
| U10–U20 | Unseen SLA (`8h`), combined filters, Feb created/resolved, keyword search, missing ratings, group averages, scoped `%`, empty result, unsupported USD question, SQL injection | Exact IDs / metrics / rejection | Dynamically generated and validated | 1–2 | PASS (`11/11`) |

---

## 11. Known Limitations

1. **CPU Inference Latency**: Running `qwen2.5-coder:7b` (4.7 GB Q4_K_M) on CPU averages ~14.4s per query (~26–30s when semantic repair triggers a second Ollama call). GPU VRAM offload or using `qwen2.5:3b` reduces latency substantially at a slight reasoning trade-off.
2. **Single-Turn Queries**: Follow-up conversational pronouns (e.g., *"Now filter those by Billing"*) are not carried across requests; each `POST /query` is stateless.
3. **Static Snapshot Reference Date**: Because the dataset is historical (Q1 2024), relative terms (`this month`, `this week`, `> 24 hours`) depend on the configured `REFERENCE_TIMESTAMP` (`2024-03-30 18:06:00` by default).
4. **Heuristic Semantic Validator Coverage**: While the validator catches major SQL and SLA pitfalls (status conflation, `AND`/`OR` precedence, string date math, enum/column mismatch, denominator bugs), novel phrasing outside SQLite capabilities still relies on Ollama's semantic understanding.

---

## 12. Future Improvements & Scalability Considerations

- **Live Streaming / Incremental Ingestion**: Replace rebuild-on-startup with incremental upsert ingestion (e.g., PostgreSQL + DuckDB/SQLite WAL) and dynamic recalculation of rolling IQR baselines as new tickets arrive.
- **Query Embedding Cache (Opt-in) & Faster Model Tiering**: Route simple queries or use a quantized GPU-accelerated model (`vLLM` / Ollama CUDA) while preserving full LLM execution.
- **Multi-turn Session Memory & Semantic Search**: Add hybrid FTS5 or vector embeddings on `issue_summary` for semantic topic clustering (*"login errors vs payment failures"*) rather than `LIKE` keyword matching alone.
- **Per-Priority Dynamic SLAs & Alerts**: Replace the uniform 24h unresolved High/Critical threshold with priority-tier SLAs (e.g., Critical 4h, High 12h, Medium 24h) and webhook/Slack alerting.

---

## 13. UI Screenshots

### Dashboard Overview & NL Query Composer
![Dashboard Overview](docs/screenshots/01_dashboard_overview.jpg)

### Grounded Answer Card & Execution Telemetry
![NL Query Answer](docs/screenshots/02_nl_query_answer.jpg)

### Query Results Table, Executed SQL & Provenance
![SQL and Provenance](docs/screenshots/03_sql_provenance.jpg)

### Statistical & SLA Anomaly Detection Dashboard
![Anomaly Dashboard](docs/screenshots/04_anomaly_dashboard.jpg)
