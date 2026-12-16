"""SQLite database initialization, analytical view setup, and read-only query execution."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

from app.ingestion import IngestedDataset
from app.models import AgentSummaryRow, DatasetSummary


class DatabaseQueryError(Exception):
    """Raised when SQLite fails to execute a validated query."""


def _py_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _py_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _py_str(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


class TicketDatabase:
    """Manages SQLite persistence and read-only analytical query execution."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._summary_cache: DatasetSummary | None = None

    def initialize(self, ingested: IngestedDataset) -> None:
        """Create/rebuild the SQLite tables, indexes, and analytical view from ingested data."""
        df = ingested.df
        temp_db = self.db_path.with_suffix(".tmp.db")
        if temp_db.exists():
            temp_db.unlink()

        conn = sqlite3.connect(temp_db, timeout=10.0)
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute(
                """
                CREATE TABLE tickets (
                    ticket_id TEXT PRIMARY KEY COLLATE NOCASE,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    category TEXT NOT NULL COLLATE NOCASE,
                    priority TEXT NOT NULL COLLATE NOCASE,
                    status TEXT NOT NULL COLLATE NOCASE,
                    is_resolved INTEGER NOT NULL,
                    is_unresolved INTEGER NOT NULL,
                    response_time_hrs REAL,
                    resolution_time_hrs REAL,
                    open_age_hrs REAL,
                    effective_elapsed_hrs REAL,
                    is_resolution_outlier INTEGER NOT NULL,
                    agent_id TEXT NOT NULL COLLATE NOCASE,
                    customer_rating INTEGER,
                    issue_summary TEXT NOT NULL
                );
                """
            )

            rows_to_insert = [
                (
                    _py_str(r.ticket_id),
                    _py_str(r.created_at),
                    _py_str(r.resolved_at),
                    _py_str(r.category),
                    _py_str(r.priority),
                    _py_str(r.status),
                    int(r.is_resolved),
                    int(r.is_unresolved),
                    _py_float(r.response_time_hrs),
                    _py_float(r.resolution_time_hrs),
                    _py_float(r.open_age_hrs),
                    _py_float(r.effective_elapsed_hrs),
                    int(r.is_resolution_outlier),
                    _py_str(r.agent_id),
                    _py_int(r.customer_rating),
                    _py_str(r.issue_summary) or "",
                )
                for r in df.itertuples(index=False)
            ]

            conn.executemany(
                """
                INSERT INTO tickets (
                    ticket_id, created_at, resolved_at, category, priority, status,
                    is_resolved, is_unresolved, response_time_hrs, resolution_time_hrs,
                    open_age_hrs, effective_elapsed_hrs, is_resolution_outlier,
                    agent_id, customer_rating, issue_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

            conn.executescript(
                """
                CREATE INDEX idx_tickets_status ON tickets(status);
                CREATE INDEX idx_tickets_priority ON tickets(priority);
                CREATE INDEX idx_tickets_category ON tickets(category);
                CREATE INDEX idx_tickets_agent ON tickets(agent_id);
                CREATE INDEX idx_tickets_created_at ON tickets(created_at);
                CREATE INDEX idx_tickets_resolved_at ON tickets(resolved_at);
                CREATE INDEX idx_tickets_outlier ON tickets(is_resolution_outlier);

                CREATE VIEW tickets_view AS
                SELECT
                    ticket_id,
                    created_at,
                    resolved_at,
                    category,
                    priority,
                    status,
                    is_resolved,
                    is_unresolved,
                    response_time_hrs,
                    resolution_time_hrs,
                    open_age_hrs,
                    effective_elapsed_hrs,
                    is_resolution_outlier,
                    agent_id,
                    customer_rating,
                    issue_summary
                FROM tickets;
                """
            )
            conn.commit()
        finally:
            conn.close()

        # Replace target DB atomically where supported
        temp_db.replace(self.db_path)
        self._summary_cache = self._build_summary(ingested)

    def _readonly_uri(self) -> str:
        # Convert path to POSIX URI so Windows drive letters work reliably with ?mode=ro
        posix_path = self.db_path.as_posix()
        if not posix_path.startswith("/"):
            posix_path = "/" + posix_path
        return f"file://{quote(posix_path)}?mode=ro"

    def execute_readonly_query(
        self,
        sql: str,
        max_rows: int = 1000,
        max_vm_steps: int = 5_000_000,
    ) -> tuple[list[str], list[dict[str, Any]], float]:
        """Execute a validated SELECT query in strict SQLite read-only mode."""
        t0 = time.perf_counter()
        steps = 0

        def _progress_guard() -> int:
            nonlocal steps
            steps += 10_000
            return 1 if steps > max_vm_steps else 0

        conn = sqlite3.connect(self._readonly_uri(), uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.set_progress_handler(_progress_guard, 10_000)
        try:
            cursor = conn.execute(sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            rows_slice = fetched[:max_rows]
            results = [{col: row[col] for col in columns} for row in rows_slice]
            if truncated and len(results) == max_rows:
                # Caller inspects row_count vs max_rows if needed; capped purely as OOM safety.
                pass
            db_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return columns, results, db_time_ms
        except sqlite3.Error as exc:
            raise DatabaseQueryError(str(exc)) from exc
        finally:
            conn.close()

    def _build_summary(self, ingested: IngestedDataset) -> DatasetSummary:
        ref = ingested.reference_dates
        _, agg_rows, _ = self.execute_readonly_query(
            """
            SELECT
                COUNT(*) AS total_tickets,
                MIN(created_at) AS created_at_min,
                MAX(created_at) AS created_at_max,
                MAX(resolved_at) AS resolved_at_max,
                ROUND(AVG(response_time_hrs), 2) AS avg_response_time_hrs,
                ROUND(AVG(CASE WHEN is_resolved = 1 THEN resolution_time_hrs END), 2) AS avg_resolution_time_hrs,
                ROUND(AVG(customer_rating), 2) AS avg_customer_rating,
                COUNT(customer_rating) AS rated_ticket_count,
                COUNT(DISTINCT agent_id) AS agent_count
            FROM tickets_view
            """
        )
        agg = agg_rows[0]

        _, status_rows, _ = self.execute_readonly_query(
            "SELECT status, COUNT(*) AS cnt FROM tickets_view GROUP BY status ORDER BY cnt DESC"
        )
        _, priority_rows, _ = self.execute_readonly_query(
            "SELECT priority, COUNT(*) AS cnt FROM tickets_view GROUP BY priority ORDER BY cnt DESC"
        )
        _, category_rows, _ = self.execute_readonly_query(
            "SELECT category, COUNT(*) AS cnt FROM tickets_view GROUP BY category ORDER BY cnt DESC"
        )
        _, agent_rows, _ = self.execute_readonly_query(
            """
            SELECT
                agent_id,
                COUNT(*) AS total_tickets,
                SUM(CASE WHEN status = 'Resolved' THEN 1 ELSE 0 END) AS resolved_tickets,
                SUM(CASE WHEN status = 'Open' THEN 1 ELSE 0 END) AS open_tickets,
                SUM(CASE WHEN status = 'Escalated' THEN 1 ELSE 0 END) AS escalated_tickets,
                ROUND(AVG(CASE WHEN status = 'Resolved' THEN resolution_time_hrs END), 2) AS avg_resolution_time_hrs,
                ROUND(AVG(customer_rating), 2) AS avg_customer_rating
            FROM tickets_view
            GROUP BY agent_id
            ORDER BY resolved_tickets DESC, avg_customer_rating DESC, agent_id ASC
            """
        )

        return DatasetSummary(
            total_tickets=int(agg["total_tickets"]),
            reference_timestamp=ref.reference_timestamp,
            created_at_min=str(agg["created_at_min"]),
            created_at_max=str(agg["created_at_max"]),
            resolved_at_max=str(agg["resolved_at_max"]) if agg["resolved_at_max"] else None,
            iqr_upper_fence_hrs=round(ref.iqr_upper_fence_hrs, 2),
            status_counts={str(r["status"]): int(r["cnt"]) for r in status_rows},
            priority_counts={str(r["priority"]): int(r["cnt"]) for r in priority_rows},
            category_counts={str(r["category"]): int(r["cnt"]) for r in category_rows},
            avg_response_time_hrs=_py_float(agg["avg_response_time_hrs"]),
            avg_resolution_time_hrs=_py_float(agg["avg_resolution_time_hrs"]),
            avg_customer_rating=_py_float(agg["avg_customer_rating"]),
            rated_ticket_count=int(agg["rated_ticket_count"]),
            agent_count=int(agg["agent_count"]),
            agent_leaderboard=[AgentSummaryRow(**r) for r in agent_rows],
            ingestion_audit=ingested.audit,
        )

    def get_summary(self) -> DatasetSummary:
        """Return cached dataset summary built during initialization."""
        if self._summary_cache is None:
            raise RuntimeError("TicketDatabase has not been initialized.")
        return self._summary_cache
