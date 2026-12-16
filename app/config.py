"""Application configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_file(dotenv_path: Path) -> None:
    """Load key=value pairs from a .env file without overriding existing env vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _parse_bool(value: str, default: bool = False) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    base_dir: Path
    csv_path: Path
    db_path: Path
    reference_timestamp: str
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    ollama_keep_alive: str
    max_repair_attempts: int
    max_result_rows: int
    api_host: str
    api_port: int
    enable_llm_answer_synthesis: bool


def load_settings() -> Settings:
    """Load application settings from environment and optional .env file."""
    _load_dotenv_file(BASE_DIR / ".env")
    return Settings(
        base_dir=BASE_DIR,
        csv_path=_resolve_path(os.getenv("CSV_PATH", "data/support_tickets.csv")),
        db_path=_resolve_path(os.getenv("DB_PATH", "data/tickets.db")),
        reference_timestamp=os.getenv("REFERENCE_TIMESTAMP", "auto").strip() or "auto",
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b").strip() or "qwen2.5-coder:7b",
        ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "15m").strip() or "15m",
        max_repair_attempts=max(0, int(os.getenv("MAX_REPAIR_ATTEMPTS", "2"))),
        max_result_rows=max(100, int(os.getenv("MAX_RESULT_ROWS", "1000"))),
        api_host=os.getenv("API_HOST", "127.0.0.1").strip() or "127.0.0.1",
        api_port=int(os.getenv("API_PORT", "8000")),
        enable_llm_answer_synthesis=_parse_bool(
            os.getenv("ENABLE_LLM_ANSWER_SYNTHESIS", "false"),
            default=False,
        ),
    )
