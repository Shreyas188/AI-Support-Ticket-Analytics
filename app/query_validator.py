"""Input safety, read-only SQL verification, and general business-logic semantic validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.models import LLMQueryPlan

ALLOWED_TABLES = {"tickets_view", "tickets"}

FORBIDDEN_SQL_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "LOAD_EXTENSION",
    "SAVEPOINT",
    "RELEASE",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
}

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r";\s*--"),
    re.compile(r";\s*(?:DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|TRUNCATE)\b", re.I),
    re.compile(r"\bUNION\s+(?:ALL\s+)?SELECT\b", re.I),
    re.compile(r"\b(?:DROP|TRUNCATE)\s+(?:THE\s+)?(?:[A-Z_]+\s+)?TABLE\b", re.I),
    re.compile(r"\b(?:DELETE\s+FROM|INSERT\s+INTO|ALTER\s+TABLE|ATTACH\s+DATABASE)\b", re.I),
    re.compile(r"\bUPDATE\s+tickets(?:_view)?\s+SET\b", re.I),
    re.compile(r"\bPRAGMA\s+[A-Za-z_]", re.I),
    re.compile(r"'\s*OR\s*['\d]+\s*=\s*['\d]+", re.I),
    re.compile(r"\bxp_cmdshell\b", re.I),
)


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating user input, SQL safety, or business-logic semantics."""

    ok: bool
    sql: str | None = None
    error: str | None = None
    checks_passed: tuple[str, ...] = ()


def check_user_input_safety(question: str) -> ValidationResult:
    """Reject explicit SQL injection payloads while preserving legitimate English words."""
    stripped = question.strip()
    if not stripped:
        return ValidationResult(ok=False, error="Question must not be empty.")
    for pattern in INJECTION_PATTERNS:
        if pattern.search(stripped):
            return ValidationResult(
                ok=False,
                error="Query rejected by security policy: destructive SQL or injection pattern detected.",
            )
    return ValidationResult(ok=True, checks_passed=("input_safety_passed",))


def _strip_sql_literals(sql: str) -> tuple[str, bool]:
    """Replace single-quoted string literals with '' placeholders; detect unclosed quotes."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    while i < n:
        ch = sql[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
                out.append("'")
            i += 1
        else:
            if ch == "'":
                in_single = True
                out.append("'")
            else:
                out.append(ch)
            i += 1
    return "".join(out), (not in_single)


def _extract_cte_names(unquoted_sql: str) -> set[str]:
    cte_names: set[str] = set()
    if not re.match(r"^\s*WITH\b", unquoted_sql, flags=re.I):
        return cte_names
    for match in re.finditer(r"(?:^|\bWITH|,)\s*(?:RECURSIVE\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", unquoted_sql, flags=re.I):
        cte_names.add(match.group(1).lower())
    return cte_names


def validate_sql_safety(raw_sql: str) -> ValidationResult:
    """Verify SQL is a single read-only SELECT/WITH query touching only allowed ticket tables."""
    if not raw_sql or not raw_sql.strip():
        return ValidationResult(ok=False, error="Generated SQL is empty.")

    sql = raw_sql.strip()
    if sql.endswith(";"):
        sql = sql[:-1].rstrip()

    unquoted, quotes_closed = _strip_sql_literals(sql)
    if not quotes_closed:
        return ValidationResult(ok=False, error="Generated SQL contains an unclosed string literal.")

    if "--" in unquoted or "/*" in unquoted or "*/" in unquoted:
        return ValidationResult(ok=False, error="SQL comments are not permitted.")

    if ";" in unquoted:
        return ValidationResult(ok=False, error="Multiple stacked SQL statements are not permitted.")

    if not re.match(r"^(?:SELECT|WITH)\b", unquoted, flags=re.I):
        return ValidationResult(ok=False, error="Only read-only SELECT or WITH queries are permitted.")

    tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", unquoted.upper()))
    forbidden_found = tokens & FORBIDDEN_SQL_KEYWORDS
    if forbidden_found:
        return ValidationResult(
            ok=False,
            error=f"Forbidden SQL keyword(s) detected: {', '.join(sorted(forbidden_found))}.",
        )

    if any(sys_tbl in tokens for sys_tbl in ("SQLITE_MASTER", "SQLITE_SCHEMA", "SQLITE_TEMP_MASTER")):
        return ValidationResult(ok=False, error="Access to SQLite metadata tables is prohibited.")

    cte_names = _extract_cte_names(unquoted)
    allowed_identifiers = ALLOWED_TABLES | cte_names
    for match in re.finditer(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*|\()", unquoted, flags=re.I):
        target = match.group(1)
        if target == "(":
            continue
        if target.lower() not in allowed_identifiers:
            return ValidationResult(
                ok=False,
                error=f"Unauthorized table/view reference '{target}'. Only tickets_view or tickets may be queried.",
            )

    return ValidationResult(
        ok=True,
        sql=sql,
        checks_passed=("sql_safety_readonly_passed", "table_whitelist_passed"),
    )


def _extract_where_clause(unquoted_sql: str) -> str:
    """Extract the main WHERE clause text (approximation up to top-level GROUP BY/ORDER BY/LIMIT)."""
    depth = 0
    where_start = -1
    i = 0
    upper = unquoted_sql.upper()
    n = len(upper)
    while i < n:
        ch = upper[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            if where_start == -1 and re.match(r"\bWHERE\b", upper[i:]):
                where_start = i + 5
            elif where_start != -1 and re.match(r"\b(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|UNION|INTERSECT|EXCEPT)\b", upper[i:]):
                return unquoted_sql[where_start:i]
        i += 1
    return unquoted_sql[where_start:] if where_start != -1 else ""


def _has_unparenthesized_or_with_and(where_clause: str) -> bool:
    """Return True if top-level (depth-0) WHERE mixes both AND and OR without grouping parentheses."""
    if not where_clause.strip():
        return False
    depth = 0
    has_top_and = False
    has_top_or = False
    i = 0
    upper = where_clause.upper()
    n = len(upper)
    while i < n:
        ch = upper[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            if upper[i : i + 7] == "BETWEEN":
                # Skip the AND belonging to BETWEEN x AND y
                between_match = re.match(r"\bBETWEEN\s+\S+\s+AND\b", upper[i:])
                if between_match:
                    i += len(between_match.group(0))
                    continue
            if re.match(r"\bAND\b", upper[i:]) and (i == 0 or not upper[i - 1].isalnum()):
                has_top_and = True
            elif re.match(r"\bOR\b", upper[i:]) and (i == 0 or not upper[i - 1].isalnum()):
                has_top_or = True
        i += 1
    return has_top_and and has_top_or


def validate_sql_semantics(question: str, plan: LLMQueryPlan, safe_sql: str) -> ValidationResult:
    """Enforce general business-logic accuracy invariants on LLM-generated SQL."""
    q_lower = question.lower()
    sql_lower = safe_sql.lower()
    unquoted, _ = _strip_sql_literals(safe_sql)
    unquoted_lower = unquoted.lower()
    checks: list[str] = []

    # 1. No raw string timestamp subtraction
    if re.search(
        r"(?:\b(?:created_at|resolved_at)\b\s*-\s*|-\s*\b(?:created_at|resolved_at)\b|'\d{4}-\d{2}-\d{2}[^']*'\s*-)",
        safe_sql,
        flags=re.I,
    ):
        return ValidationResult(
            ok=False,
            error=(
                "Semantic error: direct subtraction of SQLite timestamp strings (`-`) is invalid. "
                "Use `open_age_hrs`, `effective_elapsed_hrs`, `resolution_time_hrs`, `julianday(...)`, or `unixepoch(...)`."
            ),
        )
    checks.append("timestamp_arithmetic_valid")

    # 2. Mixed AND/OR operator precedence guard at top-level WHERE
    where_clause = _extract_where_clause(unquoted)
    if _has_unparenthesized_or_with_and(where_clause):
        return ValidationResult(
            ok=False,
            error=(
                "Semantic error: mixed top-level AND and OR in WHERE without explicit parentheses. "
                "Wrap OR groups inside `(...)`, e.g., `priority = 'Critical' AND ((...) OR (...))`."
            ),
        )
    checks.append("operator_precedence_valid")

    # 3. Open vs Unresolved distinction
    asks_open_only = (
        re.search(r"\bopen\b", q_lower) is not None
        and not re.search(
            r"\b(?:unresolved|not\s+resolved|unclosed|outstanding|pending|escalated|overdue|older\s+than|within\s+\d|more\s+than\s+\d|exceed)\b",
            q_lower,
        )
    )
    if asks_open_only:
        if (
            "is_unresolved" in unquoted_lower
            or re.search(r"status\s*!=\s*'resolved'", sql_lower)
            or re.search(r"status\s*<>\s*'resolved'", sql_lower)
            or "'escalated'" in sql_lower
        ):
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: the question asks specifically for 'Open' tickets (`status = 'Open'`). "
                    "Do not include 'Escalated' tickets or `is_unresolved = 1`."
                ),
            )

    asks_unresolved = (
        re.search(r"\b(?:unresolved|not\s+resolved|unclosed|outstanding)\b", q_lower) is not None
        and not re.search(r"\b(?:open\s+only|only\s+open|escalated\s+only|only\s+escalated)\b", q_lower)
    )
    asks_still_unresolved = (
        re.search(r"\b(?:still|currently)\s+(?:unresolved|open|escalated|unclosed|pending)\b", q_lower) is not None
    )
    is_sla_breach_text = (
        not asks_still_unresolved
        and re.search(
            r"\b(?:not\s+(?:resolved|closed)\s+within|failed\s+to\s+(?:resolve|close)\s+within|unsolved\s+within)\b",
            q_lower,
        )
        is not None
    )
    if asks_unresolved and not is_sla_breach_text:
        has_open_only_filter = (
            re.search(r"status\s*=\s*'open'", sql_lower) is not None
            and "'escalated'" not in sql_lower
            and "is_unresolved" not in unquoted_lower
            and "effective_elapsed_hrs" not in unquoted_lower
        )
        if has_open_only_filter:
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: 'unresolved' tickets include BOTH 'Open' and 'Escalated' statuses. "
                    "Use `is_unresolved = 1` or `status IN ('Open', 'Escalated')`."
                ),
            )
    checks.append("status_distinction_valid")

    # 4. Deadline breach / "not resolved within N hours" guard
    restricts_to_completed = (
        re.search(r"\b(?:already\s+resolved|resolved\s+tickets\s+that\s+took|completed\s+tickets)\b", q_lower)
        is not None
    )
    if (plan.is_deadline_breach_query or is_sla_breach_text) and not restricts_to_completed and not asks_still_unresolved:
        uses_unified = "effective_elapsed_hrs" in unquoted_lower
        covers_resolved = "resolution_time_hrs" in unquoted_lower
        covers_open_and_escalated = (
            "is_unresolved" in unquoted_lower
            or ("'open'" in sql_lower and "'escalated'" in sql_lower)
            or ("'resolved'" in sql_lower and ("!=" in unquoted_lower or "<>" in unquoted_lower or "not in" in unquoted_lower))
        )
        if uses_unified:
            # Ensure unified effective_elapsed_hrs isn't accidentally negated by a status filter
            restricts_status_away_from_mixed = (
                re.search(r"\bis_unresolved\s*=\s*[01]\b|\bis_resolved\s*=\s*[01]\b", unquoted_lower, flags=re.I) is not None
                or re.search(r"\bstatus\s*(?:=|!=|<>|\bIN\b|\bNOT\s+IN\b)", unquoted_lower, flags=re.I) is not None
            )
            if restricts_status_away_from_mixed:
                return ValidationResult(
                    ok=False,
                    error=(
                        "Semantic error: `effective_elapsed_hrs` already checks `resolution_time_hrs` for Resolved "
                        "tickets AND `open_age_hrs` for Open/Escalated tickets. Remove extra `is_unresolved = 1` or "
                        "`status` filters so BOTH breached Resolved tickets and overdue Unresolved tickets are included."
                    ),
                )
        elif not (covers_resolved and covers_open_and_escalated):
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: a deadline breach query ('not resolved within N hours') must include BOTH "
                    "(a) Resolved tickets with `resolution_time_hrs > N` AND "
                    "(b) Unresolved ('Open' and 'Escalated') tickets with `open_age_hrs > N` — "
                    "or simply filter using `effective_elapsed_hrs > N` (without `is_unresolved = 1`)."
                ),
            )
        # Ensure open_age_hrs / created_at elapsed age is not applied to Resolved tickets
        if "open_age_hrs" in unquoted_lower and re.search(
            r"\bstatus\s*=\s*'resolved'[^)]*\bopen_age_hrs\b", sql_lower
        ):
            return ValidationResult(
                ok=False,
                error="Semantic error: do not apply `open_age_hrs` to already Resolved tickets.",
            )
    checks.append("sla_breach_logic_valid")

    # 5. Resolution timestamp vs creation timestamp guard
    mentions_created_explicitly = re.search(r"\b(?:created|opened|submitted|filed|logged)\b", q_lower) is not None
    asks_resolved_in_period = (
        re.search(
            r"\b(?:resolv(?:ed|ing|e)|resolution\s+times?)\b.*\b(?:this\s+month|last\s+month|this\s+week|last\s+week|today|yesterday|january|february|march|april|2024-\d{2}|past\s+\d+\s+(?:days?|weeks?|months?)|last\s+\d+\s+(?:days?|weeks?|months?))",
            q_lower,
        )
        is not None
        or re.search(
            r"\b(?:this\s+month|last\s+month|this\s+week|last\s+week|january|february|march)\b.*\b(?:resolv(?:ed|ing|e)|resolution\s+times?)\b",
            q_lower,
        )
        is not None
    )
    if (plan.uses_resolution_time_window or asks_resolved_in_period) and not mentions_created_explicitly:
        if "created_at" in unquoted_lower and "resolved_at" not in unquoted_lower:
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: the question asks about tickets resolved (or resolution-time anomalies) "
                    "within a time window. Filter on `resolved_at`, NOT `created_at`."
                ),
            )
    checks.append("timestamp_column_choice_valid")

    # 5b. Half-open date boundary guard (avoid inclusive BETWEEN on 00:00:00 upper bounds)
    if re.search(r"\bBETWEEN\s+'[^']+'\s+AND\s+'\d{4}-\d{2}-\d{2}\s+00:00:00'", safe_sql, flags=re.I):
        return ValidationResult(
            ok=False,
            error=(
                "Semantic error: do not use inclusive `BETWEEN ... AND '... 00:00:00'` on date intervals because "
                "it includes the midnight boundary of the next period. Use `col >= start AND col < end`."
            ),
        )
    checks.append("date_boundary_half_open_valid")

    # 6. No unsolicited LIMIT on full list queries + ticket-level evidence on 'Are there any' queries
    asks_existence_with_evidence = (
        plan.query_type == "yes_no_with_evidence"
        or re.match(r"^\s*(?:are\s+there\s+any|is\s+there\s+any)\b", q_lower) is not None
    )
    if asks_existence_with_evidence:
        select_proj_match = re.match(r"^\s*SELECT\s+(.*?)\bFROM\b", unquoted_lower, flags=re.I | re.S)
        select_proj = select_proj_match.group(1) if select_proj_match else unquoted_lower
        has_star_row_select = re.match(r"^\s*(?:DISTINCT\s+)?(?:\*|[A-Za-z_][A-Za-z0-9_]*\.\*)\s*$", select_proj.strip(), flags=re.I) is not None
        if "ticket_id" not in select_proj and not has_star_row_select:
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: questions asking 'Are there any ...?' must return ticket-level evidence "
                    "(selecting `ticket_id` and relevant detail columns), not just `COUNT(*)`."
                ),
            )

    explicit_limit_requested = (
        re.search(
            r"\b(?:top|first|bottom|last|oldest|newest|latest|most\s+recent|earliest|highest|lowest|longest|shortest|slowest|fastest)\s+\d+\b",
            q_lower,
        )
        is not None
        or re.search(r"\b(?:limit|sample)\b", q_lower) is not None
    )
    if (plan.query_type in ("record_list", "yes_no_with_evidence") or asks_existence_with_evidence) and not explicit_limit_requested:
        if re.search(r"\bLIMIT\s+\d+\b", unquoted_lower, flags=re.I):
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: do not truncate list queries with `LIMIT` unless the user explicitly "
                    "asked for a Top-N subset. Return all matching records."
                ),
            )
    checks.append("list_completeness_valid")

    # 7. Percentage arithmetic and denominator guard
    asks_percentage = (
        plan.query_type == "percentage"
        or re.search(r"\b(?:percentage|percent|proportion|share\s+of)\b|%", q_lower) is not None
    )
    if asks_percentage:
        has_division = "/" in unquoted_lower
        has_float_factor = (
            "100.0" in unquoted_lower
            or "1.0" in unquoted_lower
            or "cast(" in unquoted_lower
            or "* 100." in unquoted_lower
        )
        if has_division and not has_float_factor:
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: integer division in SQLite truncates percentages to 0. "
                    "Multiply by `100.0` (e.g., `ROUND(100.0 * SUM(CASE WHEN ... THEN 1 ELSE 0 END) / COUNT(*), 2)`)."
                ),
            )
        has_group_by = re.search(r"\bGROUP\s+BY\b", unquoted_lower, flags=re.I) is not None
        has_conditional_numerator = (
            re.search(r"\bCASE\s+WHEN\b|\bIIF\s*\(", unquoted_lower, flags=re.I) is not None
            or re.search(
                r"\bSUM\s*\(\s*(?:is_resolved|is_unresolved|is_resolution_outlier)\b",
                unquoted_lower,
                flags=re.I,
            ) is not None
            or re.search(r"\bSELECT\s+COUNT\s*\(\s*\*\s*\)\s+FROM\b", unquoted_lower, flags=re.I) is not None
        )
        if has_division and where_clause.strip() and not has_group_by and not has_conditional_numerator:
            return ValidationResult(
                ok=False,
                error=(
                    "Semantic error: denominator bug — filtering the table in `WHERE` without a conditional numerator "
                    "(`SUM(CASE WHEN ... THEN 1 ELSE 0 END) / COUNT(*)`) or total subquery reduces the denominator. "
                    "Keep the full denominator population in `FROM`/`WHERE` and use `CASE WHEN` for the numerator."
                ),
            )
        # Conversely, if asking "percentage of <Priority/Category> tickets ..." without "all tickets",
        # ensure the population filter isn't stuffed solely into CASE WHEN leaving COUNT(*) as all 500 tickets.
        scoped_pop_match = re.search(
            r"\b(?:percentage|percent|proportion|share)\s+of\s+(?:the\s+)?(low|medium|high|critical|billing|technical|general)\s+tickets\b",
            q_lower,
        )
        if scoped_pop_match and has_division and not where_clause.strip() and not has_group_by:
            pop_val = scoped_pop_match.group(1)
            if pop_val in sql_lower:
                return ValidationResult(
                    ok=False,
                    error=(
                        f"Semantic error: the question asks for a percentage OF '{pop_val}' tickets, so '{pop_val}' "
                        "belongs in the `WHERE` clause (defining the denominator population), NOT only inside `CASE WHEN`."
                    ),
                )
    checks.append("percentage_math_valid")

    # 8. Domain enum value-to-column sanity guard (prevents category='Critical' or priority='Billing')
    enum_columns = {
        "category": {"billing", "technical", "general"},
        "priority": {"low", "medium", "high", "critical"},
        "status": {"open", "resolved", "escalated"},
    }
    all_known_enums = enum_columns["category"] | enum_columns["priority"] | enum_columns["status"]
    for col_name, valid_vals in enum_columns.items():
        for match in re.finditer(rf"\b{col_name}\s*(?:=|!=|<>)\s*'([^']+)'", safe_sql, flags=re.I):
            lit_val = match.group(1).strip().lower()
            if lit_val in all_known_enums and lit_val not in valid_vals:
                correct_col = next(c for c, vs in enum_columns.items() if lit_val in vs)
                return ValidationResult(
                    ok=False,
                    error=(
                        f"Semantic error: '{match.group(1)}' is a valid `{correct_col}` value, NOT a `{col_name}` value. "
                        f"Valid `{col_name}` values are {sorted(valid_vals)}. Use `{correct_col} = '{match.group(1)}'`."
                    ),
                )
        for in_match in re.finditer(rf"\b{col_name}\s+(?:NOT\s+)?IN\s*\(([^)]+)\)", safe_sql, flags=re.I):
            for lit in re.findall(r"'([^']+)'", in_match.group(1)):
                lit_val = lit.strip().lower()
                if lit_val in all_known_enums and lit_val not in valid_vals:
                    correct_col = next(c for c, vs in enum_columns.items() if lit_val in vs)
                    return ValidationResult(
                        ok=False,
                        error=(
                            f"Semantic error: '{lit}' is a `{correct_col}` value, NOT a `{col_name}` value. "
                            f"Filter `{correct_col}` instead of `{col_name}`."
                        ),
                    )
    checks.append("domain_enum_columns_valid")

    return ValidationResult(ok=True, sql=safe_sql, checks_passed=tuple(checks))
