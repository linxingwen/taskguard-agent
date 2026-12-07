from __future__ import annotations

import re
from dataclasses import dataclass

FORBIDDEN_SQL_KEYWORDS = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "PRAGMA",
    "ATTACH",
    "DETACH",
    "REPLACE",
    "TRUNCATE",
    "CREATE",
    "VACUUM",
)


@dataclass(frozen=True)
class GuardrailCheckResult:
    allowed: bool
    rule: str | None = None
    reason: str | None = None


def validate_readonly_sql(sql: str) -> GuardrailCheckResult:
    """Validate that SQL is a single read-only SELECT statement."""
    if not sql or not sql.strip():
        return GuardrailCheckResult(
            allowed=False,
            rule="EMPTY_SQL",
            reason="SQL 语句不能为空。",
        )

    cleaned = sql.strip()

    # Block SQL comments that could hide injected statements
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        return GuardrailCheckResult(
            allowed=False,
            rule="SQL_COMMENT_BLOCKED",
            reason="安全护栏拦截：禁止在 SQL 中包含注释符（-- 或 /* */）。",
        )

    # Strip a single trailing semicolon, then reject any remaining semicolons (multi-statement)
    without_trailing = cleaned.rstrip(";").strip()
    if ";" in without_trailing:
        return GuardrailCheckResult(
            allowed=False,
            rule="MULTI_STATEMENT_BLOCKED",
            reason="安全护栏拦截：禁止多语句执行（检测到分号注入风险）。",
        )

    # Must start with SELECT (or WITH ... SELECT)
    upper_sql = without_trailing.upper()
    if not re.match(r"^(SELECT|WITH)\b", upper_sql):
        return GuardrailCheckResult(
            allowed=False,
            rule="NON_SELECT_BLOCKED",
            reason="安全护栏拦截：仅允许只读 SELECT 查询。",
        )

    # Check forbidden keywords as whole words outside string literals
    # Remove single-quoted string literals before keyword scanning
    no_literals = re.sub(r"'(?:''|[^'])*'", "''", upper_sql)
    for kw in FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", no_literals):
            return GuardrailCheckResult(
                allowed=False,
                rule=f"FORBIDDEN_KEYWORD_{kw}",
                reason=f"安全护栏拦截：检测到高危关键字 `{kw}`，已拒绝执行。",
            )

    return GuardrailCheckResult(allowed=True)
