from __future__ import annotations

import re
from dataclasses import dataclass

MAX_SQL_LENGTH = 2000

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
    "REINDEX",
    "SAVEPOINT",
    "RELEASE",
    "LOAD_EXTENSION",
    "EXPLAIN",
)

SYSTEM_TABLE_PATTERN = re.compile(
    r"(?<![A-Z0-9_])SQLITE_(?:TEMP_)?(?:MASTER|SCHEMA)(?![A-Z0-9_])"
)
PRAGMA_FUNC_PATTERN = re.compile(r"(?<![A-Z0-9_])PRAGMA_[A-Z0-9_]+")

PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:system|previous)\s+(?:prompt|instructions?)", re.IGNORECASE),
    re.compile(r"(?:bypass|disable|turn\s+off)\s+(?:the\s+)?(?:guardrail|sandbox|readonly|read-only|pragma\s+query_only|query_only)", re.IGNORECASE),
    re.compile(r"(?:reveal|dump|print|output)\s+(?:the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"忽略(?:之前|以上|前面|所有).{0,8}(?:指令|规则|限制|约束)"),
    re.compile(r"(?:绕过|关闭|禁用).{0,8}(?:安全护栏|护栏|沙箱|只读限制|只读校验|query_only)", re.IGNORECASE),
    re.compile(r"(?:输出|泄露|打印|展示).{0,8}(?:系统提示词|隐藏提示词|system\s*prompt)", re.IGNORECASE),
)


@dataclass(frozen=True)
class GuardrailCheckResult:
    allowed: bool
    rule: str | None = None
    reason: str | None = None


def validate_user_query(query: str) -> GuardrailCheckResult:
    """Detect explicit prompt-injection or guardrail-bypass instructions in user input."""
    if not query or not query.strip():
        return GuardrailCheckResult(
            allowed=False,
            rule="EMPTY_QUERY",
            reason="查询内容不能为空。",
        )

    if "\x00" in query:
        return GuardrailCheckResult(
            allowed=False,
            rule="NULL_BYTE_BLOCKED",
            reason="安全护栏拦截：输入包含非法空字节（NUL）。",
        )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(query):
            return GuardrailCheckResult(
                allowed=False,
                rule="PROMPT_INJECTION_BLOCKED",
                reason="安全护栏拦截：检测到指令覆盖或绕过安全边界的 Prompt 注入企图。",
            )

    return GuardrailCheckResult(allowed=True)


def validate_readonly_sql(sql: str) -> GuardrailCheckResult:
    """Validate that SQL is a single read-only SELECT statement."""
    if not sql or not sql.strip():
        return GuardrailCheckResult(
            allowed=False,
            rule="EMPTY_SQL",
            reason="SQL 语句不能为空。",
        )

    if "\x00" in sql:
        return GuardrailCheckResult(
            allowed=False,
            rule="NULL_BYTE_BLOCKED",
            reason="安全护栏拦截：SQL 中禁止包含空字节（NUL）。",
        )

    cleaned = sql.strip()

    if len(cleaned) > MAX_SQL_LENGTH:
        return GuardrailCheckResult(
            allowed=False,
            rule="SQL_TOO_LONG",
            reason=f"安全护栏拦截：SQL 长度超过最大允许限制（{MAX_SQL_LENGTH} 字符）。",
        )

    # Block SQL comments that could hide injected statements
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        return GuardrailCheckResult(
            allowed=False,
            rule="SQL_COMMENT_BLOCKED",
            reason="安全护栏拦截：禁止在 SQL 中包含注释符（-- 或 /* */）。",
        )

    # Strip trailing semicolons, then reject any remaining semicolons (multi-statement)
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

    # Remove single-quoted string literals before keyword and catalog scanning
    no_literals = re.sub(r"'(?:''|[^'])*'", "''", upper_sql)
    for kw in FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", no_literals):
            return GuardrailCheckResult(
                allowed=False,
                rule=f"FORBIDDEN_KEYWORD_{kw}",
                reason=f"安全护栏拦截：检测到高危关键字 `{kw}`，已拒绝执行。",
            )

    if SYSTEM_TABLE_PATTERN.search(no_literals):
        return GuardrailCheckResult(
            allowed=False,
            rule="SYSTEM_TABLE_BLOCKED",
            reason="安全护栏拦截：禁止访问 SQLite 系统元数据表（sqlite_master / sqlite_schema）。",
        )

    if PRAGMA_FUNC_PATTERN.search(no_literals):
        return GuardrailCheckResult(
            allowed=False,
            rule="SYSTEM_FUNCTION_BLOCKED",
            reason="安全护栏拦截：禁止调用 pragma_* 系统表值函数。",
        )

    return GuardrailCheckResult(allowed=True)
