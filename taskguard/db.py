from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "taskguard.db"
ALLOWED_BUSINESS_TABLES: tuple[str, ...] = ("products", "orders", "error_logs")


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path else DEFAULT_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_readonly_connection(
    db_path: Path | str | None = None,
    timeout: float = 5.0,
) -> sqlite3.Connection:
    target = (Path(db_path) if db_path else DEFAULT_DB_PATH).resolve()
    uri = f"{target.as_uri()}?mode=ro"
    conn = sqlite3.connect(
        uri,
        uri=True,
        timeout=timeout,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str | None = None) -> Path:
    target = Path(db_path) if db_path else DEFAULT_DB_PATH
    conn = get_connection(target)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            DROP TABLE IF EXISTS orders;
            DROP TABLE IF EXISTS products;
            DROP TABLE IF EXISTS error_logs;

            CREATE TABLE products (
                id INTEGER PRIMARY KEY,
                sku TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                price REAL NOT NULL,
                stock INTEGER NOT NULL
            );

            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                order_no TEXT NOT NULL UNIQUE,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL,
                total_amount REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (product_id) REFERENCES products(id)
            );

            CREATE TABLE error_logs (
                id INTEGER PRIMARY KEY,
                service_name TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                error_type TEXT NOT NULL,
                message TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        products_data = [
            (1, "SKU-1001", "机械键盘 K8", "外设", 399.0, 42),
            (2, "SKU-1002", "无线鼠标 M3", "外设", 199.0, 3),
            (3, "SKU-1003", "4K 显示器 U27", "显示器", 2199.0, 0),
            (4, "SKU-1004", "Type-C 扩展坞", "配件", 149.0, 85),
            (5, "SKU-1005", "降噪耳机 H5", "音频", 699.0, 12),
        ]
        cur.executemany(
            "INSERT INTO products (id, sku, name, category, price, stock) VALUES (?, ?, ?, ?, ?, ?)",
            products_data,
        )

        orders_data = [
            (1, "ORD-20261201-01", 1, 2, 798.0, "completed", "2026-12-01 10:15:00"),
            (2, "ORD-20261201-02", 2, 1, 199.0, "completed", "2026-12-01 14:20:00"),
            (3, "ORD-20261202-03", 3, 1, 2199.0, "failed_out_of_stock", "2026-12-02 09:05:00"),
            (4, "ORD-20261202-04", 1, 1, 399.0, "completed", "2026-12-02 16:40:00"),
            (5, "ORD-20261203-05", 5, 2, 1398.0, "refunded", "2026-12-03 11:30:00"),
            (6, "ORD-20261204-06", 4, 3, 447.0, "completed", "2026-12-04 18:10:00"),
            (7, "ORD-20261205-07", 2, 2, 398.0, "pending_payment", "2026-12-05 20:00:00"),
        ]
        cur.executemany(
            "INSERT INTO orders (id, order_no, product_id, quantity, total_amount, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            orders_data,
        )

        error_logs_data = [
            (1, "order-service", 502, "BadGateway", "Upstream payment-gateway timeout after 3000ms", 3012, "2026-12-07 18:10:00"),
            (2, "order-service", 502, "BadGateway", "Upstream payment-gateway connection reset", 2850, "2026-12-07 18:12:00"),
            (3, "inventory-service", 409, "StockConflict", "SKU-1003 stock is 0, cannot reserve", 45, "2026-12-07 18:15:00"),
            (4, "search-service", 504, "GatewayTimeout", "Vector index query latency spike > 1500ms", 1820, "2026-12-07 18:20:00"),
            (5, "payment-gateway", 500, "DBPoolExhausted", "Connection pool max_size=50 exhausted", 4100, "2026-12-07 18:22:00"),
            (6, "order-service", 200, "OK", "Order ORD-20261205-07 created", 62, "2026-12-07 18:25:00"),
        ]
        cur.executemany(
            "INSERT INTO error_logs (id, service_name, status_code, error_type, message, latency_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            error_logs_data,
        )
        conn.commit()
    finally:
        conn.close()
    return target


def inspect_business_schema(db_path: Path | str | None = None) -> dict[str, list[dict[str, str]]]:
    """Read column definitions for allowlisted business tables using a read-only connection."""
    conn = get_readonly_connection(db_path)
    try:
        conn.execute("PRAGMA query_only = ON;")
        schema: dict[str, list[dict[str, str]]] = {}
        for table in ALLOWED_BUSINESS_TABLES:
            cur = conn.execute(f"PRAGMA table_info({table})")
            cols = [
                {"name": str(row["name"]), "type": str(row["type"])}
                for row in cur.fetchall()
            ]
            if cols:
                schema[table] = cols
        return schema
    finally:
        conn.close()


def get_table_columns(db_path: Path | str | None = None) -> dict[str, list[str]]:
    """Return mapping of allowlisted business table names to their column names."""
    schema = inspect_business_schema(db_path)
    return {table: [col["name"] for col in cols] for table, cols in schema.items()}
