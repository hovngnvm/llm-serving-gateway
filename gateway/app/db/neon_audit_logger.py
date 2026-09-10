"""
Audit logger that writes records to a local SQLite WAL queue and flushes them to Neon PostgreSQL over SSL.
"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import asyncpg
from gateway.app.config import LOGS_DIR, settings
from gateway.app.utils.logger import get_logger

logger = get_logger(__name__)

DB_POOL_MIN_SIZE = 1
DB_POOL_MAX_SIZE = 5
DB_CONNECT_TIMEOUT = 2.0
NEON_CONNECT_COOLDOWN_SECONDS = 30.0
FLUSH_BATCH_SIZE = 50
DEFAULT_QUEUE_DB_PATH = LOGS_DIR / "audit_queue.db"


class NeonAuditLogger:
    def __init__(self, queue_db_path: Path | None = None) -> None:
        self.db_url = settings.neon_database_url
        self.queue_db_path = Path(queue_db_path) if queue_db_path else DEFAULT_QUEUE_DB_PATH
        self.pool: Any = None
        self._table_initialized = False
        self._local_db_initialized = False
        self._last_db_fail_time: float = 0.0
        self._sqlite_lock = threading.Lock()
        self._flush_lock = asyncio.Lock()
        self._drain_task: asyncio.Task[None] | None = None

    def _connect_sqlite(self) -> sqlite3.Connection:
        self.queue_db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.queue_db_path, timeout=5.0)
        if not self._local_db_initialized:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=FULL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    client_ip TEXT,
                    masked_prompt TEXT,
                    model_id TEXT,
                    response_formats TEXT,
                    pii_count INTEGER DEFAULT 0,
                    cached_hit INTEGER DEFAULT 0,
                    execution_time_ms REAL,
                    status_code INTEGER DEFAULT 200,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
            self._local_db_initialized = True
        return conn

    def _enqueue_local(self, record: tuple[Any, ...]) -> None:
        with self._sqlite_lock:
            conn = self._connect_sqlite()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO pending_audit_logs (
                            request_id, client_ip, masked_prompt, model_id, response_formats,
                            pii_count, cached_hit, execution_time_ms, status_code, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        record,
                    )
            finally:
                conn.close()

    def _peek_local(self, limit: int = FLUSH_BATCH_SIZE) -> list[tuple[Any, ...]]:
        with self._sqlite_lock:
            conn = self._connect_sqlite()
            try:
                return conn.execute(
                    """
                    SELECT id, request_id, client_ip, masked_prompt, model_id, response_formats,
                           pii_count, cached_hit, execution_time_ms, status_code, created_at
                    FROM pending_audit_logs
                    ORDER BY id ASC
                    LIMIT ?;
                    """,
                    (limit,),
                ).fetchall()
            finally:
                conn.close()

    def _ack_local(self, row_ids: list[int]) -> None:
        if not row_ids:
            return
        placeholders = ",".join("?" for _ in row_ids)
        with self._sqlite_lock:
            conn = self._connect_sqlite()
            try:
                with conn:
                    conn.execute(
                        f"DELETE FROM pending_audit_logs WHERE id IN ({placeholders});",
                        row_ids,
                    )
            finally:
                conn.close()

    def pending_count(self) -> int:
        """Return the number of queued audit records waiting to flush."""
        with self._sqlite_lock:
            conn = self._connect_sqlite()
            try:
                row = conn.execute("SELECT COUNT(*) FROM pending_audit_logs;").fetchone()
                return int(row[0]) if row else 0
            finally:
                conn.close()

    async def _mark_db_failed(self, err: Exception) -> None:
        self._last_db_fail_time = time.monotonic()
        pool, self.pool = self.pool, None
        if pool is not None:
            try:
                await asyncio.wait_for(pool.close(), timeout=1.0)
            except Exception:
                pool.terminate()
        logger.warning(f"Neon PostgreSQL unavailable, audit logs buffered locally: {err}")

    async def get_pool(self) -> Any:
        if not self.db_url:
            return None

        now = time.monotonic()
        if self.pool is None:
            if now - self._last_db_fail_time < NEON_CONNECT_COOLDOWN_SECONDS:
                return None
            try:
                self.pool = await asyncpg.create_pool(
                    dsn=self.db_url,
                    min_size=DB_POOL_MIN_SIZE,
                    max_size=DB_POOL_MAX_SIZE,
                    timeout=DB_CONNECT_TIMEOUT,
                    ssl="require",
                )
                logger.info("Connected to Neon Serverless PostgreSQL Cloud Pool.")
            except Exception as e:
                await self._mark_db_failed(e)
                return None
        return self.pool

    async def init_db(self) -> None:
        """Create the audit_logs table if it does not exist."""
        if self._table_initialized or not self.db_url:
            return

        pool = await self.get_pool()
        if not pool:
            return

        query = """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id SERIAL PRIMARY KEY,
            request_id VARCHAR(64) NOT NULL UNIQUE,
            client_ip VARCHAR(64),
            masked_prompt TEXT,
            model_id VARCHAR(128),
            response_formats JSONB,
            pii_count INT DEFAULT 0,
            cached_hit BOOLEAN DEFAULT FALSE,
            execution_time_ms FLOAT,
            status_code INT DEFAULT 200,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_audit_request_id ON audit_logs(request_id);
        CREATE INDEX IF NOT EXISTS idx_audit_created_at ON audit_logs(created_at);
        """
        try:
            async with pool.acquire() as conn:
                await conn.execute(query)
                self._table_initialized = True
                logger.info("Neon PostgreSQL audit_logs table verified successfully.")
        except Exception as e:
            await self._mark_db_failed(e)

    async def flush_pending(self) -> int:
        """Flush queued audit records from SQLite to Neon in FIFO order."""
        if not self.db_url:
            return 0

        async with self._flush_lock:
            flushed = 0
            while True:
                rows = await asyncio.to_thread(self._peek_local, FLUSH_BATCH_SIZE)
                if not rows:
                    return flushed

                if not self._table_initialized:
                    await self.init_db()
                pool = await self.get_pool()
                if not pool or not self._table_initialized:
                    return flushed

                records = [
                    (
                        r[1],
                        r[2],
                        r[3],
                        r[4],
                        r[5],
                        r[6],
                        bool(r[7]),
                        r[8],
                        r[9],
                        datetime.fromisoformat(r[10]),
                    )
                    for r in rows
                ]
                query = """
                INSERT INTO audit_logs (
                    request_id, client_ip, masked_prompt, model_id, response_formats,
                    pii_count, cached_hit, execution_time_ms, status_code, created_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                ON CONFLICT (request_id) DO NOTHING;
                """
                try:
                    async with pool.acquire() as conn:
                        async with conn.transaction():
                            await conn.executemany(query, records)
                    await asyncio.to_thread(self._ack_local, [r[0] for r in rows])
                    flushed += len(rows)
                    logger.info(f"Flushed {len(rows)} audit log(s) to Neon Cloud.")
                except Exception as e:
                    await self._mark_db_failed(e)
                    return flushed

    async def _drain_loop(self) -> None:
        while True:
            await asyncio.sleep(NEON_CONNECT_COOLDOWN_SECONDS)
            try:
                await self.flush_pending()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Audit queue drain error: {e}")

    def start(self) -> None:
        """Start the background loop that flushes queued audit records."""
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self._drain_loop())

    async def close(self) -> None:
        """Stops the drain loop, flushes pending records, and closes the DB pool."""
        if self._drain_task is not None:
            self._drain_task.cancel()
            try:
                await self._drain_task
            except asyncio.CancelledError:
                pass
            self._drain_task = None
        await self.flush_pending()
        if self.pool is not None:
            try:
                await asyncio.wait_for(self.pool.close(), timeout=1.0)
            except Exception:
                self.pool.terminate()
            self.pool = None

    async def log_request(
        self,
        request_id: str,
        client_ip: str,
        masked_prompt: str,
        model_id: str,
        response_formats: dict[str, Any],
        pii_count: int,
        cached_hit: bool,
        execution_time_ms: float,
        status_code: int = 200,
    ) -> None:
        """Queue an audit record in SQLite and flush pending records to Neon."""
        record = (
            request_id,
            client_ip,
            masked_prompt,
            model_id,
            json.dumps(response_formats or {}, default=str),
            pii_count,
            int(cached_hit),
            execution_time_ms,
            status_code,
            datetime.now(timezone.utc).isoformat(),
        )
        try:
            await asyncio.to_thread(self._enqueue_local, record)
        except Exception as e:
            logger.error(f"Failed to enqueue audit log locally for request {request_id}: {e}")
            return

        if not self.db_url:
            logger.debug(f"[Audit Queued Locally] Request {request_id} (PII count: {pii_count}, Model: {model_id})")
            return

        await self.flush_pending()


neon_audit_logger = NeonAuditLogger()
