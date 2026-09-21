"""Tests for health endpoints, Prometheus metrics, and durable audit logging."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from gateway.app.db.neon_audit_logger import NeonAuditLogger
from gateway.app.main import app


class TestHealthAndObservability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._init_patcher = patch("gateway.app.main.neon_audit_logger.init_db", AsyncMock())
        cls._start_patcher = patch("gateway.app.main.neon_audit_logger.start", MagicMock())
        cls._close_patcher = patch("gateway.app.main.neon_audit_logger.close", AsyncMock())
        cls._init_patcher.start()
        cls._start_patcher.start()
        cls._close_patcher.start()
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)
        cls._close_patcher.stop()
        cls._start_patcher.stop()
        cls._init_patcher.stop()

    def test_gateway_health_endpoint_response(self) -> None:
        """Check that /health returns status and metric counters."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertIn("hits", data["semantic_cache"])
        self.assertIn("misses", data["semantic_cache"])
        self.assertIn("schema_validations", data)
        self.assertIn("json_auto_repairs", data)

    def test_prometheus_metrics_endpoint_response(self) -> None:
        """Check that /metrics exposes Prometheus counters."""
        resp = self.client.get("/metrics")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("http_request", resp.text)

    def test_durable_queue_buffers_outage_retains_on_executemany_fail_and_flushes(self) -> None:
        """Check that audit logs survive outage/restart, stay queued if executemany fails, and flush in FIFO order."""
        with tempfile.TemporaryDirectory() as tmpdir:
            queue_path = Path(tmpdir) / "audit_queue.db"

            async def _run() -> None:
                audit = NeonAuditLogger(queue_db_path=queue_path)
                audit.db_url = "postgresql://user:pass@localhost/db"

                with patch("gateway.app.db.neon_audit_logger.asyncpg.create_pool", side_effect=OSError("DB down")):
                    await audit.log_request("req-1", "127.0.0.1", "p1", "m1", {"a": 1}, 1, False, 12.5, 200)
                    await audit.log_request("req-2", "127.0.0.1", "p2", "m2", {"b": 2}, 0, True, 3.2, 200)
                self.assertEqual(audit.pending_count(), 2)

                restarted = NeonAuditLogger(queue_db_path=queue_path)
                restarted.db_url = "postgresql://user:pass@localhost/db"
                self.assertEqual(restarted.pending_count(), 2)

                mock_conn = AsyncMock()
                mock_conn.transaction = MagicMock(side_effect=lambda: _AsyncNoopCtx())
                mock_conn.executemany = AsyncMock(side_effect=RuntimeError("connection dropped mid-flush"))
                mock_pool = MagicMock()
                mock_pool.acquire = MagicMock(side_effect=lambda: _AsyncValueCtx(mock_conn))
                mock_pool.close = AsyncMock()
                mock_pool.terminate = MagicMock()

                with patch("gateway.app.db.neon_audit_logger.asyncpg.create_pool", AsyncMock(return_value=mock_pool)):
                    self.assertEqual(await restarted.flush_pending(), 0)
                    self.assertEqual(restarted.pending_count(), 2)

                    restarted._last_db_fail_time = -1000.0
                    restarted._table_initialized = False
                    mock_conn.execute.reset_mock()
                    mock_conn.executemany = AsyncMock()
                    flushed = await restarted.flush_pending()

                self.assertEqual(flushed, 2)
                self.assertEqual(restarted.pending_count(), 0)
                mock_conn.execute.assert_awaited_once()
                inserted_rows = mock_conn.executemany.await_args.args[1]
                self.assertEqual([r[0] for r in inserted_rows], ["req-1", "req-2"])
                await restarted.close()

            asyncio.run(_run())


@asynccontextmanager
async def _AsyncNoopCtx():
    yield


@asynccontextmanager
async def _AsyncValueCtx(value):
    yield value
