"""Tests for health endpoints, Prometheus metrics, durable audit logging, and docker-compose services."""

import asyncio
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from gateway.app.main import app
from gateway.app.db.neon_audit_logger import NeonAuditLogger, neon_audit_logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestHealthAndObservability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_docker_compose_core_services(self) -> None:
        """Check that docker-compose defines the core services and Prometheus config."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        self.assertTrue(compose_path.exists())
        content = compose_path.read_text(encoding="utf-8")

        self.assertIn("gateway:", content)
        self.assertIn("redis-cache:", content)
        self.assertIn("prometheus:", content)

        prom_cfg = PROJECT_ROOT / "prometheus" / "prometheus.yml"
        self.assertTrue(prom_cfg.exists())
        self.assertIn("ai-gateway", prom_cfg.read_text(encoding="utf-8"))

    def test_gateway_health_endpoint_response(self) -> None:
        """Check that /health returns status and metric counters."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertIn("semantic_cache", data)
        self.assertIn("hits", data["semantic_cache"])
        self.assertIn("misses", data["semantic_cache"])
        self.assertIn("schema_validations", data)
        self.assertIn("json_auto_repairs", data)

    def test_prometheus_metrics_endpoint_response(self) -> None:
        """Check that /metrics exposes Prometheus counters."""
        resp = self.client.get("/metrics")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("http_request", resp.text)

    def test_audit_logger_schema_contract(self) -> None:
        """Check that neon_audit_logger exposes log_request and init_db."""
        self.assertTrue(callable(getattr(neon_audit_logger, "log_request", None)))
        self.assertTrue(callable(getattr(neon_audit_logger, "init_db", None)))

    def test_durable_queue_buffers_outage_and_flushes_on_recovery(self) -> None:
        """Check that audit logs survive a DB outage and restart, then flush in FIFO order."""
        with tempfile.TemporaryDirectory() as tmpdir:
            queue_path = Path(tmpdir) / "audit_queue.db"

            async def _run() -> None:
                audit = NeonAuditLogger(queue_db_path=queue_path)
                audit.db_url = "postgresql://user:pass@localhost/db"

                # 1. Outage phase: Neon DB connection fails, so logs stay queued in SQLite
                with patch("gateway.app.db.neon_audit_logger.asyncpg.create_pool", side_effect=OSError("DB down")):
                    await audit.log_request("req-1", "127.0.0.1", "p1", "m1", {"a": 1}, 1, False, 12.5, 200)
                    await audit.log_request("req-2", "127.0.0.1", "p2", "m2", {"b": 2}, 0, True, 3.2, 200)

                self.assertEqual(audit.pending_count(), 2)

                # 2. Simulate restart with a fresh logger instance pointing at the same WAL file
                restarted = NeonAuditLogger(queue_db_path=queue_path)
                restarted.db_url = "postgresql://user:pass@localhost/db"
                self.assertEqual(restarted.pending_count(), 2)

                # 3. Recovery phase: pool succeeds, records flush in order, and queue drains to 0
                mock_conn = AsyncMock()
                mock_conn.transaction = MagicMock(side_effect=lambda: _AsyncNoopCtx())
                mock_pool = MagicMock()
                mock_pool.acquire = MagicMock(side_effect=lambda: _AsyncValueCtx(mock_conn))
                mock_pool.close = AsyncMock()

                with patch("gateway.app.db.neon_audit_logger.asyncpg.create_pool", AsyncMock(return_value=mock_pool)):
                    flushed = await restarted.flush_pending()

                self.assertEqual(flushed, 2)
                self.assertEqual(restarted.pending_count(), 0)
                mock_conn.execute.assert_awaited_once()
                mock_conn.executemany.assert_awaited_once()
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


if __name__ == "__main__":
    unittest.main()
