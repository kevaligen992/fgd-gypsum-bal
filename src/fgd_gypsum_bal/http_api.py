"""Standard-library threaded HTTP API exposing FGD gypsum alignment and vault endpoints."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .absorber_feed.contracts import CycleWindowSpec, SlurryCakeSample
from .gypsum_vault.contracts import BatchConflictError, OptimisticLockError
from .pipeline import FgdGypsumPipeline

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered FGD gypsum API endpoints"},
    {"method": "POST", "path": "/fgd/gypsum/align", "summary": "Align micro-batch filter-cake shards"},
    {"method": "GET", "path": "/fgd/vault", "summary": "Inspect active rules, checkpoint, and receipts"},
    {"method": "POST", "path": "/fgd/shards/retract", "summary": "Retract late/faulty tower shard and roll back"},
    {"method": "POST", "path": "/fgd/rules", "summary": "Register or activate a slurry scaling rule version"},
)


class FgdHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared FgdGypsumPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: FgdGypsumPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, FgdRequestHandler)


class FgdRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler for FGD absorber slurry alignment routes."""

    server: FgdHttpServer

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy stderr request logs during tests and CLI runs."""
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if not length_header:
            raise ValueError("Missing Content-Length header")
        length = int(length_header)
        if length < 0 or length > 10_000_000:
            raise ValueError("Invalid Content-Length")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        """Handle GET probes and vault inspection endpoints."""
        path = urlparse(self.path).path
        if path == "/healthz":
            active = self.server.pipeline.vault.get_active_rule()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "fgd_gypsum_bal",
                    "db_mode": self.server.pipeline.vault.journal_mode,
                    "active_rule_version": active.rule_version if active else None,
                },
            )
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)})
            return
        if path == "/fgd/vault":
            self._send_json(HTTPStatus.OK, self.server.pipeline.get_vault_state())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        """Handle POST alignment, shard retraction, and rule version registration."""
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/fgd/gypsum/align":
            self._handle_align(body)
            return
        if path == "/fgd/shards/retract":
            self._handle_retract(body)
            return
        if path == "/fgd/rules":
            self._handle_register_rule(body)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def _handle_align(self, body: dict[str, Any]) -> None:
        try:
            batch_id = str(body.get("batch_id", "")).strip()
            raw_samples = body.get("samples")
            if not isinstance(raw_samples, list):
                raise ValueError("'samples' must be a list of cake records")
            samples = [SlurryCakeSample.from_dict(item) for item in raw_samples]

            window = None
            if body.get("window_start_ms") is not None and body.get("window_end_ms") is not None:
                window = CycleWindowSpec(
                    window_start_ms=int(body["window_start_ms"]),
                    window_end_ms=int(body["window_end_ms"]),
                )
            micro_batch_size = (
                int(body["micro_batch_size"]) if body.get("micro_batch_size") is not None else None
            )
            expected_rev = (
                int(body["expected_revision"]) if body.get("expected_revision") is not None else None
            )
            rule_version = str(body["rule_version"]) if body.get("rule_version") else None
            apply_iso = bool(body.get("apply_shard_isolation", True))

            result = self.server.pipeline.align_batch(
                batch_id=batch_id,
                samples=samples,
                rule_version=rule_version,
                window=window,
                micro_batch_size=micro_batch_size,
                expected_revision=expected_rev,
                apply_shard_isolation=apply_iso,
            )
            self._send_json(HTTPStatus.OK, result)
        except (OptimisticLockError, BatchConflictError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _handle_retract(self, body: dict[str, Any]) -> None:
        try:
            batch_id = str(body.get("batch_id", "")).strip()
            tower_id = str(body.get("tower_id", "")).strip()
            reason = str(body.get("reason", "late_shard_fault")).strip() or "late_shard_fault"
            if not batch_id or not tower_id:
                raise ValueError("batch_id and tower_id are required")
            result = self.server.pipeline.retract_shard(
                batch_id=batch_id,
                tower_id=tower_id,
                reason=reason,
            )
            # The retraction itself succeeds even when raw records are missing; the response
            # tells the caller whether the resulting weights may be handed over to production.
            self._send_json(HTTPStatus.OK, result)
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except OptimisticLockError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})

    def _handle_register_rule(self, body: dict[str, Any]) -> None:
        try:
            rule_version = str(body.get("rule_version", "")).strip()
            means = body.get("feature_means")
            stds = body.get("feature_stds")
            activate = bool(body.get("activate", True))
            if not isinstance(means, dict) or not isinstance(stds, dict):
                raise ValueError("feature_means and feature_stds must be objects")
            saved = self.server.pipeline.register_rule(
                rule_version=rule_version,
                feature_means={str(k): float(v) for k, v in means.items()},
                feature_stds={str(k): float(v) for k, v in stds.items()},
                activate=activate,
            )
            self._send_json(HTTPStatus.CREATED, saved)
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> FgdHttpServer:
    """Create a configured threaded HTTP server for fgd_gypsum_bal."""
    pipeline = FgdGypsumPipeline(db_path=db_path)
    return FgdHttpServer((host, int(port)), pipeline)
