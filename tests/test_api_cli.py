"""Integration tests for CLI commands and threaded HTTP API endpoints."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fgd_gypsum_bal.cli import run_cli
from fgd_gypsum_bal.http_api import create_http_server
from fgd_gypsum_bal.moisture_probe.service import MoistureParityProbe


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "api_vault.sqlite3")
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()
        self.probe = MoistureParityProbe()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2.0)
        self.tmp.cleanup()

    def test_healthz_and_routes_endpoints(self) -> None:
        code, health = _http_json(f"{self.base}/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["db_mode"], "wal")
        self.assertEqual(health["active_rule_version"], "fgd-r1")

        code_r, routes = _http_json(f"{self.base}/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertEqual(
            paths,
            {"/healthz", "/routes", "/fgd/gypsum/align", "/fgd/vault", "/fgd/shards/retract", "/fgd/rules"},
        )

    def test_align_idempotency_conflict_and_vault_inspection(self) -> None:
        samples = [s.to_dict() for s in self.probe.generate_synthetic_cakes(16, seed=101)]
        payload = {
            "batch_id": "http-batch-001",
            "rule_version": "fgd-r1",
            "micro_batch_size": 4,
            "expected_revision": 0,
            "samples": samples,
        }
        code1, res1 = _http_json(f"{self.base}/fgd/gypsum/align", method="POST", payload=payload)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertEqual(res1["revision"], 1)

        # Exact replay returns cached receipt
        code2, res2 = _http_json(f"{self.base}/fgd/gypsum/align", method="POST", payload=payload)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["revision"], 1)

        # Stale expected_revision on new batch returns 409 Conflict
        payload_stale = dict(payload, batch_id="http-batch-002", expected_revision=0)
        code3, err3 = _http_json(f"{self.base}/fgd/gypsum/align", method="POST", payload=payload_stale)
        self.assertEqual(code3, 409)
        self.assertIn("Optimistic lock conflict", err3["error"])

        # Vault inspection reflects revision 1 and recent batch
        code_v, vault = _http_json(f"{self.base}/fgd/vault")
        self.assertEqual(code_v, 200)
        self.assertEqual(vault["checkpoint"]["revision"], 1)
        self.assertEqual(len(vault["recent_batches"]), 1)

    def test_register_rule_switch_and_shard_retraction_over_http(self) -> None:
        s1 = [s.to_dict() for s in self.probe.generate_synthetic_cakes(12, seed=201)]
        code1, res1 = _http_json(
            f"{self.base}/fgd/gypsum/align",
            method="POST",
            payload={"batch_id": "b-v1", "samples": s1, "micro_batch_size": 4},
        )
        self.assertEqual(code1, 200)

        code_reg, rule_res = _http_json(
            f"{self.base}/fgd/rules",
            method="POST",
            payload={
                "rule_version": "fgd-r2",
                "feature_means": {
                    "slurry_ph": 5.4,
                    "lg_ratio": 17.0,
                    "vacuum_kpa": 57.0,
                    "cloth_speed_mpm": 8.0,
                    "ox_air_nm3h": 20000.0,
                    "so2_inlet_mg": 2800.0,
                },
                "feature_stds": {
                    "slurry_ph": 0.25,
                    "lg_ratio": 2.1,
                    "vacuum_kpa": 7.5,
                    "cloth_speed_mpm": 1.8,
                    "ox_air_nm3h": 4100.0,
                    "so2_inlet_mg": 900.0,
                },
                "activate": True,
            },
        )
        self.assertEqual(code_reg, 201)
        self.assertEqual(rule_res["rule_version"], "fgd-r2")

        s2 = [s.to_dict() for s in self.probe.generate_synthetic_cakes(12, seed=202)]
        code2, res2 = _http_json(
            f"{self.base}/fgd/gypsum/align",
            method="POST",
            payload={"batch_id": "b-v2", "rule_version": "fgd-r2", "samples": s2, "micro_batch_size": 4},
        )
        self.assertEqual(code2, 200)
        self.assertTrue(res2["version_switched"])
        self.assertEqual(res2["checkpoint"]["step_count"], 1)

        code_ret, ret = _http_json(
            f"{self.base}/fgd/shards/retract",
            method="POST",
            payload={"batch_id": "b-v2", "tower_id": "ABS-2B", "reason": "http_audit"},
        )
        self.assertEqual(code_ret, 200)
        # Rebuilding the timeline keeps the batch's declared rule version and healthy shards;
        # the result must be verified (not an unverified rollback) and match a fresh reference.
        self.assertEqual(ret["checkpoint"]["rule_version"], "fgd-r2")
        self.assertEqual(ret["checkpoint"]["verification_state"], "verified")
        self.assertTrue(ret["checkpoint"]["usable_for_production"])
        self.assertIn("b-v2", ret["rebuilt_batch_ids"])

    def test_retraction_with_missing_raw_records_blocks_production_over_http(self) -> None:
        for bid, seed in (("v-b1", 301), ("v-b2", 302), ("v-b3", 303)):
            code, _ = _http_json(
                f"{self.base}/fgd/gypsum/align",
                method="POST",
                payload={
                    "batch_id": bid,
                    "samples": [s.to_dict() for s in self.probe.generate_synthetic_cakes(12, seed=seed)],
                    "micro_batch_size": 4,
                },
            )
            self.assertEqual(code, 200)
        # Simulate an upstream batch whose raw records were never archived.
        vault = self.server.pipeline.vault
        with vault._lock, vault._conn:
            vault._conn.execute("DELETE FROM batch_inputs WHERE batch_id='v-b2'")

        code_ret, ret = _http_json(
            f"{self.base}/fgd/shards/retract",
            method="POST",
            payload={"batch_id": "v-b2", "tower_id": "ABS-2B", "reason": "missing_raw"},
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret["checkpoint"]["verification_state"], "unverified")
        self.assertFalse(ret["checkpoint"]["usable_for_production"])
        self.assertEqual(ret["rebuilt_batch_ids"], [])

        code_vault, state = _http_json(f"{self.base}/fgd/vault")
        self.assertEqual(code_vault, 200)
        self.assertFalse(state["usable_for_production"])
        self.assertEqual(state["checkpoint"]["verification_state"], "unverified")
        downstream = {b["batch_id"]: b["status"] for b in state["recent_batches"]}
        self.assertEqual(downstream["v-b3"], "unverified")

    def test_cli_demo_command_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_cli(["demo"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["five_mode_parity"]["passed"])
        self.assertEqual(out["five_mode_parity"]["max_moment_diff"], 0.0)
        self.assertEqual(out["five_mode_parity"]["max_param_diff"], 0.0)

    def test_cli_bench_command_outputs_telemetry_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_cli(["bench", "--cakes", "48", "--batch-size", "8"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["cakes"], 48)
        self.assertGreater(out["throughput_cakes_per_s"], 0.0)
        self.assertGreater(out["peak_kb"], 0.0)

    def test_cli_fault_replay_verifies_all_fault_guards(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_cli(["fault-replay"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["idempotent_replay_verified"])
        self.assertTrue(out["version_switch_flushed"])
        self.assertTrue(out["retraction_rolled_back"])


if __name__ == "__main__":
    unittest.main()
