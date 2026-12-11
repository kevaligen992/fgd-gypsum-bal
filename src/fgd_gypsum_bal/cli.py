"""Command-line interface for fgd_gypsum_bal diagnostics, benchmarks, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_http_server
from .moisture_probe.service import MoistureParityProbe
from .pipeline import FgdGypsumPipeline


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="fgd_gypsum_bal",
        description="FGD absorber slurry gypsum moisture micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end alignment and five-mode parity demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite vault path (default :memory:)")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    p_bench.add_argument("--cakes", type=int, default=600, help="Number of synthetic cake records")
    p_bench.add_argument("--batch-size", type=int, default=12, help="Micro-batch size")
    p_bench.add_argument("--seed", type=int, default=1413, help="Random seed")

    p_fault = sub.add_parser(
        "fault-replay",
        help="Replay idempotency, rule version switch flush, outlier veto, and shard rollback",
    )
    p_fault.add_argument("--db", default=":memory:", help="SQLite vault path (default :memory:)")

    p_serve = sub.add_parser("serve", help="Start threaded HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("FGD_DB_PATH", ":memory:"),
        help="SQLite WAL vault path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and emit structured JSON output."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = FgdGypsumPipeline(db_path=args.db)
        try:
            result = pipe.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        finally:
            pipe.close()

    if args.command == "bench":
        probe = MoistureParityProbe()
        metrics = probe.run_benchmark(
            cakes=args.cakes,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        pipe = FgdGypsumPipeline(db_path=args.db)
        try:
            report = pipe.run_fault_replay()
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        finally:
            pipe.close()

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": args.port,
                        "db": args.db,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    return 1


def main() -> None:
    """Console script entry point."""
    raise SystemExit(run_cli(sys.argv[1:]))
