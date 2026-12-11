"""Feed ingestion, cycle window boundary clipping, slot masking, and canonical slicing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import CycleWindowSpec, FeedPartitionPlan, MaskedMicroBatch, SlurryCakeSample


class AbsorberFeedIngestor:
    """Ingests absorber slurry cake records into deterministic masked micro-batches."""

    def __init__(self, default_micro_batch_size: int = 8, cycle_window_ms: int = 600_000) -> None:
        if default_micro_batch_size <= 0 or cycle_window_ms <= 0:
            raise ValueError("default_micro_batch_size and cycle_window_ms must be positive")
        self.default_micro_batch_size = int(default_micro_batch_size)
        self.cycle_window_ms = int(cycle_window_ms)

    @classmethod
    def from_config(cls, config_path: Path | str | None = None) -> "AbsorberFeedIngestor":
        target = Path(config_path) if config_path else Path(__file__).resolve().parents[3] / "config" / "scrubber_spec.json"
        if not target.is_file():
            return cls()
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(
            default_micro_batch_size=int(data.get("default_micro_batch_size", 8)),
            cycle_window_ms=int(data.get("cycle_window_ms", 600_000)),
        )

    def evaluate_slot_mask(self, sample: SlurryCakeSample) -> tuple[int, str]:
        if sample.is_padding:
            return 0, "padding_slot"
        if sample.is_empty_zone:
            return 0, "empty_cloth_zone"
        if not math.isfinite(sample.sample_weight) or sample.sample_weight <= 0.0:
            return 0, "non_positive_weight"
        if not math.isfinite(sample.cake_moisture_pct):
            return 0, "non_finite_moisture"
        return 1, "active"

    def clip_window(
        self,
        samples: Iterable[SlurryCakeSample],
        window: CycleWindowSpec | None,
    ) -> tuple[list[SlurryCakeSample], int, int]:
        raw_list = list(samples)
        if window is None:
            return raw_list, 0, 0
        kept: list[SlurryCakeSample] = []
        early = late = 0
        for item in raw_list:
            if item.cycle_ts_ms < window.window_start_ms:
                early += 1
            elif item.cycle_ts_ms >= window.window_end_ms:
                late += 1
            else:
                kept.append(item)
        return kept, early, late

    def deduplicate_canonical(self, samples: Sequence[SlurryCakeSample]) -> tuple[list[SlurryCakeSample], int]:
        ordered = sorted(samples, key=lambda rec: rec.canonical_key())
        unique: list[SlurryCakeSample] = []
        seen: set[str] = set()
        dropped = 0
        for rec in ordered:
            if rec.sample_id in seen:
                dropped += 1
                continue
            seen.add(rec.sample_id)
            unique.append(rec)
        return unique, dropped

    def slice_micro_batches(
        self,
        ordered_samples: Sequence[SlurryCakeSample],
        batch_size: int | None = None,
    ) -> tuple[MaskedMicroBatch, ...]:
        size = self.default_micro_batch_size if batch_size is None else int(batch_size)
        if size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not ordered_samples:
            return ()
        batches: list[MaskedMicroBatch] = []
        for idx in range(0, len(ordered_samples), size):
            chunk = tuple(ordered_samples[idx : idx + size])
            masks: list[int] = []
            reasons: list[str] = []
            eff_weight = 0.0
            active = 0
            for item in chunk:
                bit, reason = self.evaluate_slot_mask(item)
                masks.append(bit)
                reasons.append(reason)
                if bit == 1:
                    active += 1
                    eff_weight += float(item.sample_weight)
            batches.append(
                MaskedMicroBatch(
                    len(batches), chunk, tuple(masks), tuple(reasons), active, len(chunk) - active, eff_weight
                )
            )
        return tuple(batches)

    def partition_by_tower(self, ordered_samples: Sequence[SlurryCakeSample]) -> dict[str, tuple[SlurryCakeSample, ...]]:
        buckets: dict[str, list[SlurryCakeSample]] = {}
        for item in ordered_samples:
            if self.evaluate_slot_mask(item)[0] == 1:
                buckets.setdefault(item.tower_id, []).append(item)
        return {tower: tuple(records) for tower, records in sorted(buckets.items())}

    def ingest(
        self,
        samples: Iterable[SlurryCakeSample],
        window: CycleWindowSpec | None = None,
        batch_size: int | None = None,
    ) -> FeedPartitionPlan:
        raw = list(samples)
        in_win, early, late = self.clip_window(raw, window)
        canonical, dup_dropped = self.deduplicate_canonical(in_win)
        micro_batches = self.slice_micro_batches(canonical, batch_size=batch_size)
        tower_shards = self.partition_by_tower(canonical)
        active_count = sum(mb.active_count for mb in micro_batches)
        masked_count = sum(mb.masked_count for mb in micro_batches)
        return FeedPartitionPlan(
            len(raw), len(in_win), early, late, dup_dropped, active_count, masked_count, micro_batches, tower_shards
        )

    def build_adjacent_windows(
        self,
        origin_ts_ms: int,
        cycle_count: int,
        window_ms: int | None = None,
    ) -> tuple[CycleWindowSpec, ...]:
        span = self.cycle_window_ms if window_ms is None else int(window_ms)
        if cycle_count <= 0 or span <= 0:
            raise ValueError("cycle_count and window_ms must be positive")
        return tuple(
            CycleWindowSpec(origin_ts_ms + i * span, origin_ts_ms + (i + 1) * span)
            for i in range(cycle_count)
        )
