"""Residual reconciliation, five-mode equivalence verification, and O(N) benchmark suite."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from ..absorber_feed.contracts import SlurryCakeSample
from ..absorber_feed.service import AbsorberFeedIngestor
from ..belt_reduce.service import BeltShardReducer
from ..dewater_accum.contracts import RidgeHyperParams, RidgeModelState
from ..dewater_accum.service import DewaterRidgeAccumulator
from ..limestone_norm.contracts import NormRuleProfile, ScaledCakeRecord
from ..limestone_norm.service import LimestoneFeatureNormalizer
from ..scrubber_veto.service import ScrubberVetoGuard
from .contracts import BenchmarkMetrics, FiveModeParityReport, ModeSnapshot, ResidualReconReport


def _predict_with_state(state: RidgeModelState, features: Sequence[float]) -> float:
    return math.fsum([state.bias] + [w * float(x) for w, x in zip(state.weights, features)])


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (rank - lo) * (sorted_values[hi] - sorted_values[lo]))


class MoistureParityProbe:
    """Verifies pre/post moisture residuals, five-mode equivalence, and linear runtime scaling."""

    def __init__(
        self,
        ingestor: AbsorberFeedIngestor | None = None,
        normalizer: LimestoneFeatureNormalizer | None = None,
        veto_guard: ScrubberVetoGuard | None = None,
        reducer: BeltShardReducer | None = None,
    ) -> None:
        self.ingestor = ingestor or AbsorberFeedIngestor.from_config()
        self.normalizer = normalizer or LimestoneFeatureNormalizer()
        self.veto_guard = veto_guard or ScrubberVetoGuard.from_config()
        self.reducer = reducer or BeltShardReducer(feature_dim=6)

    def reconcile_residuals(
        self,
        records: Sequence[ScaledCakeRecord],
        pre_state: RidgeModelState,
        post_state: RidgeModelState,
        effective_weights: Mapping[str, float] | None = None,
    ) -> ResidualReconReport:
        weights: list[float] = []
        pre_errs: list[float] = []
        post_errs: list[float] = []
        for rec in records:
            if rec.valid_bit == 0:
                continue
            w = float(effective_weights[rec.sample_id]) if (effective_weights and rec.sample_id in effective_weights) else rec.base_weight
            if not math.isfinite(w) or w <= 0.0:
                continue
            weights.append(w)
            pre_errs.append(_predict_with_state(pre_state, rec.scaled_features) - rec.cake_moisture_pct)
            post_errs.append(_predict_with_state(post_state, rec.scaled_features) - rec.cake_moisture_pct)

        total_w = math.fsum(weights)
        if not weights or total_w <= 0.0:
            return ResidualReconReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        pre_mae = math.fsum(w * abs(e) for w, e in zip(weights, pre_errs)) / total_w
        post_mae = math.fsum(w * abs(e) for w, e in zip(weights, post_errs)) / total_w
        pre_rmse = math.sqrt(max(math.fsum(w * e * e for w, e in zip(weights, pre_errs)) / total_w, 0.0))
        post_rmse = math.sqrt(max(math.fsum(w * e * e for w, e in zip(weights, post_errs)) / total_w, 0.0))
        pre_bias = math.fsum(w * e for w, e in zip(weights, pre_errs)) / total_w
        post_bias = math.fsum(w * e for w, e in zip(weights, post_errs)) / total_w
        return ResidualReconReport(len(weights), total_w, pre_mae, post_mae, pre_rmse, post_rmse, pre_bias, post_bias, max(abs(e) for e in post_errs), pre_mae - post_mae)

    def _run_partitioned_mode(
        self, mode_name: str, chunks: Sequence[Sequence[SlurryCakeSample]], profile: NormRuleProfile, hyper: RidgeHyperParams
    ) -> ModeSnapshot:
        accum = DewaterRidgeAccumulator(rule_version=profile.rule_version, feature_dim=6, hyper=hyper)
        summaries = []
        for idx, chunk in enumerate(chunks):
            if not chunk:
                continue
            masks = [self.ingestor.evaluate_slot_mask(s)[0] for s in chunk]
            scaled, _ = self.normalizer.transform_batch(chunk, profile, valid_mask=masks)
            local_veto = {s.sample_id: self.veto_guard.decide_sample_weight(s) for s in chunk}
            eff_w = {sid: vw.effective_weight for sid, vw in local_veto.items()}
            summaries.append(self.reducer.reduce_records(scaled, profile.rule_version, f"{mode_name}-{idx}", local_veto))
            accum.accumulate_micro_batch(scaled, effective_weights=eff_w)
        merged = self.reducer.merge_summaries(summaries, profile.rule_version, merged_id=mode_name)
        step = accum.apply_step(summary_guard=merged)
        return ModeSnapshot(
            mode_name, merged.valid_count, merged.digest, merged.moisture_mean,
            merged.moisture_variance, step.new_state.bias, step.new_state.weights,
        )

    def verify_five_mode_parity(
        self,
        samples: Sequence[SlurryCakeSample],
        profile: NormRuleProfile,
        micro_batch_size: int = 4,
        seed: int = 42,
        hyper: RidgeHyperParams | None = None,
    ) -> FiveModeParityReport:
        cfg_hyper = hyper if hyper is not None else RidgeHyperParams()
        canonical, _ = self.ingestor.deduplicate_canonical(samples)
        shuffled = list(canonical)
        random.Random(seed).shuffle(shuffled)
        mb_sz = max(1, micro_batch_size)
        shuf_sz = max(1, mb_sz - 1)
        tower_buckets: dict[str, list[SlurryCakeSample]] = {}
        for rec in shuffled:
            tower_buckets.setdefault(rec.tower_id, []).append(rec)

        topologies = {
            "single_record": [[s] for s in canonical],
            "micro_batch": [canonical[i : i + mb_sz] for i in range(0, len(canonical), mb_sz)],
            "merged_full": [canonical],
            "shuffled_order": [shuffled[i : i + shuf_sz] for i in range(0, len(shuffled), shuf_sz)],
            "tower_sharded": [tower_buckets[k] for k in sorted(tower_buckets)],
        }
        mode_map = {name: self._run_partitioned_mode(name, chunks, profile, cfg_hyper) for name, chunks in topologies.items()}
        ref = mode_map["merged_full"]
        max_moment_diff = max(max(abs(s.moisture_mean - ref.moisture_mean), abs(s.moisture_variance - ref.moisture_variance)) for s in mode_map.values())
        max_param_diff = max(
            max([abs(s.post_bias - ref.post_bias)] + [abs(a - b) for a, b in zip(s.post_weights, ref.post_weights)])
            for s in mode_map.values()
        )
        digests_identical = all(s.digest == ref.digest for s in mode_map.values())
        return FiveModeParityReport(profile.rule_version, digests_identical and max_moment_diff <= 1e-12 and max_param_diff <= 1e-12, digests_identical, max_moment_diff, max_param_diff, mode_map)

    def generate_synthetic_cakes(
        self, count: int, seed: int = 1413, origin_ts_ms: int = 1_700_000_000_000, include_faults: bool = True
    ) -> list[SlurryCakeSample]:
        rng = random.Random(seed)
        towers, belts = ("ABS-1A", "ABS-1B", "ABS-2A", "ABS-2B"), ("VBD-01", "VBD-02")
        samples: list[SlurryCakeSample] = []
        for idx in range(count):
            tower, belt = towers[idx % 4], belts[(idx // 2) % 2]
            is_hs = include_faults and (idx % 17 == 3)
            is_foam = include_faults and (tower == "ABS-2B" and idx % 19 == 7)
            ph = -999.0 if (include_faults and idx % 23 == 5) else round(rng.gauss(5.35, 0.22), 4)
            lg = round(rng.gauss(19.2 if is_hs else 16.5, 1.4), 4)
            vac = round(rng.gauss(56.0, 6.2), 4)
            speed = round(rng.gauss(8.2, 1.4), 4)
            ox_air = round(rng.gauss(29500.0 if is_hs else 19200.0, 1800.0), 2)
            so2 = round(rng.gauss(4600.0 if is_hs else 2550.0, 380.0), 2)
            ph_eff = 5.35 if ph == -999.0 else ph
            moisture = 9.8 - 0.075 * (vac - 56.0) + 0.38 * (speed - 8.2) + 0.45 * (ph_eff - 5.35) + 0.00025 * (so2 - 2650.0) + rng.gauss(0.0, 0.18)
            if is_foam:
                moisture += 6.5
            samples.append(
                SlurryCakeSample(
                    f"cake-{idx:05d}", tower, belt, origin_ts_ms + idx * 1_000, ph, lg, vac, speed, ox_air, so2,
                    round(max(4.2, min(27.5, moisture)), 4), round(rng.uniform(0.8, 2.2), 4),
                    include_faults and (idx % 29 == 11), include_faults and (idx % 31 == 13), is_foam, False,
                )
            )
        return samples

    def _measure_pass(self, cakes: int, batch_size: int, seed: int) -> tuple[float, float, float, int]:
        profile = LimestoneFeatureNormalizer.default_profile_from_config()
        samples = self.generate_synthetic_cakes(cakes, seed=seed, include_faults=True)
        tracemalloc.start()
        t0 = time.perf_counter()
        plan = self.ingestor.ingest(samples, batch_size=batch_size)
        accum = DewaterRidgeAccumulator(rule_version=profile.rule_version, feature_dim=6)
        latencies_ms: list[float] = []
        summaries = []
        for mb in plan.micro_batches:
            b0 = time.perf_counter()
            scaled, _ = self.normalizer.transform_batch(mb.samples, profile, valid_mask=mb.valid_mask)
            veto_map = {s.sample_id: self.veto_guard.decide_sample_weight(s) for s in mb.samples}
            eff_w = {sid: v.effective_weight for sid, v in veto_map.items()}
            summaries.append(self.reducer.reduce_records(scaled, profile.rule_version, f"mb-{mb.batch_index}", veto_map))
            accum.accumulate_micro_batch(scaled, effective_weights=eff_w)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        accum.apply_step(summary_guard=self.reducer.merge_summaries(summaries, profile.rule_version))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        latencies_ms.sort()
        return elapsed_ms, _percentile(latencies_ms, 95.0), peak_bytes / 1024.0, len(plan.micro_batches)

    def run_benchmark(self, cakes: int = 600, batch_size: int = 12, seed: int = 1413) -> BenchmarkMetrics:
        if cakes <= 0 or batch_size <= 0:
            raise ValueError("cakes and batch_size must be positive integers")
        _, _, half_peak_kb, _ = self._measure_pass(max(10, cakes // 2), batch_size, seed + 1)
        elapsed_ms, p95_ms, peak_kb, batches = self._measure_pass(cakes, batch_size, seed)
        throughput = cakes / max(elapsed_ms / 1000.0, 1e-6)
        return BenchmarkMetrics(cakes, batch_size, batches, elapsed_ms, throughput, p95_ms, peak_kb, half_peak_kb, peak_kb / max(half_peak_kb, 1.0))
