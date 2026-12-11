"""End-to-end orchestration pipeline connecting all seven FGD gypsum alignment modules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .absorber_feed.contracts import CycleWindowSpec, SlurryCakeSample
from .absorber_feed.service import AbsorberFeedIngestor
from .belt_reduce.service import BeltShardReducer
from .dewater_accum.contracts import RidgeHyperParams, RidgeModelState
from .dewater_accum.service import DewaterRidgeAccumulator
from .gypsum_vault.contracts import BatchConflictError, VaultCheckpoint
from .gypsum_vault.service import DEFAULT_SCOPE_KEY, GypsumVaultStore
from .limestone_norm.contracts import NormRuleProfile
from .limestone_norm.service import LimestoneFeatureNormalizer
from .moisture_probe.service import MoistureParityProbe
from .scrubber_veto.service import ScrubberVetoGuard


def _compute_payload_digest(
    rule_version: str, samples: Sequence[SlurryCakeSample], window: CycleWindowSpec | None, micro_batch_size: int | None
) -> str:
    body = {
        "rule_version": rule_version,
        "micro_batch_size": micro_batch_size,
        "window": [window.window_start_ms, window.window_end_ms] if window is not None else None,
        "samples": [s.to_dict() for s in sorted(samples, key=lambda x: x.canonical_key())],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class FgdGypsumPipeline:
    """Coordinates ingestion, scaling, vetoing, exact reduction, accumulation, and persistence."""

    def __init__(self, db_path: str | Path = ":memory:", hyper: RidgeHyperParams | None = None) -> None:
        self.ingestor = AbsorberFeedIngestor.from_config()
        self.normalizer = LimestoneFeatureNormalizer()
        self.veto_guard = ScrubberVetoGuard.from_config()
        self.reducer = BeltShardReducer(feature_dim=6)
        self.hyper = hyper if hyper is not None else RidgeHyperParams()
        self.vault = GypsumVaultStore(db_path=db_path, feature_dim=6)
        self.probe = MoistureParityProbe(self.ingestor, self.normalizer, self.veto_guard, self.reducer)

        default_profile = LimestoneFeatureNormalizer.default_profile_from_config()
        if self.vault.get_active_rule() is None:
            self.vault.register_rule(
                default_profile.rule_version, default_profile.feature_means, default_profile.feature_stds, activate=True
            )
        active_rule = self.vault.get_active_rule()
        assert active_rule is not None
        ckpt = self.vault.ensure_checkpoint(active_rule.rule_version, self.hyper.initial_bias, DEFAULT_SCOPE_KEY)
        self.accumulator = DewaterRidgeAccumulator(
            ckpt.rule_version, 6, self.hyper, ckpt.weights, ckpt.bias, ckpt.step_count
        )

    def close(self) -> None:
        self.vault.close()

    def _resolve_profile(self, rule_version: str | None) -> NormRuleProfile:
        rec = self.vault.get_rule(rule_version) if rule_version else self.vault.get_active_rule()
        if rec is None:
            raise KeyError(f"Unknown or uninitialized rule_version '{rule_version}'")
        return NormRuleProfile(rec.rule_version, rec.feature_means, rec.feature_stds)

    def register_rule(
        self, rule_version: str, feature_means: dict[str, float], feature_stds: dict[str, float], activate: bool = True
    ) -> dict[str, Any]:
        profile = NormRuleProfile(rule_version, feature_means, feature_stds)
        return self.vault.register_rule(profile.rule_version, profile.feature_means, profile.feature_stds, activate).to_dict()

    def align_batch(
        self,
        batch_id: str,
        samples: Sequence[SlurryCakeSample],
        rule_version: str | None = None,
        window: CycleWindowSpec | None = None,
        micro_batch_size: int | None = None,
        expected_revision: int | None = None,
        apply_shard_isolation: bool = True,
    ) -> dict[str, Any]:
        if not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        profile = self._resolve_profile(rule_version)
        digest = _compute_payload_digest(profile.rule_version, samples, window, micro_batch_size)
        existing = self.vault.lookup_receipt(batch_id)
        if existing is not None:
            if existing.payload_digest != digest:
                raise BatchConflictError(batch_id, existing.payload_digest, digest)
            return dict(existing.response_payload, idempotent_replay=True)

        current_ckpt = self.vault.ensure_checkpoint(profile.rule_version, self.hyper.initial_bias, DEFAULT_SCOPE_KEY)
        exp_rev = current_ckpt.revision if expected_revision is None else int(expected_revision)

        self.accumulator.load_state(current_ckpt.rule_version, current_ckpt.weights, current_ckpt.bias, current_ckpt.step_count)
        switch_event = self.accumulator.ensure_rule_version(profile.rule_version, reset_bias=self.hyper.initial_bias)
        pre_state: RidgeModelState = self.accumulator.snapshot()

        plan = self.ingestor.ingest(samples, window=window, batch_size=micro_batch_size)
        ordered_in_window = [rec for mb in plan.micro_batches for rec in mb.samples]
        ordered_masks = [bit for mb in plan.micro_batches for bit in mb.valid_mask]
        veto_map, veto_summary = self.veto_guard.evaluate_batch(ordered_in_window, apply_shard_isolation=apply_shard_isolation)
        eff_weight_map = {sid: vw.effective_weight for sid, vw in veto_map.items()}
        scaled_all, norm_audit = self.normalizer.transform_batch(ordered_in_window, profile, valid_mask=ordered_masks)
        aggregate = self.reducer.reduce_by_tower(scaled_all, profile.rule_version, veto_weights=veto_map)

        offset = 0
        for mb in plan.micro_batches:
            chunk_len = len(mb.samples)
            self.accumulator.accumulate_micro_batch(
                scaled_all[offset : offset + chunk_len], effective_weights=eff_weight_map, allow_version_switch=False
            )
            offset += chunk_len

        grad_step = self.accumulator.apply_step(summary_guard=aggregate.merged_summary)
        post_state = grad_step.new_state
        recon = self.probe.reconcile_residuals(scaled_all, pre_state, post_state, eff_weight_map)

        shard_entries = [
            {"tower_id": tid, "shard_weight": s.total_weight, "valid_count": s.valid_count}
            for tid, s in sorted(aggregate.tower_summaries.items())
        ] or [{"tower_id": "NONE", "shard_weight": 0.0, "valid_count": 0}]

        candidate = VaultCheckpoint(
            DEFAULT_SCOPE_KEY, exp_rev, post_state.rule_version, post_state.weights, post_state.bias, post_state.step_count, batch_id, 0
        )
        body: dict[str, Any] = {
            "batch_id": batch_id,
            "idempotent_replay": False,
            "rule_version": profile.rule_version,
            "version_switched": switch_event is not None,
            "version_switch_event": switch_event.to_dict() if switch_event else None,
            "feed_summary": {
                "total_received": plan.total_received,
                "in_window_count": plan.in_window_count,
                "clipped_early_count": plan.clipped_early_count,
                "clipped_late_count": plan.clipped_late_count,
                "duplicate_id_dropped": plan.duplicate_id_dropped,
                "active_count": plan.active_count,
                "masked_slot_count": plan.masked_slot_count,
                "micro_batch_count": len(plan.micro_batches),
            },
            "normalization_audit": norm_audit.to_dict(),
            "veto_summary": veto_summary.to_dict(),
            "aligned_summary": aggregate.to_dict(),
            "grad_step": grad_step.to_dict(),
            "reconciliation": recon.to_dict(),
        }
        receipt = self.vault.commit_batch(batch_id, digest, exp_rev, candidate, shard_entries, body, DEFAULT_SCOPE_KEY)
        return receipt.response_payload

    def retract_shard(self, batch_id: str, tower_id: str, reason: str = "late_shard_fault") -> dict[str, Any]:
        record = self.vault.retract_shard(batch_id, tower_id, reason, DEFAULT_SCOPE_KEY)
        self.accumulator.load_state(
            record.checkpoint.rule_version, record.checkpoint.weights, record.checkpoint.bias, record.checkpoint.step_count
        )
        return record.to_dict()

    def get_vault_state(self) -> dict[str, Any]:
        active = self.vault.get_active_rule()
        ckpt = self.vault.get_checkpoint(DEFAULT_SCOPE_KEY)
        return {
            "db_mode": self.vault.journal_mode,
            "active_rule": active.to_dict() if active else None,
            "rules": [r.to_dict() for r in self.vault.list_rules()],
            "checkpoint": ckpt.to_dict() if ckpt else None,
            "recent_batches": self.vault.list_recent_batches(limit=20),
            "retractions": self.vault.list_retractions(limit=20),
        }

    def run_demo(self) -> dict[str, Any]:
        samples = self.probe.generate_synthetic_cakes(count=36, seed=1413, include_faults=True)
        aligned = self.align_batch("demo-fgd-batch-001", samples, micro_batch_size=6)
        parity = self.probe.verify_five_mode_parity(samples, self._resolve_profile(None), 6, 1413, self.hyper)
        return {
            "demo_batch": aligned["batch_id"],
            "revision": aligned["revision"],
            "rule_version": aligned["rule_version"],
            "active_samples": aligned["feed_summary"]["active_count"],
            "masked_slots": aligned["feed_summary"]["masked_slot_count"],
            "high_sulfur_preserved": aligned["veto_summary"]["high_sulfur_preserved"],
            "moisture_mean": aligned["aligned_summary"]["merged_summary"]["moisture_mean"],
            "reconciliation": aligned["reconciliation"],
            "five_mode_parity": {
                "passed": parity.passed,
                "digests_identical": parity.digests_identical,
                "max_moment_diff": parity.max_moment_diff,
                "max_param_diff": parity.max_param_diff,
            },
        }

    def run_fault_replay(self) -> dict[str, Any]:
        s1 = self.probe.generate_synthetic_cakes(count=24, seed=2026, include_faults=True)
        first = self.align_batch("fault-replay-b1", s1, micro_batch_size=6)
        replayed = self.align_batch("fault-replay-b1", s1, micro_batch_size=6)
        self.register_rule(
            "fgd-r2",
            {"slurry_ph": 5.42, "lg_ratio": 17.2, "vacuum_kpa": 57.5, "cloth_speed_mpm": 8.0, "ox_air_nm3h": 20500.0, "so2_inlet_mg": 2850.0},
            {"slurry_ph": 0.25, "lg_ratio": 2.1, "vacuum_kpa": 7.8, "cloth_speed_mpm": 1.7, "ox_air_nm3h": 4100.0, "so2_inlet_mg": 950.0},
            activate=True,
        )
        s2 = self.probe.generate_synthetic_cakes(count=16, seed=3033, include_faults=True)
        switched = self.align_batch("fault-replay-b2", s2, rule_version="fgd-r2", micro_batch_size=4)
        retraction = self.retract_shard("fault-replay-b2", "ABS-2B", reason="late_absorber_foam_audit")
        return {
            "idempotent_replay_verified": bool(replayed["idempotent_replay"]) and first["revision"] == replayed["revision"],
            "version_switch_flushed": bool(switched["version_switched"]) and switched["checkpoint"]["step_count"] == 1 and switched["checkpoint"]["rule_version"] == "fgd-r2",
            "retraction_rolled_back": retraction["checkpoint"]["rule_version"] == first["rule_version"]
            and retraction["checkpoint"]["weights"] == first["checkpoint"]["weights"]
            and retraction["new_revision"] == switched["revision"] + 1,
            "first_revision": first["revision"],
            "switched_revision": switched["revision"],
            "post_retract_revision": retraction["new_revision"],
        }
