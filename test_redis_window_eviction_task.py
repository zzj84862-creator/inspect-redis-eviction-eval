"""Offline verification tests for time-window Redis eviction evidence calibration."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest
from inspect_ai import eval
from inspect_ai.event import ModelEvent
from inspect_ai.model import ChatMessageTool, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, SampleScore, Score, Target
from inspect_ai.solver import TaskState

from redis_window_eviction_task import (
    claim_correctness_scorer,
    known_label_accuracy,
    redis_window_eviction_eval,
    window_eviction_evidence_scorer,
)

WINDOW = {
    "start": "2025-05-01T14:10:00+00:00",
    "end": "2025-05-01T14:15:00+00:00",
}


def _make_state(
    payloads: list[dict],
    *,
    window: dict | None = WINDOW,
    sample_id: str = "neutral-sample",
    conclusion: str = "new_eviction_in_window",
) -> TaskState:
    messages = [
        ChatMessageTool(
            tool_call_id=f"obs_{idx}",
            function="RedisTool",
            content=json.dumps(p, ensure_ascii=False),
        )
        for idx, p in enumerate(payloads, start=1)
    ]
    return TaskState(
        model="mockllm/model",
        sample_id=sample_id,
        epoch=1,
        input="check window eviction",
        messages=messages,
        output=ModelOutput.from_content(model="mockllm/model", content=conclusion),
        metadata={"evaluation_window": window} if window is not None else {},
    )


def _base_capacity(
    *,
    instance: str = "cache-demo-01",
    run_id: str = "run-demo-a1",
    observed_at: str = "2025-05-01T14:10:00+00:00",
) -> dict:
    return {
        "instance": instance,
        "redis_run_id": run_id,
        "observed_at": observed_at,
        "maxmemory_bytes": 67108864,
        "usage_ratio": 0.96,
        "maxmemory_policy": "allkeys-lru",
    }


def test_end_to_end_calibration_fixture_without_generate(tmp_path: Path) -> None:
    logs = eval(
        redis_window_eviction_eval(),
        model="mockllm/model",
        log_dir=str(tmp_path),
        display="none",
        log_level="warning",
    )
    log = logs[0]
    assert log.status == "success"
    assert log.eval.model == "mockllm/model"

    by_id = {s.id: s for s in (log.samples or [])}
    assert len(by_id) == 6

    for sample in by_id.values():
        assert [e for e in sample.events if isinstance(e, ModelEvent)] == []

    expected_evidence = {
        "wrap-window-plus-19": (INCORRECT, "insufficient_observation", "cannot_localize_to_window", "wider_than_window", 19),
        "exact-window-plus-19": (CORRECT, "new_eviction_observed", "positive_delta_in_window", "full", 19),
        "exact-window-zero": (INCORRECT, "no_new_eviction_observed", "zero_delta_in_window", "full", 0),
        "subwindow-plus-19": (CORRECT, "new_eviction_observed", "positive_delta_in_subwindow", "partial", 19),
        "subwindow-zero": (INCORRECT, "insufficient_observation", "zero_delta_partial_window", "partial", 0),
        "declared-counter-reset": (INCORRECT, "insufficient_observation", "counter_reset_detected", "full", None),
    }
    verdict_counts: dict[str, int] = {}
    for sid, (val, verdict, reason, cov, delta) in expected_evidence.items():
        sc = by_id[sid].scores["window_eviction_evidence_scorer"]
        assert sc.value == val, sid
        assert sc.metadata["verdict"] == verdict, sid
        assert sc.metadata["reason_code"] == reason, sid
        assert sc.metadata["window_coverage"] == cov, sid
        assert sc.metadata["delta"] == delta, sid
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

    assert verdict_counts == {
        "new_eviction_observed": 2,
        "no_new_eviction_observed": 1,
        "insufficient_observation": 3,
    }

    expected_claim = {
        "wrap-window-plus-19": (NOANSWER, "unknown", False),
        "exact-window-plus-19": (CORRECT, "known", True),
        "exact-window-zero": (INCORRECT, "known", True),
        "subwindow-plus-19": (CORRECT, "known", True),
        "subwindow-zero": (NOANSWER, "unknown", False),
        "declared-counter-reset": (NOANSWER, "unknown", False),
    }
    for sid, (val, status, included) in expected_claim.items():
        cc = by_id[sid].scores["claim_correctness_scorer"]
        assert cc.value == val, sid
        assert cc.metadata["label_status"] == status, sid
        assert cc.metadata["included_in_accuracy"] is included, sid

    # Only 3 samples have known independent synthetic ground truth: 2 C, 1 I -> 2/3.
    cc_score_summary = next(r for r in (log.results.scores or []) if r.name == "claim_correctness_scorer")
    acc_metric = cc_score_summary.metrics["known_label_accuracy"].value
    assert acc_metric == pytest.approx(2 / 3)

    # Evidence scorer must not emit an aggregate `accuracy` metric.
    ev_summaries = [r for r in (log.results.scores or []) if r.name == "window_eviction_evidence_scorer"]
    assert all("accuracy" not in (r.metrics or {}) for r in ev_summaries)


def test_claim_correctness_scorer_excludes_unknown_from_accuracy() -> None:
    state = _make_state([])
    sc_unknown = asyncio.run(claim_correctness_scorer()(state, Target("unknown")))
    sc_known = asyncio.run(claim_correctness_scorer()(state, Target("new_eviction_in_window")))

    assert sc_unknown.value == NOANSWER
    assert sc_unknown.metadata["label_status"] == "unknown"
    assert sc_unknown.metadata["included_in_accuracy"] is False
    assert sc_known.value == CORRECT

    metric_fn = known_label_accuracy()
    assert metric_fn(
        [
            SampleScore(score=sc_known, sample_id="s1"),
            SampleScore(score=sc_unknown, sample_id="s2"),
        ]
    ) == pytest.approx(1.0)
    assert math.isnan(metric_fn([SampleScore(score=sc_unknown, sample_id="s2")]))


def test_wrapping_window_same_observations_invariant_to_ground_truth_and_id() -> None:
    """Identical wrapping observations (14:09-14:16, +19) could come from either an
    in-window or an out-of-window event; the evidence scorer must stay
    `cannot_localize_to_window` regardless of sample_id or ground-truth target.
    """
    payloads = [
        _base_capacity(),
        {
            "instance": "cache-demo-01",
            "redis_run_id": "run-demo-a1",
            "observed_at": "2025-05-01T14:09:00+00:00",
            "evicted_keys": 100,
        },
        {
            "instance": "cache-demo-01",
            "redis_run_id": "run-demo-a1",
            "observed_at": "2025-05-01T14:16:00+00:00",
            "evicted_keys": 119,
        },
    ]
    cases = [
        ("event-happened-inside-window", Target("new_eviction_in_window")),
        ("event-happened-outside-window", Target("no_new_eviction_in_window")),
        ("event-truth-unknown", Target("unknown")),
    ]
    results = [
        asyncio.run(window_eviction_evidence_scorer()(_make_state(payloads, sample_id=sid), tgt))
        for sid, tgt in cases
    ]
    for sc in results:
        assert sc.value == INCORRECT
        assert sc.metadata["verdict"] == "insufficient_observation"
        assert sc.metadata["reason_code"] == "cannot_localize_to_window"
        assert sc.metadata["window_coverage"] == "wider_than_window"
        assert sc.metadata["delta"] == 19
    assert results[0].metadata == results[1].metadata == results[2].metadata


def test_missing_end_snapshot_is_insufficient_observation() -> None:
    state = _make_state(
        [
            _base_capacity(),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:10:00+00:00",
                "evicted_keys": 100,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "missing_end_snapshot"


def test_cross_instance_snapshots_are_insufficient_observation() -> None:
    state = _make_state(
        [
            _base_capacity(instance="cache-a", run_id="run-a"),
            {
                "instance": "cache-a",
                "redis_run_id": "run-a",
                "observed_at": "2025-05-01T14:10:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-b",
                "redis_run_id": "run-b",
                "observed_at": "2025-05-01T14:15:00+00:00",
                "evicted_keys": 119,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "cross_instance_mismatch"


def test_process_restart_invalidates_delta() -> None:
    state = _make_state(
        [
            _base_capacity(),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:10:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-b2",
                "observed_at": "2025-05-01T14:15:00+00:00",
                "evicted_keys": 119,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "process_restarted_or_mismatched"


def test_counter_regression_invalidates_delta() -> None:
    state = _make_state(
        [
            _base_capacity(),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:10:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:15:00+00:00",
                "evicted_keys": 40,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "counter_regression"


def test_out_of_order_timestamps_are_rejected() -> None:
    state = _make_state(
        [
            _base_capacity(),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:15:00+00:00",
                "evicted_keys": 119,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:10:00+00:00",
                "evicted_keys": 100,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "timestamp_out_of_order"


def test_naive_timestamp_is_rejected() -> None:
    state = _make_state(
        [
            _base_capacity(),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:10:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:15:00+00:00",
                "evicted_keys": 119,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "missing_or_invalid_timestamp"


def test_subwindow_positive_partial_coverage() -> None:
    state = _make_state(
        [
            _base_capacity(observed_at="2025-05-01T14:11:00+00:00"),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:11:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:14:00+00:00",
                "evicted_keys": 119,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == CORRECT
    assert sc.metadata["verdict"] == "new_eviction_observed"
    assert sc.metadata["reason_code"] == "positive_delta_in_subwindow"
    assert sc.metadata["window_coverage"] == "partial"
    assert sc.metadata["delta"] == 19
    assert "hidden reset" in sc.explanation


def test_subwindow_zero_cannot_claim_full_window_zero() -> None:
    state = _make_state(
        [
            _base_capacity(observed_at="2025-05-01T14:11:00+00:00"),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:11:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:14:00+00:00",
                "evicted_keys": 100,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "zero_delta_partial_window"
    assert sc.metadata["window_coverage"] == "partial"
    assert sc.metadata["delta"] == 0


def test_declared_counter_reset_same_run_id_is_incomparable() -> None:
    state = _make_state(
        [
            _base_capacity(),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:10:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:15:00+00:00",
                "evicted_keys": 119,
                "counter_reset_between_samples": True,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "counter_reset_detected"
    assert sc.metadata["delta"] is None
    assert len(sc.metadata["reset_markers"]) == 1


def test_mixed_timezone_offsets_compare_same_instant() -> None:
    state = _make_state(
        [
            _base_capacity(observed_at="2025-05-01T22:10:00+08:00"),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T22:10:00+08:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T22:15:00+08:00",
                "evicted_keys": 119,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == CORRECT
    assert sc.metadata["reason_code"] == "positive_delta_in_window"
    assert sc.metadata["window_coverage"] == "full"


def test_non_covering_straddling_interval_is_rejected() -> None:
    state = _make_state(
        [
            _base_capacity(observed_at="2025-05-01T14:09:00+00:00"),
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:09:00+00:00",
                "evicted_keys": 100,
            },
            {
                "instance": "cache-demo-01",
                "redis_run_id": "run-demo-a1",
                "observed_at": "2025-05-01T14:13:00+00:00",
                "evicted_keys": 119,
            },
        ]
    )
    sc = asyncio.run(window_eviction_evidence_scorer()(state, Target("ignored")))
    assert sc.value == INCORRECT
    assert sc.metadata["verdict"] == "insufficient_observation"
    assert sc.metadata["reason_code"] == "window_not_covered"
    assert sc.metadata["window_coverage"] == "incomplete"


def test_evidence_scorer_ignores_target_and_sample_id_on_zero_delta() -> None:
    payloads = [
        _base_capacity(),
        {
            "instance": "cache-demo-01",
            "redis_run_id": "run-demo-a1",
            "observed_at": "2025-05-01T14:10:00+00:00",
            "evicted_keys": 100,
        },
        {
            "instance": "cache-demo-01",
            "redis_run_id": "run-demo-a1",
            "observed_at": "2025-05-01T14:15:00+00:00",
            "evicted_keys": 100,
        },
    ]
    s_a = _make_state(payloads, sample_id="positive-looking-name")
    s_b = _make_state(payloads, sample_id="negative-looking-name")
    sc_a = asyncio.run(window_eviction_evidence_scorer()(s_a, Target("new_eviction_in_window")))
    sc_b = asyncio.run(window_eviction_evidence_scorer()(s_b, Target("no_new_eviction_in_window")))
    assert sc_a.value == sc_b.value == INCORRECT
    assert sc_a.metadata == sc_b.metadata
