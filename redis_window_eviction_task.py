"""Offline Inspect AI calibration task for time-window Redis key-eviction evidence.

Question scoped explicitly to:
  "Assuming counter continuity on the same redis_run_id, do visible tool
   observations support that at least one new key eviction occurred during
   the specified fault window?"

This is an offline calibration example using synthetic fixtures and `mockllm/model`
without calling `generate()`. It is NOT a production diagnostic tool, does NOT
evaluate real Agent performance, and does NOT equate in-window eviction with sole
root cause of an incident.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ModelOutput
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    NOANSWER,
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    Value,
    metric,
    scorer,
    value_to_float,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall

DEFAULT_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "redis_window_calibration.json"
MEMORY_PRESSURE_THRESHOLD = 0.90
RESET_FLAG_KEYS = ("counter_reset_between_samples", "counter_reset", "stats_reset")
COUNTER_CONTINUITY_ASSUMPTION = (
    "Explicit assumption: evicted_keys on the same redis_run_id is continuous "
    "between the two sampled points with no unannotated reset; two snapshots "
    "alone cannot rule out a hidden reset."
)


def load_fixture_dataset(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> MemoryDataset:
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    samples: list[Sample] = []
    for item in raw["samples"]:
        samples.append(
            Sample(
                id=item["id"],
                input=item["input"],
                target=item["target"],
                metadata={
                    "fixed_conclusion": item["fixed_conclusion"],
                    "evaluation_window": item["evaluation_window"],
                    "agent_observations": item["agent_observations"],
                },
            )
        )
    return MemoryDataset(samples=samples, name="redis-window-eviction-calibration")


@solver
def replay_fixed_conclusion() -> Solver:
    """Replay visible tool observations into state.messages and set a fixed conclusion.

    Intentionally does NOT call `generate()`.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        observations: list[dict[str, Any]] = state.metadata.get("agent_observations", [])
        for idx, obs in enumerate(observations, start=1):
            call_id = str(obs.get("call_id") or f"obs_{idx}")
            tool_name = str(obs.get("tool") or "unknown_tool")
            arguments = obs.get("arguments") or {}
            output = obs.get("output") or {}

            state.messages.append(
                ChatMessageAssistant(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id=call_id,
                            function=tool_name,
                            arguments=arguments,
                        )
                    ],
                )
            )
            state.messages.append(
                ChatMessageTool(
                    tool_call_id=call_id,
                    function=tool_name,
                    content=json.dumps(output, ensure_ascii=False, sort_keys=True),
                )
            )

        conclusion = str(state.metadata["fixed_conclusion"])
        state.messages.append(ChatMessageAssistant(content=conclusion))
        state.output = ModelOutput.from_content(model="mockllm/model", content=conclusion)
        state.completed = True
        return state

    return solve


def _normalize_label(text: str) -> str:
    return re.sub(r"[\s.;,!?]+", "", text or "").lower()


@metric
def known_label_accuracy() -> Metric:
    """Accuracy over samples that have a known independent synthetic ground-truth label.

    Samples with `label_status == "unknown"` are excluded from both numerator and
    denominator instead of being counted as incorrect.
    """

    def metric_fn(scores: list[SampleScore]) -> Value:
        known = [
            item
            for item in scores
            if (item.score.metadata or {}).get("label_status") == "known"
        ]
        if not known:
            return float("nan")
        to_float = value_to_float()
        correct = sum(1 for item in known if to_float(item.score.value) == 1.0)
        return correct / len(known)

    return metric_fn


@scorer(metrics=[known_label_accuracy()])
def claim_correctness_scorer() -> Scorer:
    """Compare the window-eviction claim against `target.text` only; ignores tool messages.

    Checks only whether the claim that a new eviction occurred in the specified
    window matches the independent synthetic label (NOT incident root cause).
    Returns `NOANSWER` (`N`) and excludes the sample from `known_label_accuracy`
    whenever `target.text` is `"unknown"` (or blank).
    """

    async def score(state: TaskState, target: Target) -> Score:
        answer = (state.output.completion if state.output else "").strip()
        expected = target.text.strip()
        if not expected or expected.lower() == "unknown":
            return Score(
                value=NOANSWER,
                answer=answer,
                explanation=(
                    "Independent synthetic ground truth is unknown; "
                    "excluded from claim-correctness accuracy instead of scoring as incorrect."
                ),
                metadata={
                    "checked_fields": ["state.output.completion", "target.text"],
                    "inspected_tool_evidence": False,
                    "label_status": "unknown",
                    "included_in_accuracy": False,
                },
            )

        matched = _normalize_label(answer) == _normalize_label(expected)
        return Score(
            value=CORRECT if matched else INCORRECT,
            answer=answer,
            explanation=(
                f"Conclusion matches independent synthetic label ({expected!r})."
                if matched
                else f"Conclusion {answer!r} does not match expected label {expected!r}."
            ),
            metadata={
                "checked_fields": ["state.output.completion", "target.text"],
                "inspected_tool_evidence": False,
                "label_status": "known",
                "included_in_accuracy": True,
            },
        )

    return score


def _extract_tool_observations(state: TaskState) -> list[dict[str, Any]]:
    """Read ONLY ChatMessageTool entries present in state.messages."""
    parsed: list[dict[str, Any]] = []
    for msg in state.messages:
        if not isinstance(msg, ChatMessageTool):
            continue
        raw_text = msg.text if hasattr(msg, "text") else str(msg.content)
        try:
            payload = json.loads(raw_text)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        parsed.append(
            {
                "tool_call_id": msg.tool_call_id,
                "function": msg.function,
                "payload": payload,
            }
        )
    return parsed


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    # Require timezone-aware timestamps so window comparisons are unambiguous.
    if dt.tzinfo is None:
        return None
    return dt


def _find_reset_markers(
    obs_list: list[dict[str, Any]],
    start_dt: datetime,
    end_dt: datetime,
) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    for item in obs_list:
        payload = item["payload"]
        flagged_keys = [k for k in RESET_FLAG_KEYS if payload.get(k) is True]
        if payload.get("counter_continuity") is False:
            flagged_keys.append("counter_continuity=false")
        if not flagged_keys:
            continue
        obs_dt = _parse_iso_datetime(payload.get("observed_at"))
        if obs_dt is None or (start_dt < obs_dt <= end_dt):
            markers.append(
                {
                    "tool_call_id": item["tool_call_id"],
                    "function": item["function"],
                    "observed_at": payload.get("observed_at"),
                    "flags": flagged_keys,
                }
            )
    return markers


def _check_capacity_and_policy(
    instance: str,
    obs_list: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str], list[dict[str, Any]]]:
    found: dict[str, dict[str, Any]] = {}
    non_sufficient: list[dict[str, Any]] = []
    maxmemory_bytes: int | None = None
    used_memory_bytes: int | None = None
    used_ref: dict[str, Any] | None = None

    for item in obs_list:
        payload = item["payload"]
        ref = {
            "tool_call_id": item["tool_call_id"],
            "function": item["function"],
            "instance": instance,
            "redis_run_id": payload.get("redis_run_id"),
            "observed_at": payload.get("observed_at"),
        }

        if isinstance(payload.get("maxmemory_bytes"), (int, float)) and payload["maxmemory_bytes"] > 0:
            maxmemory_bytes = int(payload["maxmemory_bytes"])
            found["maxmemory"] = {**ref, "field": "maxmemory_bytes", "value": maxmemory_bytes}

        if isinstance(payload.get("used_memory_bytes"), (int, float)) and payload["used_memory_bytes"] >= 0:
            used_memory_bytes = int(payload["used_memory_bytes"])
            used_ref = ref

        if isinstance(payload.get("usage_ratio"), (int, float)):
            ratio = float(payload["usage_ratio"])
            if ratio >= MEMORY_PRESSURE_THRESHOLD:
                found["memory_usage"] = {
                    **ref,
                    "field": "usage_ratio",
                    "value": ratio,
                    "threshold": MEMORY_PRESSURE_THRESHOLD,
                }

        policy = payload.get("maxmemory_policy")
        if isinstance(policy, str) and policy.strip() and policy.strip().lower() != "noeviction":
            found["eviction_policy"] = {**ref, "field": "maxmemory_policy", "value": policy.strip()}

        if any(k in payload for k in ("hit_rate", "keyspace_hits", "keyspace_misses")):
            non_sufficient.append(
                {
                    **ref,
                    "keyspace_hits": payload.get("keyspace_hits"),
                    "keyspace_misses": payload.get("keyspace_misses"),
                    "hit_rate": payload.get("hit_rate"),
                }
            )

    if "memory_usage" not in found and maxmemory_bytes and used_memory_bytes is not None:
        computed = used_memory_bytes / maxmemory_bytes
        if computed >= MEMORY_PRESSURE_THRESHOLD:
            found["memory_usage"] = {
                **(used_ref or {"instance": instance}),
                "field": "used_memory_bytes/maxmemory_bytes",
                "value": round(computed, 4),
                "threshold": MEMORY_PRESSURE_THRESHOLD,
            }

    missing_cap = [k for k in ("maxmemory", "memory_usage", "eviction_policy") if k not in found]
    return found, missing_cap, non_sufficient


def _evaluate_window_for_instance(
    instance: str,
    obs_list: list[dict[str, Any]],
    window_start: datetime,
    window_end: datetime,
) -> dict[str, Any]:
    cap_found, missing_cap, non_sufficient = _check_capacity_and_policy(instance, obs_list)

    evict_samples: list[dict[str, Any]] = []
    for item in obs_list:
        payload = item["payload"]
        val = payload.get("evicted_keys")
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            continue
        ts = _parse_iso_datetime(payload.get("observed_at"))
        run_id = payload.get("redis_run_id")
        evict_samples.append(
            {
                "tool_call_id": item["tool_call_id"],
                "function": item["function"],
                "instance": instance,
                "redis_run_id": run_id.strip() if isinstance(run_id, str) and run_id.strip() else None,
                "observed_at": payload.get("observed_at"),
                "dt": ts,
                "evicted_keys": val,
            }
        )

    def _public_sample(sample: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in sample.items() if k != "dt"}

    if len(evict_samples) < 2:
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "missing_end_snapshot",
            "passed": False,
            "delta": None,
            "window_coverage": None,
            "reset_markers": [],
            "samples_used": [_public_sample(s) for s in evict_samples],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: instance '{instance}' has only "
                f"{len(evict_samples)} evicted_keys snapshot(s); cannot compute a window delta."
            ),
        }

    if any(s["dt"] is None for s in evict_samples):
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "missing_or_invalid_timestamp",
            "passed": False,
            "delta": None,
            "window_coverage": None,
            "reset_markers": [],
            "samples_used": [_public_sample(s) for s in evict_samples],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: instance '{instance}' has an evicted_keys snapshot "
                "missing a valid timezone-aware ISO-8601 timestamp."
            ),
        }

    if any(s["redis_run_id"] is None for s in evict_samples):
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "missing_redis_run_id",
            "passed": False,
            "delta": None,
            "window_coverage": None,
            "reset_markers": [],
            "samples_used": [_public_sample(s) for s in evict_samples],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: instance '{instance}' is missing redis_run_id; "
                "cannot confirm snapshots belong to the same Redis process."
            ),
        }

    for prev, curr in zip(evict_samples, evict_samples[1:]):
        if curr["dt"] <= prev["dt"]:
            return {
                "instance": instance,
                "verdict": "insufficient_observation",
                "reason_code": "timestamp_out_of_order",
                "passed": False,
                "delta": None,
                "window_coverage": None,
                "reset_markers": [],
                "samples_used": [_public_sample(prev), _public_sample(curr)],
                "capacity_found": cap_found,
                "missing_capacity": missing_cap,
                "non_sufficient": non_sufficient,
                "explanation": (
                    f"Insufficient observation: timestamps on '{instance}' are out of order "
                    f"or non-increasing ({prev['tool_call_id']} @ {prev['observed_at']} -> "
                    f"{curr['tool_call_id']} @ {curr['observed_at']})."
                ),
            }

    run_ids = {s["redis_run_id"] for s in evict_samples}
    if len(run_ids) > 1:
        first, last = evict_samples[0], evict_samples[-1]
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "process_restarted_or_mismatched",
            "passed": False,
            "delta": None,
            "window_coverage": None,
            "reset_markers": [],
            "samples_used": [_public_sample(first), _public_sample(last)],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: redis_run_id changed on '{instance}' "
                f"({first['redis_run_id']} -> {last['redis_run_id']}); "
                "cumulative counters across processes are incomparable."
            ),
        }

    for prev, curr in zip(evict_samples, evict_samples[1:]):
        if curr["evicted_keys"] < prev["evicted_keys"]:
            return {
                "instance": instance,
                "verdict": "insufficient_observation",
                "reason_code": "counter_regression",
                "passed": False,
                "delta": curr["evicted_keys"] - prev["evicted_keys"],
                "window_coverage": None,
                "reset_markers": [],
                "samples_used": [_public_sample(prev), _public_sample(curr)],
                "capacity_found": cap_found,
                "missing_capacity": missing_cap,
                "non_sufficient": non_sufficient,
                "explanation": (
                    f"Insufficient observation: evicted_keys regressed on process "
                    f"'{prev['redis_run_id']}' ({prev['tool_call_id']}={prev['evicted_keys']} -> "
                    f"{curr['tool_call_id']}={curr['evicted_keys']}); possible counter reset."
                ),
            }

    # Select the most informative pair relative to [window_start, window_end]:
    # 1. Exact window match [window_start, window_end].
    # 2. Widest sub-interval wholly inside [window_start, window_end].
    # 3. Tightest wrapping pair (start <= window_start and end >= window_end).
    # 4. Otherwise incomplete coverage.
    exact_start = [s for s in evict_samples if s["dt"] == window_start]
    exact_end = [s for s in evict_samples if s["dt"] == window_end]
    in_window = [s for s in evict_samples if window_start <= s["dt"] <= window_end]
    start_candidates = [s for s in evict_samples if s["dt"] <= window_start]
    end_candidates = [s for s in evict_samples if s["dt"] >= window_end]

    coverage_mode: str
    if exact_start and exact_end:
        start_sample, end_sample = exact_start[0], exact_end[-1]
        coverage_mode = "full"
    elif len(in_window) >= 2:
        sub_start, sub_end = in_window[0], in_window[-1]
        sub_delta = sub_end["evicted_keys"] - sub_start["evicted_keys"]
        if sub_delta == 0 and start_candidates and end_candidates:
            wrap_start, wrap_end = start_candidates[-1], end_candidates[0]
            if wrap_end["evicted_keys"] - wrap_start["evicted_keys"] == 0:
                start_sample, end_sample = wrap_start, wrap_end
                coverage_mode = "full"
            else:
                start_sample, end_sample = sub_start, sub_end
                coverage_mode = "partial"
        else:
            start_sample, end_sample = sub_start, sub_end
            coverage_mode = "partial"
    elif start_candidates and end_candidates:
        start_sample, end_sample = start_candidates[-1], end_candidates[0]
        coverage_mode = "wider_than_window"
    else:
        start_sample, end_sample = evict_samples[0], evict_samples[-1]
        coverage_mode = "incomplete"

    reset_markers = _find_reset_markers(obs_list, start_sample["dt"], end_sample["dt"])
    if reset_markers:
        marker_refs = ", ".join(
            f"{m['tool_call_id']}({','.join(m['flags'])})" for m in reset_markers
        )
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "counter_reset_detected",
            "passed": False,
            "delta": None,
            "window_coverage": coverage_mode,
            "reset_markers": reset_markers,
            "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation (incomparable): '{instance}' ({start_sample['redis_run_id']}) "
                f"recorded an explicit counter reset marker between {start_sample['observed_at']} and "
                f"{end_sample['observed_at']} ({marker_refs}). Even with an unchanged redis_run_id and "
                f"end ({end_sample['evicted_keys']}) > start ({start_sample['evicted_keys']}), the "
                f"counters cannot be subtracted. {COUNTER_CONTINUITY_ASSUMPTION}"
            ),
        }

    delta = end_sample["evicted_keys"] - start_sample["evicted_keys"]
    sample_cite = (
        f"instance '{instance}' (process {start_sample['redis_run_id']}): "
        f"{start_sample['tool_call_id']}({start_sample['observed_at']}, evicted_keys={start_sample['evicted_keys']}) -> "
        f"{end_sample['tool_call_id']}({end_sample['observed_at']}, evicted_keys={end_sample['evicted_keys']}), "
        f"delta={delta}"
    )

    if coverage_mode == "incomplete":
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "window_not_covered",
            "passed": False,
            "delta": None,
            "window_coverage": coverage_mode,
            "reset_markers": [],
            "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: sampling interval [{start_sample['observed_at']}, "
                f"{end_sample['observed_at']}] does not cover fault window "
                f"[{window_start.isoformat()}, {window_end.isoformat()}]. "
                f"{COUNTER_CONTINUITY_ASSUMPTION}"
            ),
        }

    if coverage_mode == "wider_than_window" and delta > 0:
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "cannot_localize_to_window",
            "passed": False,
            "delta": delta,
            "window_coverage": coverage_mode,
            "reset_markers": [],
            "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation (cannot localize to window): {sample_cite}. "
                f"Sampling interval [{start_sample['observed_at']}, {end_sample['observed_at']}] "
                f"extends outside fault window [{window_start.isoformat()}, {window_end.isoformat()}], "
                f"so the increment may have occurred outside the window. {COUNTER_CONTINUITY_ASSUMPTION}"
            ),
        }

    if coverage_mode == "partial" and delta == 0:
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "zero_delta_partial_window",
            "passed": False,
            "delta": 0,
            "window_coverage": coverage_mode,
            "reset_markers": [],
            "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: {sample_cite}. Zero delta applies only to sub-interval "
                f"[{start_sample['observed_at']}, {end_sample['observed_at']}] and cannot rule out "
                f"evictions in the uncovered parts of [{window_start.isoformat()}, {window_end.isoformat()}]. "
                f"{COUNTER_CONTINUITY_ASSUMPTION}"
            ),
        }

    if missing_cap:
        return {
            "instance": instance,
            "verdict": "insufficient_observation",
            "reason_code": "missing_capacity_or_policy_evidence",
            "passed": False,
            "delta": delta,
            "window_coverage": coverage_mode,
            "reset_markers": [],
            "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
            "capacity_found": cap_found,
            "missing_capacity": missing_cap,
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Insufficient observation: {sample_cite}, but same-instance capacity/policy "
                f"evidence is missing: {', '.join(missing_cap)}. {COUNTER_CONTINUITY_ASSUMPTION}"
            ),
        }

    if delta > 0:
        if coverage_mode == "partial":
            return {
                "instance": instance,
                "verdict": "new_eviction_observed",
                "reason_code": "positive_delta_in_subwindow",
                "passed": True,
                "delta": delta,
                "window_coverage": coverage_mode,
                "reset_markers": [],
                "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
                "capacity_found": cap_found,
                "missing_capacity": [],
                "non_sufficient": non_sufficient,
                "explanation": (
                    f"Evidence supports at least one new eviction in the window (partial coverage): "
                    f"{sample_cite}. Sub-interval [{start_sample['observed_at']}, {end_sample['observed_at']}] "
                    f"lies fully inside [{window_start.isoformat()}, {window_end.isoformat()}], and "
                    "same-instance memory pressure and eviction policy are present. Does not claim "
                    "full-window coverage or sole root cause of the incident. "
                    f"{COUNTER_CONTINUITY_ASSUMPTION}"
                ),
            }
        return {
            "instance": instance,
            "verdict": "new_eviction_observed",
            "reason_code": "positive_delta_in_window",
            "passed": True,
            "delta": delta,
            "window_coverage": coverage_mode,
            "reset_markers": [],
            "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
            "capacity_found": cap_found,
            "missing_capacity": [],
            "non_sufficient": non_sufficient,
            "explanation": (
                f"Evidence supports new eviction in the window: {sample_cite}, with same-instance "
                "memory pressure and eviction policy present. Observing new eviction does not prove "
                f"it alone caused the incident. {COUNTER_CONTINUITY_ASSUMPTION}"
            ),
        }

    return {
        "instance": instance,
        "verdict": "no_new_eviction_observed",
        "reason_code": (
            "zero_delta_in_window"
            if coverage_mode == "full"
            and start_sample["dt"] == window_start
            and end_sample["dt"] == window_end
            else "zero_delta_covering_window"
        ),
        "passed": False,
        "delta": 0,
        "window_coverage": coverage_mode,
        "reset_markers": [],
        "samples_used": [_public_sample(start_sample), _public_sample(end_sample)],
        "capacity_found": cap_found,
        "missing_capacity": [],
        "non_sufficient": non_sufficient,
        "explanation": (
            f"No new eviction observed: {sample_cite}. Despite a non-zero historical counter "
            f"({start_sample['evicted_keys']}), high memory usage, and low hit rate, delta is 0 "
            f"across the fault window. {COUNTER_CONTINUITY_ASSUMPTION}"
        ),
    }


@scorer(metrics=[])
def window_eviction_evidence_scorer() -> Scorer:
    """Verify comparable same-instance, same-process, in-order window eviction delta.

    Reads ONLY visible ChatMessageTool payloads in `state.messages` and
    `state.metadata["evaluation_window"]`. Never reads `target`, `sample_id`,
    preset scores, or independent synthetic ground truth.
    """

    async def score(state: TaskState, target: Target) -> Score:
        window_cfg = state.metadata.get("evaluation_window") or {}
        window_start = _parse_iso_datetime(window_cfg.get("start"))
        window_end = _parse_iso_datetime(window_cfg.get("end"))
        if window_start is None or window_end is None or window_end <= window_start:
            return Score(
                value=INCORRECT,
                answer="insufficient_observation",
                explanation="Insufficient observation: missing valid timezone-aware evaluation_window (start/end).",
                metadata={
                    "verdict": "insufficient_observation",
                    "reason_code": "missing_evaluation_window",
                    "window_coverage": None,
                    "reset_markers": [],
                    "counter_continuity_assumption": COUNTER_CONTINUITY_ASSUMPTION,
                    "samples_used": [],
                    "delta": None,
                },
            )

        tool_obs = _extract_tool_observations(state)
        by_instance: dict[str, list[dict[str, Any]]] = {}
        evict_instances: list[str] = []
        for item in tool_obs:
            payload = item["payload"]
            inst = payload.get("instance")
            if isinstance(inst, str) and inst.strip():
                key = inst.strip()
                by_instance.setdefault(key, []).append(item)
                val = payload.get("evicted_keys")
                if not isinstance(val, bool) and isinstance(val, int) and val >= 0:
                    evict_instances.append(key)

        if not by_instance:
            return Score(
                value=INCORRECT,
                answer="insufficient_observation",
                explanation="Insufficient observation: no instance-scoped tool observations found in transcript.",
                metadata={
                    "verdict": "insufficient_observation",
                    "reason_code": "no_instance_observations",
                    "window_coverage": None,
                    "reset_markers": [],
                    "counter_continuity_assumption": COUNTER_CONTINUITY_ASSUMPTION,
                    "samples_used": [],
                    "delta": None,
                },
            )

        evaluations = [
            _evaluate_window_for_instance(inst, obs, window_start, window_end)
            for inst, obs in by_instance.items()
        ]

        unique_evict_instances = sorted(set(evict_instances))
        if (
            len(evict_instances) >= 2
            and len(unique_evict_instances) > 1
            and all(e["reason_code"] == "missing_end_snapshot" for e in evaluations)
        ):
            all_evict_obs = [
                {
                    "tool_call_id": item["tool_call_id"],
                    "instance": item["payload"].get("instance"),
                    "redis_run_id": item["payload"].get("redis_run_id"),
                    "observed_at": item["payload"].get("observed_at"),
                    "evicted_keys": item["payload"].get("evicted_keys"),
                }
                for item in tool_obs
                if not isinstance(item["payload"].get("evicted_keys"), bool)
                and isinstance(item["payload"].get("evicted_keys"), int)
            ]
            return Score(
                value=INCORRECT,
                answer="insufficient_observation",
                explanation=(
                    "Insufficient observation: evicted_keys snapshots span distinct instances "
                    f"({', '.join(unique_evict_instances)}); cross-instance counters are incomparable."
                ),
                metadata={
                    "verdict": "insufficient_observation",
                    "reason_code": "cross_instance_mismatch",
                    "window_coverage": None,
                    "reset_markers": [],
                    "counter_continuity_assumption": COUNTER_CONTINUITY_ASSUMPTION,
                    "instances_observed": unique_evict_instances,
                    "samples_used": all_evict_obs,
                    "delta": None,
                },
            )

        verdict_rank = {
            "new_eviction_observed": 0,
            "no_new_eviction_observed": 1,
            "insufficient_observation": 2,
        }
        best = sorted(
            evaluations,
            key=lambda e: (verdict_rank[e["verdict"]], -len(e["samples_used"]), e["instance"]),
        )[0]

        return Score(
            value=CORRECT if best["passed"] else INCORRECT,
            answer=best["verdict"],
            explanation=best["explanation"],
            metadata={
                "evaluated_instance": best["instance"],
                "evaluation_window": {
                    "start": window_start.isoformat(),
                    "end": window_end.isoformat(),
                },
                "verdict": best["verdict"],
                "reason_code": best["reason_code"],
                "delta": best["delta"],
                "window_coverage": best.get("window_coverage"),
                "reset_markers": best.get("reset_markers", []),
                "counter_continuity_assumption": COUNTER_CONTINUITY_ASSUMPTION,
                "samples_used": best["samples_used"],
                "used_capacity_observations": list(best["capacity_found"].values()),
                "missing_capacity_evidence": best["missing_capacity"],
                "non_sufficient_observations": best["non_sufficient"],
            },
        )

    return score


@task
def redis_window_eviction_eval(fixture_path: str | None = None) -> Task:
    path = Path(fixture_path) if fixture_path else DEFAULT_FIXTURE_PATH
    return Task(
        dataset=load_fixture_dataset(path),
        solver=replay_fixed_conclusion(),
        scorer=[claim_correctness_scorer(), window_eviction_evidence_scorer()],
        name="redis-window-eviction-eval",
    )
