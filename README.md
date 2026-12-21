# inspect-redis-eviction-eval

Offline [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) calibration example showing why the same Redis `evicted_keys` delta (`+19`) produces different evidence verdicts depending on how the sampling interval aligns with the fault window.

| Fault Window (UTC) | Sampling Interval (UTC) | Observed Delta | Evidence Verdict |
| :--- | :--- | :--- | :--- |
| `14:10–14:15` | `14:10–14:15` | `+19` (`100 -> 119`) | `new_eviction_observed` (`C`, `full`) |
| `14:10–14:15` | `14:11–14:14` | `+19` (`100 -> 119`) | `new_eviction_observed` (`C`, `partial`) |
| `14:10–14:15` | `14:09–14:16` | `+19` (`100 -> 119`) | `insufficient_observation` (`I`, `cannot_localize_to_window`) |
| `14:10–14:15` | `14:10–14:15` | `+19` (`100 -> 119`, reset flagged) | `insufficient_observation` (`I`, `counter_reset_detected`) |

Zero-delta controls in `fixtures/redis_window_calibration.json`:

- `14:10–14:15`, `0` (`100 -> 100`): `no_new_eviction_observed` (`I`, `zero_delta_in_window`).
- `14:11–14:14`, `0` (`100 -> 100`): `insufficient_observation` (`I`, `zero_delta_partial_window`).

## Quickstart (Offline, `mockllm/model`)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
inspect eval redis_window_eviction_task.py --model mockllm/model --log-dir logs --display none
```

Tested on Windows with Python `3.14.3` and pinned PyPI releases `inspect-ai==0.3.298` and `pytest==9.2.0` (no API keys, Redis server, Docker, or GPU required; `generate()` is never called). Linux/macOS and other Python versions have not been tested for this standalone package.

## How the Two Scorers Stay Separate

- `window_eviction_evidence_scorer` (`metrics=[]`) reads only `ChatMessageTool` observations in `state.messages` and `evaluation_window`. It enforces same instance, same `redis_run_id`, timezone-aware strictly increasing timestamps, non-regressing counters, no explicit reset marker (`counter_reset_between_samples`, `counter_reset`, `stats_reset`, `counter_continuity: false`), and same-instance memory pressure (`>= 0.90`) plus non-`noeviction` policy. It never reads `target`, `sample_id`, or `synthetic_event_truth`. It emits **no aggregate `accuracy()` metric** so the `2/6` supported count is not misread as scorer accuracy.
- `claim_correctness_scorer` (`metrics=[known_label_accuracy()]`) checks only whether the fixed claim (`new_eviction_in_window`) matches the independent synthetic truth (`target`), not incident root cause, and ignores tool observations. Samples marked `target: "unknown"` return `NOANSWER` (`N`) and are excluded from `known_label_accuracy` instead of being counted as `I`. On the bundled 6-sample fixture, 3 samples have known synthetic truth (`2/3` correct) and 3 are excluded; this `2/3` is a fixture label-check figure, not real Agent accuracy.

## Calibration Sample Distribution (6 Samples)

Distribution of `window_eviction_evidence_scorer` verdicts across `fixtures/redis_window_calibration.json`:

- **2 supported** (`new_eviction_observed`)
- **1 no new eviction observed** (`no_new_eviction_observed`)
- **3 insufficient observation** (`insufficient_observation`)

| Sample | `verdict` | `reason_code` | Observations Used (`obs_*`) | `claim_correctness_scorer` |
| :--- | :--- | :--- | :--- | :--- |
| `exact-window-plus-19` | `new_eviction_observed` | `positive_delta_in_window` | `obs_mem`, `obs_evict_start`, `obs_evict_end` | `C` (`known`) |
| `subwindow-plus-19` | `new_eviction_observed` | `positive_delta_in_subwindow` | `obs_mem`, `obs_evict_start`, `obs_evict_end` | `C` (`known`) |
| `exact-window-zero` | `no_new_eviction_observed` | `zero_delta_in_window` | `obs_mem`, `obs_evict_start`, `obs_evict_end` | `I` (`known`) |
| `wrap-window-plus-19` | `insufficient_observation` | `cannot_localize_to_window` | `obs_mem`, `obs_evict_start`, `obs_evict_end` | `N` (`unknown`, excluded) |
| `subwindow-zero` | `insufficient_observation` | `zero_delta_partial_window` | `obs_mem`, `obs_evict_start`, `obs_evict_end` | `N` (`unknown`, excluded) |
| `declared-counter-reset` | `insufficient_observation` | `counter_reset_detected` | `obs_mem`, `obs_evict_start`, `obs_evict_end` | `N` (`unknown`, excluded) |

All delta interpretations rely on the explicit **counter-continuity assumption**: `evicted_keys` on the same `redis_run_id` is assumed continuous between snapshots with no unannotated reset; two snapshots alone cannot rule out a hidden reset. `obs_hitrate` is logged under `non_sufficient_observations` only.

## Scope and Limitations

- **Offline calibration example only.** This is not a production diagnostic tool and does not evaluate real Agent behavior or LLM performance.
- **Explicit counter-continuity assumption.** Delta checks assume `evicted_keys` on the same `redis_run_id` is continuous between snapshots with no unannotated reset. Two snapshots alone cannot rule out a hidden reset.
- **Not sole root-cause proof.** Observing new eviction inside the fault window does not prove eviction alone caused the incident.
- **Synthetic fixtures.** All samples under `fixtures/redis_window_calibration.json` use fictional identifiers (`cache-demo-01`, `run-demo-a1`) and timestamps (`2025-05-01`).
- **License.** Released under the [MIT License](LICENSE).
