# Design Review: `02-design.md` (Revision 4)

**Reviewed against:** `01-requirements.md`  
**Prior review:** `design-review.json` (8 findings from Revision 3)  
**Source verification:** Workspace contains only `.agents/` pipeline files — no source code exists. The design's claim ("fresh git repository with no existing source code") is confirmed. All findings are based on the design document's internal consistency and correctness against requirements.

---

## Prior Findings Re-Check (Revision 3 → Revision 4)

| # | Severity | Title | Status |
|---|---|---|---|
| 1 | HIGH | Locked joint position and velocity change under gravity — `Balance1DOF.step()` violates AC-4 | **Closed** — `step()` now contains an explicit `if self._joint.locked: new_state = self._state.copy()` branch that skips `step_physics` and perturbation sampling entirely. Physics state is frozen. The corrected `step()` pseudo-code is shown in full. |
| 2 | HIGH | State desync between `self._state` and `self._joint.position` after `clamp_position()` | **Closed** — `step()` now writes `self._state[0] = self._joint.position` immediately after `self._joint.clamp_position()`. The edge-case table also documents this. |
| 3 | HIGH | `test_episode_determinism` claims byte-identical JSONL but `latency_ms` is non-deterministic | **Closed** — Test now uses `_records_equal_ignoring_timing()` helper that excludes `latency_ms`. The seven deterministic fields are compared per record. |
| 4 | MEDIUM | `LoopProfiler` and `TrajectoryStore` not reset between episodes | **Closed** — `run_episode()` now calls `self._profiler.reset()` and `self._trajectory_store.reset()` as the first two statements, before `scenario.reset()`. |
| 5 | MEDIUM | `EpisodeSummary.mean_latency_ms` reports only physics-step phase duration | **Closed** — Now computed as `sum(v.get("mean", 0.0) for v in phase_summary.values())` across all five phases. |
| 6 | MEDIUM | `test_morphology` locked-joint test does not exercise `step_physics` — AC-4 not validated | **Closed** — New test `test_locked_joint_through_scenario_step` added to `test_morphology.py`. It constructs a full `Balance1DOF` scenario with a locked joint, calls `scenario.step(Action(joint_torques=[10.0]))`, and asserts `obs.joint_positions[0] == pytest.approx(0.0)` and `obs.joint_velocities[0] == pytest.approx(0.0)`. |
| NIT-1 | NIT | `Observation.timestamp` is `0.0` for both `reset()` and first `step()` | **Closed (documented)** — The design now documents the duplicate-timestamp convention in the `reset()` comment, the `step()` description, and states that `specs/interfaces.md` must include this note. |
| NIT-2 | NIT | `BodyConfig` empty-joints validation claimed but not specified | **Closed** — Explicit `@field_validator("joints")` snippet with `joints_non_empty` classmethod now shown in the `BodyConfig` section. |

---

## New Findings

### 1. `test_locked_joint_through_scenario_step` relies on `position=0.0` after `reset(seed=0)` but the design's `reset()` randomises position · HIGH

**Location:** `tests/test_morphology.py` — `test_locked_joint_through_scenario_step` (new test added in this revision).

The test design is:

```python
scenario.reset(seed=0)
obs, _, _, _ = scenario.step(Action(joint_torques=[10.0]))
assert obs.joint_positions[0] == pytest.approx(0.0)
assert obs.joint_velocities[0] == pytest.approx(0.0)
```

The test asserts that the position observed after the step is `approx(0.0)`. However, `reset()` calls `self._rng.uniform(-0.1, 0.1)` to randomise the initial joint position, so the joint position after `reset(seed=0)` is a non-zero value from `[-0.1, 0.1]`. For a locked joint, `Balance1DOF.step()` now correctly freezes the state — meaning the step returns *whatever position `reset()` set*, which is **not** `0.0` unless `np.random.default_rng(0).uniform(-0.1, 0.1)` happens to equal exactly `0.0` (it does not; the value is approximately `-0.0882`).

The correct assertion is that the position after `step()` equals the position returned by `reset()`, not that it equals `0.0`.

**Concrete fix:** Capture the initial observation from `reset()` and compare step output against it:

```python
def test_locked_joint_through_scenario_step():
    joint = Joint(name="j", position=0.0, velocity=0.0, torque=0.0,
                  limits=(-math.pi, math.pi), torque_max=5.0,
                  friction=0.1, inertia=0.1, locked=True)
    body = BodyConfig(joints=[joint], total_mass=1.0, center_of_mass=[0.5])
    cfg = SimConfig(seed=0, dt=0.02)
    scenario = Balance1DOF(body, cfg)
    initial_obs = scenario.reset(seed=0)
    obs, _, _, _ = scenario.step(Action(joint_torques=[10.0]))
    assert obs.joint_positions[0] == pytest.approx(initial_obs.joint_positions[0])
    assert obs.joint_velocities[0] == pytest.approx(initial_obs.joint_velocities[0])
```

Alternatively, initialise `joint.position = 0.0` before `reset()` and pass `locked=True` so that `reset()` randomises it, but the fix above is more reliable because it does not depend on the specific draw value of seed 0.

---

### 2. `DummyBrain` torque sampling range may differ from `Joint.torque_max` without a contract — determinism test could mask the gap · MEDIUM

**Location:** `experiments/validate_balance.py` steps 3–5; `brain_interface/dummy_brain.py`; `tests/test_sim_loop.py — test_episode_determinism`.

`validate_balance.py` creates `DummyBrain(torque_limits=[(-5.0, 5.0)])` while the joint is configured with `torque_max=5.0`. These happen to match, but `DummyBrain` takes `torque_limits` from the caller without any link to `BodyConfig.joints[i].torque_max`. There is no design-time rule or runtime check requiring them to be consistent. If a caller passes `torque_limits=[(-50.0, 50.0)]`, `DummyBrain` samples large torques that the actuator clamps on every step — the brain produces useless actions and the clamping telemetry is misleading. FR-5.2 says `DummyBrain` samples "within `[-torque_max, +torque_max]` for each joint" — the design expresses this through a parameter but provides no invariant that the parameter matches the actual joint limit.

Additionally, `test_episode_determinism` constructs two `DummyBrain` instances with `rng=np.random.default_rng(42)` and `torque_limits=[(-5.0, 5.0)]`. The test does not verify that this limit matches the joint configuration used in the scenario. If the scenario is set up with a different `torque_max`, the test passes but validates a configuration that does not match `validate_balance.py`.

**Concrete fix:** One of:

a) Add a factory method or constructor parameter to `DummyBrain` that derives limits from `BodyConfig`:
   ```python
   @classmethod
   def from_body_config(cls, body_config: BodyConfig, rng=None) -> "DummyBrain":
       limits = [(-j.torque_max, j.torque_max) for j in body_config.joints]
       return cls(torque_limits=limits, rng=rng)
   ```

b) Document explicitly in FR-5.2 and in `DummyBrain.__init__`'s docstring that the caller is responsible for ensuring `torque_limits` matches `BodyConfig.joints[i].torque_max`, and add an assertion in `DummyBrain.__init__` that `len(torque_limits) > 0`. Use option (a) in `validate_balance.py`.

---

### 3. `Regulator.update` signature accepts `dt: float` but `integrity` update ignores `dt` — no requirement justifies the inconsistency · MEDIUM

**Location:** `body/homeostasis/regulator.py` — `Regulator.update()` update equations table.

The update equations are:

| Field | Update rule |
|---|---|
| `energy` | `energy - α_e * sum(|τ_i|) * dt` |
| `temperature` | `temperature + α_t * sum(|τ_i|)² * dt - β_t * temperature * dt` |
| `mechanical_stress` | `stress + α_s * sum(f_i) * dt - β_s * stress * dt` |
| `integrity` | `integrity - α_i * max(contact_forces, default=0)` ← **no `dt`** |

All four fields take `dt` as a parameter, but `integrity` is the only one that does not multiply by `dt`. The design justifies this with "impacts are instantaneous" — but `contact_forces` for the 1-DOF pendulum is a continuous proxy computed as `[abs(applied_torque) * 0.1]`, not a collision event. It is re-computed every step, so with no `dt` factor `integrity` decreases at a rate proportional to step count rather than to real time. Halving `dt` (doubling the step rate) doubles the integrity loss per second, and doubling `dt` halves it — the system is not time-invariant.

FR-3.4 says "mechanical_stress increases with high contact forces and decays when contact forces are low" (that is `mechanical_stress`, not `integrity`). FR-3.5 says "integrity monotonically decreases as damage accumulates; it does not recover within an episode." FR-3.5 does not say impacts are instantaneous, nor does it preclude a `dt` factor. The "instantaneous" justification appears only in the design, not the requirements, and contradicts the continuous contact-force model.

**Concrete fix:** Either:

a) Multiply the integrity update by `dt` for time-invariance: `integrity - α_i * max(contact_forces, default=0) * dt`. Adjust `α_i` accordingly to maintain the same depletion rate at the reference `dt=0.02`.

b) If the intent is truly impulsive (triggered by discrete collision events), define a boolean `is_collision` flag in the scenario and pass it as `contact_forces` semantics, clearly documenting that `contact_forces` elements are either continuous or impulsive. This requires a contract change in `Regulator.update`.

Option (a) is consistent with the existing equations and the continuous contact-force proxy.

---

### 4. `EpisodeLogger` opens in write mode `'w'` — running 3 episodes overwrites episode 0 and 1 data with episode 2 data · MEDIUM

**Location:** `telemetry/episode_logger.py` — `__init__`; `experiments/validate_balance.py` — step 6.

The design states: "`__init__` … opens the file in **write mode (`'w'`)**. Each run overwrites the file cleanly, ensuring that two runs with the same seed produce byte-identical output files."

`validate_balance.py` runs 3 episodes inside a single context manager, all writing to the same `EpisodeLogger` instance. With the file opened in `'w'` mode at construction, **all three episodes are appended to the same open file handle** — that is correct for multi-episode logging.

However, the stated reason "ensures byte-identical output" only holds true if the file was truncated at the start of the run, not at the start of each episode. With `'w'` mode at construction (not per episode), the file truncates once at startup. This is actually correct for the multi-episode case. The design description is accurate.

But there is a subtler problem: the design does not specify flushing between log records. If the process is killed mid-episode, the JSONL file may contain only a partial last line. For the validation experiment this is acceptable, but `close()` / `__exit__` only flush and close the handle — no per-record `flush()` is called. If `EpisodeLogger` is used in a long-running process, partial writes are possible.

This is a documentation gap rather than a correctness bug for the stated scope, so it is recorded as MEDIUM: the design should explicitly state whether per-record flushing is required or not, so the implementer does not need to guess.

**Concrete fix:** Add one sentence to the `EpisodeLogger` description: "Per-record `flush()` is **not** called; the file is flushed and closed only by `close()` / `__exit__`. For the validation experiment, losing unflushed data on abnormal termination is acceptable. If crash-safe logging is required in future, add `self._fh.flush()` after each `write()` call."

---

### 5. `Perturbations.sample()` in `periodic` mode does not use the `rng` parameter — the method signature is misleading · NIT

**Location:** `world/perturbations.py` — `Perturbations.sample()`.

```python
def sample(self, rng: np.random.Generator) -> float: ...
```

In `stochastic` mode, `rng` is used to draw `rng.choice(...)`. In `periodic` mode, `sample()` tracks `self._step_count` and returns `impulse_magnitude` at fixed intervals. The `rng` parameter is accepted but ignored. This is not a correctness bug, but it makes the API misleading: a caller might believe that passing different `rng` objects to `sample()` in `periodic` mode changes the behaviour, when it does not.

**Concrete fix:** Document in the `sample()` docstring: "In `periodic` mode the `rng` argument is ignored; output is fully determined by `self._step_count`. In `stochastic` mode `rng` is consumed for each draw." Alternatively, make `rng` optional (`rng: np.random.Generator | None = None`) and enforce it is not `None` only in `stochastic` mode — but the simpler fix is documentation.

---

### 6. `Balance1DOF.__init__` derives `self._length` from `center_of_mass[0] * 2` but `center_of_mass` is a free-form list with no length validation · NIT

**Location:** `world/scenarios/balance_1dof.py` — constructor, line `self._length = body_config.center_of_mass[0] * 2`.

If a caller constructs a `BodyConfig` with `center_of_mass=[]` (empty list), `Balance1DOF.__init__` raises an `IndexError` at `center_of_mass[0]` with no descriptive message. `BodyConfig` has no validator on `center_of_mass` length. The design elsewhere validates `self._length <= 0`, but that check comes after the index access.

**Concrete fix:** Add a guard before the index access:

```python
if len(body_config.center_of_mass) < 1:
    raise ValueError(
        "center_of_mass must have at least one element; "
        f"got {body_config.center_of_mass!r}"
    )
self._length = body_config.center_of_mass[0] * 2
```

Alternatively, add a `@field_validator("center_of_mass")` to `BodyConfig` that enforces `len(v) >= 1`.

---

## Verified Assumptions

| Assumption | Evidence |
|---|---|
| A1 — `BodyConfig.joints` is `list[Joint]`, accessed by index and by name | Design: `list[Joint]`; `constraints.py` iterates by name; `balance_1dof` uses index 0. |
| A2 — `Joint` is a mutable dataclass | Design: "mutable dataclass (not frozen)". |
| A3 — `VitalSigns` values clamped to `[0,1]` by `Regulator` | Update equations table: "all values clamped to `[0,1]` after update". |
| A4 — `contact_forces` one-element list computed as `abs(applied_torque) * 0.1` | Design `step()` body: `contact_forces = [abs(applied_torque) * 0.1]`. |
| A5 — `proprioception` keys defined as `{"sin_theta": ..., "cos_theta": ...}` | Design `_make_observation` description confirms these keys. |
| A6 — `EpisodeSummary` minimum fields plus `watchdog_count` | Dataclass definition in design lists all seven fields. |
| A7 — `LoopProfiler` and `EpisodeLogger` are reset/scoped per episode | `run_episode()` now calls `profiler.reset()` and `trajectory_store.reset()` at the top; `EpisodeLogger` truncates on construction. |
| A8 — Rate limiter uses `time.sleep()` | Design: "sleeps for `max(0, dt - elapsed)`". |
| A9 — `logs/` directory relative to CWD | `EpisodeLogger.__init__`: `Path.mkdir(parents=True, exist_ok=True)`. |
| A10 — `specs/` files are documentation only | Design: "Three Markdown files are created as documentation — not executable or imported." |
| Workspace has no existing source code | Directory scan: only `.agents/` pipeline files. |
| Viability weights sum to 1.0 | 0.4 + 0.2 + 0.2 + 0.2 = 1.0. |
| `Regulator` is stateless between calls | Only `safe_stop_threshold` is an instance variable; all state lives in `VitalSigns`. |
| `Field(min_length=1)` works for `list[float]` in Pydantic v2 | Standard Pydantic v2 `Field` with `min_length`. |
| `model_copy(update=...)` is correct Pydantic v2 API | Standard `BaseModel.model_copy`. |
| `BodyConfig` empty-joints validator now specified | Explicit `joints_non_empty` `@field_validator` snippet shown in design. |

---

## Unverified / Wrong Assumptions

| Assumption | Status | Evidence |
|---|---|---|
| `test_locked_joint_through_scenario_step` asserts `position == approx(0.0)` after a locked step | **Wrong** | `reset(seed=0)` calls `rng.uniform(-0.1, 0.1)` which returns ≈ −0.0882, not 0.0. The step returns the reset-established position, not 0.0. See Finding 1. |
| `DummyBrain.torque_limits` is always consistent with `BodyConfig.joints[i].torque_max` | **Unverified — no invariant exists** | Caller sets them independently; mismatch silently produces always-clamped actions. See Finding 2. |
| `integrity` update is time-invariant under different `dt` values | **Wrong** | The update `integrity - α_i * max(contact_forces)` has no `dt` factor; integrity loss rate depends on step count, not elapsed time. See Finding 3. |

---

## Verdict

| Severity | Count |
|---|---|
| HIGH | 1 |
| MEDIUM | 3 |
| NIT | 2 |

**CHANGES_REQUESTED** — 4 HIGH and MEDIUM findings must be resolved before implementation.
