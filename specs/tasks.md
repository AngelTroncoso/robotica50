# Implementation Task Plan

Ordered task sequence. Each task depends on all tasks above it being complete.

## 1. Morphology (`body/morphology/`)

Files: `joint.py`, `body_config.py`, `constraints.py`

- Implement `Joint` dataclass with `__post_init__` validation, `clamp_position()`,
  and `apply_friction()`.
- Implement `BodyConfig` Pydantic model with `joints_non_empty` and `total_mass_positive`
  validators.
- Implement pure constraint functions: `lock_joint`, `unlock_joint`, `set_gravity`.

## 2. Sensors and Actuators (`body/sensors_actuators/`)

Files: `observation.py`, `sensor.py`, `actuator.py`

- Implement `VitalSigns`, `Observation`, and `Action` Pydantic models.
- Implement `Sensor` with attribute validation and optional Gaussian noise.
- Implement `Actuator` with torque clamping and locked-joint guard.

## 3. Homeostasis (`body/homeostasis/`)

Files: `vital_signs.py` (re-export), `regulator.py`

- Implement `Regulator.update()` with the five-equation homeostasis model.
- Module-level constants for all coefficients (α_e, α_t, β_t, α_s, β_s, α_i).
- Re-export `VitalSigns` from `vital_signs.py` for ergonomic imports.

## 4. Physics (`world/physics.py`)

- Implement `step_physics` as a pure function (semi-implicit Euler).
- No validation inside the function — scenario validates inputs at construction time.

## 5. Scenario (`world/scenarios/balance_1dof.py`)

Files: `base_scenario.py`, `balance_1dof.py`, `world/perturbations.py`

- Implement `BaseScenario` ABC.
- Implement `Perturbations` with `periodic` and `stochastic` modes.
- Implement `Balance1DOF` with `reset()`, `step()`, and `_make_observation()`.

## 6. Simulation Loop (`world/sim_loop.py`)

- Implement `EpisodeSummary` dataclass.
- Implement `_timed_decide` module-level helper with daemon-thread watchdog.
- Implement `SimLoop.run_episode()` with rate limiter and all five profiling phases.

## 7. Brain Interface (`brain_interface/`)

Files: `brain_adapter.py`, `dummy_brain.py`, `external_stub.py`

- Implement `BrainAdapter` ABC.
- Implement `DummyBrain` with per-joint uniform sampling and history list.
- Implement `ExternalBrainStub` with `NotImplementedError` bodies and thread-safety docs.

## 8. Telemetry (`telemetry/`)

Files: `episode_logger.py`, `loop_profiler.py`, `trajectory_store.py`

- Implement `EpisodeLogger` as context manager writing JSONL in write mode.
- Implement `LoopProfiler` tracking five phases with `start`/`end`/`summary`/`reset`.
- Implement `TrajectoryStore` with kinematic state vectors and L2 novelty signal.

## 9. Experiment (`experiments/validate_balance.py`)

- Build `BodyConfig` and `SimConfig` with seed=42.
- Run three episodes with `DummyBrain` and `SimLoop`.
- Print per-episode summaries; write `logs/validate_balance.jsonl`.

## 10. Tests (`tests/`)

Files: `test_morphology.py`, `test_homeostasis.py`, `test_sensors_actuators.py`,
       `test_brain_interface.py`, `test_sim_loop.py`

- Unit tests for each layer using `np.random.default_rng(0)` for reproducibility.
- Integration test for locked-joint immobility through `Balance1DOF.step()`.
- Determinism test comparing two separate runs field-by-field (excluding `latency_ms`).
- Watchdog test using `SlowBrain` with `time.sleep(0.2)`.
