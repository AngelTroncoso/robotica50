# Implementation Plan

> Worktree root: `c:\Users\angel\OneDrive\Escritorio\robotica`
> Design source: `.agents/pipeline/2026-12-24_13-38-11/02-design.md` (Revision 4, all 8 findings resolved)
> Build command: `pip install -e ".[dev]"` from worktree root
> Test command: `python -m pytest tests/ -v` from worktree root

---

- [ ] 1. **Project scaffolding** — `pyproject.toml`, package `__init__.py` files, `specs/` docs, `README.md`.
      Create `pyproject.toml` at the worktree root with the exact spec from the design: setuptools build backend, `robotica` package, `requires-python>=3.11`, dependencies `pydantic>=2.0` and `numpy>=1.24`, dev extras `pytest>=7.0` and `pytest-cov`, `tool.setuptools.packages.find` including `body*`, `world*`, `brain_interface*`, `telemetry*`. Create all package `__init__.py` files (empty initially): `body/`, `body/morphology/`, `body/sensors_actuators/`, `body/homeostasis/`, `world/`, `world/scenarios/`, `brain_interface/`, `telemetry/`. Create `specs/architecture.md`, `specs/interfaces.md` (must include the timestamp-convention note: both `reset()` and first `step()` return `timestamp=0.0`; use JSONL `t` for unique indexing), `specs/tasks.md`, and `README.md` (quick-start, plug-in-AI guide, test command).
      Files: `pyproject.toml`, `body/__init__.py`, `body/morphology/__init__.py`, `body/sensors_actuators/__init__.py`, `body/homeostasis/__init__.py`, `world/__init__.py`, `world/scenarios/__init__.py`, `brain_interface/__init__.py`, `telemetry/__init__.py`, `specs/architecture.md`, `specs/interfaces.md`, `specs/tasks.md`, `README.md`
      Verify: `pip install -e ".[dev]"` exits 0; `python -c "import body; import world; import brain_interface; import telemetry; print('OK')"` prints `OK`.

- [ ] 2. **Body layer** — `body/sim_config.py`, `body/morphology/`, `body/sensors_actuators/`, `body/homeostasis/`.
      Implement in this order within the item (each file depends on the previous):
      (a) `body/sim_config.py`: `SimConfig(BaseModel)` with fields `dt=0.02`, `gravity=-9.81`, `seed:int|None=None`, `brain_timeout_ms=50.0`, `noise_std=0.01`, `safe_stop_viability=0.2`. Update `body/__init__.py` to export `SimConfig`.
      (b) `body/morphology/joint.py`: mutable `Joint` dataclass; `__post_init__` validates `limits[0]<=limits[1]`, `torque_max>0`, `inertia>0`; `clamp_position()` and `apply_friction()` both return immediately if `locked=True`.
      (c) `body/morphology/body_config.py`: `BodyConfig(BaseModel, arbitrary_types_allowed=True)` with `joints`, `total_mass`, `center_of_mass`; validators `joints_non_empty` and `total_mass_positive`.
      (d) `body/morphology/constraints.py`: pure functions `lock_joint`, `unlock_joint` (new `BodyConfig`, raise `ValueError` if name missing), `set_gravity` (`model_copy`). Import `SimConfig` from `body.sim_config`.
      (e) `body/sensors_actuators/observation.py`: `VitalSigns` (all five fields `ge=0,le=1`), `Observation` (`symbolic_context:dict[str,Any]={}`), `Action` (`joint_torques` with `min_length=1`).
      (f) `body/sensors_actuators/sensor.py`: `Sensor` validates attribute, creates fallback non-deterministic RNG with `sys.stderr` warning when `noise_std>0` and `rng=None`.
      (g) `body/sensors_actuators/actuator.py`: `Actuator.apply()` returns `(0.0, False)` for locked joint; `was_clamped` signals torque saturation only.
      (h) `body/homeostasis/vital_signs.py`: re-exports `VitalSigns` from `body.sensors_actuators.observation`.
      (i) `body/homeostasis/regulator.py`: module-level constants (α_e=0.01, α_t=0.005, β_t=0.02, α_s=0.1, β_s=0.05, α_i=0.001); `Regulator.update()` applies the five equations, clamps to `[0,1]`, computes `viability=0.4*energy+0.2*(1-temperature)+0.2*(1-stress)+0.2*integrity`, returns `(VitalSigns, bool)`.
      Files: `body/sim_config.py`, `body/__init__.py`, `body/morphology/joint.py`, `body/morphology/body_config.py`, `body/morphology/constraints.py`, `body/sensors_actuators/observation.py`, `body/sensors_actuators/sensor.py`, `body/sensors_actuators/actuator.py`, `body/homeostasis/vital_signs.py`, `body/homeostasis/regulator.py`
      Verify: `python -c "from body.morphology.joint import Joint; from body.homeostasis.regulator import Regulator; from body.sensors_actuators.observation import Observation, VitalSigns, Action; print('body layer OK')"` prints `body layer OK`.

- [ ] 3. **World layer** — `world/physics.py`, `world/perturbations.py`, `world/scenarios/base_scenario.py`, `world/scenarios/balance_1dof.py`.
      (a) `world/physics.py`: pure function `step_physics(state, torque, dt, gravity, length, mass, friction) -> np.ndarray`. Semi-implicit Euler: `α=(gravity/length)*sin(θ)+(torque-friction*ω)/(mass*length²); ω_new=ω+α*dt; θ_new=θ+ω_new*dt`. Never mutates `state`. No validation.
      (b) `world/perturbations.py`: `Perturbations` with `periodic`/`stochastic` modes; `sample(rng)` takes RNG by argument (not stored); `reset()` clears `_step_count`.
      (c) `world/scenarios/base_scenario.py`: `BaseScenario(ABC)` with abstract `n_joints`, `reset()`, `step()`; concrete no-op `render()`. Re-exports `SimConfig` from `body.sim_config`.
      (d) `world/scenarios/balance_1dof.py`: `Balance1DOF(BaseScenario)`. Constructor validates `_mass>0` and `_length>0` (raises `ValueError`). `reset()` follows the 9-step sequence: resolve seed → create `_rng` → recreate `Sensor` → randomise joint → sync `_state` → reset vitals → `_t=0` → reset perturbations → return initial observation. `step()` follows the 10-step sequence: actuator → locked check (skip `step_physics` if locked) → update joint state → clamp and re-sync `self._state[0]` → contact forces → homeostasis → build observation with `timestamp=self._t*dt` then increment `_t` → reward → done check → return. `_make_observation()` reads sensor for position, reads velocity/torque directly, computes `sin_theta`/`cos_theta` proprioception.
      Files: `world/physics.py`, `world/perturbations.py`, `world/scenarios/base_scenario.py`, `world/scenarios/balance_1dof.py`
      Verify: `python -c "from world.physics import step_physics; import numpy as np; r=step_physics(np.array([0.1,0.0]),0.0,0.02,-9.81,1.0,1.0,0.1); print('physics OK', r)"` prints without error.

- [ ] 4. **Brain interface layer** — `brain_interface/brain_adapter.py`, `brain_interface/dummy_brain.py`, `brain_interface/external_stub.py`.
      (a) `brain_interface/brain_adapter.py`: `BrainAdapter(ABC)` with abstract `perceive(obs, symbolic_context=None)`, `decide()`, `learn_step(obs, action, reward, next_obs, done)`. Imports only from `body.sensors_actuators.observation` and stdlib.
      (b) `brain_interface/dummy_brain.py`: `DummyBrain(BrainAdapter)`; `decide()` samples `rng.uniform(min,max)` per joint from `torque_limits`; `learn_step` appends `(obs,action,reward)` to `self._history` (no-op computation); `rng=None` creates non-deterministic RNG with `sys.stderr` warning.
      (c) `brain_interface/external_stub.py`: `ExternalBrainStub(BrainAdapter)`; all three methods `raise NotImplementedError` with docstrings including thread-safety warnings for `perceive`/`decide`.
      Files: `brain_interface/brain_adapter.py`, `brain_interface/dummy_brain.py`, `brain_interface/external_stub.py`
      Verify: `python -c "from brain_interface.dummy_brain import DummyBrain; import numpy as np; b=DummyBrain([(-5.0,5.0)],rng=np.random.default_rng(0)); a=b.decide(); assert len(a.joint_torques)==1; print('brain_interface OK')"` prints `brain_interface OK`.

- [ ] 5. **Telemetry layer** — `telemetry/episode_logger.py`, `telemetry/loop_profiler.py`, `telemetry/trajectory_store.py`.
      (a) `telemetry/episode_logger.py`: `EpisodeLogger` opens in write mode `'w'` (overwrites each run); `log()` writes one JSONL line with keys `episode_id`, `t`, `dt`, `obs`, `action`, `reward`, `homeostasis`, `latency_ms`, `flags` (nested dict with `clamped`, `safe_stop`, `watchdog_triggered`); context-manager support; `IOError` propagates.
      (b) `telemetry/loop_profiler.py`: `LoopProfiler` with `PHASES=("perceive","decide","step","learn","log")`; `start`/`end` raise `ValueError` for unknown phase; `last_total_ms()` sums last duration from each phase; `summary()` returns `{phase: {"mean": float, "std": float}}`; `reset()` clears all durations.
      (c) `telemetry/trajectory_store.py`: `TrajectoryStore`; `add()` appends flat vector of `joint_positions+joint_velocities+joint_torques+contact_forces`; `novelty()` returns L2 norms between consecutive vectors; `reset()` clears list.
      Files: `telemetry/episode_logger.py`, `telemetry/loop_profiler.py`, `telemetry/trajectory_store.py`
      Verify: `python -c "import tempfile,json; from telemetry.episode_logger import EpisodeLogger; from body.sensors_actuators.observation import Observation,VitalSigns,Action; obs=Observation(timestamp=0.0,joint_positions=[0.0],joint_velocities=[0.0],joint_torques=[0.0],contact_forces=[0.0],proprioception={},vital_signs=VitalSigns(energy=1.0,temperature=0.0,mechanical_stress=0.0,integrity=1.0,viability=1.0)); a=Action(joint_torques=[1.0]); p=tempfile.mktemp(suffix='.jsonl'); e=EpisodeLogger(p); e.log(0,0,0.02,obs,a,0.0,obs.vital_signs,1.0,False,False,False); e.close(); r=json.loads(open(p).read()); assert 'flags' in r; print('telemetry OK')"` prints `telemetry OK`.

- [ ] 6. **SimLoop orchestrator** — `world/sim_loop.py`.
      `EpisodeSummary` dataclass with `episode_id`, `total_steps`, `total_reward`, `clamp_count`, `safe_stop_triggered`, `mean_latency_ms`, `watchdog_count`. Module-level `_timed_decide(brain, timeout_ms, n_joints)` runs `brain.decide()` in a `threading.Thread(daemon=True)`, joins with timeout, returns safe zero-torque `Action` with `watchdog_triggered=True` if thread still alive. `SimLoop.__init__` takes `scenario`, `brain`, `sim_config`, `logger`, `profiler`, `trajectory_store`, `max_steps=500` — all required. `run_episode()`: (1) reset profiler and trajectory_store first; (2) `scenario.reset(seed=sim_config.seed)`; (3) profile all five phases per step (perceive, decide, step, learn, log); (4) rate-limit with `time.sleep(max(0, dt - elapsed))`; (5) `mean_latency = sum(v.get("mean",0.0) for v in profiler.summary().values())`; (6) return `EpisodeSummary`.
      Files: `world/sim_loop.py`
      Verify: inline smoke test importing all layers and running 10 steps (see FEAT-006 verification command) prints `sim_loop OK`.

- [ ] 7. **Test suite and validation experiment** — `tests/` (5 files) and `experiments/validate_balance.py`.
      (a) `tests/test_morphology.py`: `test_clamp_position`, `test_clamp_position_low`, `test_locked_joint_no_movement`, `test_locked_joint_through_scenario_step` (full `Balance1DOF` with locked joint, asserts `joint_positions[0]≈0.0` and `joint_velocities[0]≈0.0` after step).
      (b) `tests/test_homeostasis.py`: `test_viability_decreases_under_extreme_torques` (200-iter loop, `viability<0.5`), `test_safe_stop_triggered` (loop until `safe_stop_triggered=True`).
      (c) `tests/test_sensors_actuators.py`: `test_sensor_noise_statistics` (10 000 reads, `|mean-1.0|<0.01`, `|std-0.05|<0.005`), `test_actuator_clamping`, `test_actuator_no_clamp`.
      (d) `tests/test_brain_interface.py`: `test_dummy_brain_valid_action`, `test_symbolic_context_reaches_perceive` (inline `BrainAdapter` subclass captures `symbolic_context`).
      (e) `tests/test_sim_loop.py`: `test_episode_determinism` (two independent `DummyBrain(rng=default_rng(42))` instances, seed=42, compare `EpisodeSummary` scalars and JSONL records excluding `latency_ms` via `_records_equal_ignoring_timing`), `test_watchdog_triggers` (`SlowBrain.decide()` sleeps 0.2 s, `brain_timeout_ms=50`, `max_steps=1`, assert `flags["watchdog_triggered"]==True`).
      (f) `experiments/validate_balance.py`: build config, create `DummyBrain` with shared `rng=default_rng(42)`, run 3 episodes inside `EpisodeLogger` context manager, print per-episode and aggregate summaries. Produces `logs/validate_balance.jsonl`.
      Files: `tests/test_morphology.py`, `tests/test_homeostasis.py`, `tests/test_sensors_actuators.py`, `tests/test_brain_interface.py`, `tests/test_sim_loop.py`, `experiments/validate_balance.py`
      Verify: `python -m pytest tests/ -v` — all 13+ tests pass, exit code 0. Then `python experiments/validate_balance.py` — prints three episode summaries, produces `logs/validate_balance.jsonl`.

---

## Digest

| File | Block | Test covering it | Build/test status |
|---|---|---|---|
| `pyproject.toml` | Entire file — package metadata and deps | Implicit (editable install + all imports) | `pip install -e ".[dev]"` → 0 |
| `body/sim_config.py` | `SimConfig` Pydantic model (6 fields) | `test_sim_loop.py` (used in every test) | `python -m pytest tests/ -v` |
| `body/morphology/joint.py` | `Joint` dataclass; `clamp_position`; `apply_friction`; `__post_init__` | `test_morphology.py` | Same |
| `body/morphology/body_config.py` | `BodyConfig` with two field validators | `test_morphology.py` | Same |
| `body/morphology/constraints.py` | `lock_joint`, `unlock_joint`, `set_gravity` | `test_morphology.py` | Same |
| `body/sensors_actuators/observation.py` | `VitalSigns`, `Observation`, `Action` | All test files | Same |
| `body/sensors_actuators/sensor.py` | `Sensor.__init__`, `Sensor.read` | `test_sensors_actuators.py` | Same |
| `body/sensors_actuators/actuator.py` | `Actuator.apply` | `test_sensors_actuators.py`, `test_morphology.py` | Same |
| `body/homeostasis/regulator.py` | 5 update equations + viability; `safe_stop` | `test_homeostasis.py` | Same |
| `body/homeostasis/vital_signs.py` | Re-export of `VitalSigns` | `test_homeostasis.py` | Same |
| `world/physics.py` | `step_physics` pure function | `test_sim_loop.py` (exercised via scenario) | Same |
| `world/perturbations.py` | `Perturbations.sample`, `reset` | `test_sim_loop.py` (exercised via scenario) | Same |
| `world/scenarios/base_scenario.py` | `BaseScenario` ABC; `SimConfig` re-export | `test_sim_loop.py`, `test_morphology.py` | Same |
| `world/scenarios/balance_1dof.py` | `reset` (9 steps); `step` (10 steps); `_make_observation` | `test_morphology.py` (locked joint), `test_sim_loop.py` | Same |
| `world/sim_loop.py` | `_timed_decide`; `SimLoop.run_episode`; `EpisodeSummary` | `test_sim_loop.py` | Same |
| `brain_interface/brain_adapter.py` | `BrainAdapter` ABC | `test_brain_interface.py` | Same |
| `brain_interface/dummy_brain.py` | `DummyBrain.decide`, `learn_step`, `perceive` | `test_brain_interface.py`, `test_sim_loop.py` | Same |
| `brain_interface/external_stub.py` | Three `NotImplementedError` stubs with docstrings | `test_brain_interface.py` | Same |
| `telemetry/episode_logger.py` | `EpisodeLogger.log`; write mode; context manager | `test_sim_loop.py` (JSONL parse in watchdog/determinism tests) | Same |
| `telemetry/loop_profiler.py` | `start`/`end`/`last_total_ms`/`summary`/`reset`; 5 phases | `test_sim_loop.py` | Same |
| `telemetry/trajectory_store.py` | `add`/`novelty`/`reset` | `test_sim_loop.py` | Same |
| `experiments/validate_balance.py` | Full 3-episode run; `EpisodeSummary` print | Manual: `python experiments/validate_balance.py` | Produces `logs/validate_balance.jsonl` |
| `tests/test_morphology.py` | 4 tests (clamp ×2, locked actuator, locked scenario step) | Self | `python -m pytest tests/test_morphology.py -v` |
| `tests/test_homeostasis.py` | 2 tests (viability decay, safe-stop) | Self | `python -m pytest tests/test_homeostasis.py -v` |
| `tests/test_sensors_actuators.py` | 3 tests (noise stats, clamp ×2) | Self | `python -m pytest tests/test_sensors_actuators.py -v` |
| `tests/test_brain_interface.py` | 2 tests (action validity, symbolic context) | Self | `python -m pytest tests/test_brain_interface.py -v` |
| `tests/test_sim_loop.py` | 2 tests (determinism, watchdog) | Self | `python -m pytest tests/test_sim_loop.py -v` |

**Verified today (exploration):** The worktree contains only `.agents/` and `.git/` — no source files exist yet. All design contracts are from the approved `02-design.md` (Revision 4). Build and test commands are `pip install -e ".[dev]"` and `python -m pytest tests/ -v` (greenfield, no prior test baseline to report).
