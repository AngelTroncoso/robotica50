# Requirements: Simulated Decoupled Body for AI Integration

## Summary

Build a fully-modular, physics-only Python skeleton that gives an external AI agent (LLM, RL policy, or hybrid) a simulated body to inhabit. The system exposes a clean, stable `BrainAdapter` contract so any AI can be swapped in without touching the physics or sensing layers. The initial validation scenario is a 1-DOF inverted pendulum simulated with pure NumPy. The codebase must be deterministic under a fixed seed, include homeostatic vital-sign regulation, and produce structured telemetry logs for every episode.

The request comes with fully specified interface contracts, a complete file tree, and detailed per-module behaviour. All interface contracts are locked by prior user approval; this document captures *what* each component must do (not how) so that implementation and testing are unambiguous.

---

## Functional Requirements

### FR-1 · Morphology (`body/morphology/`)

- **FR-1.1** `Joint` holds: name (str), position (rad, float), velocity (float), torque (float), limits `[min, max]` (float pair), `torque_max` (float), friction (float), inertia (float), and `locked` (bool).
- **FR-1.2** `Joint.clamp_position()` clips `position` to `[limits.min, limits.max]` in-place.
- **FR-1.3** `Joint.apply_friction()` reduces `velocity` proportionally to `friction` coefficient.
- **FR-1.4** When `locked=True`, any applied torque has no effect on position or velocity.
- **FR-1.5** `BodyConfig` (Pydantic v2) holds a list of `Joint`s, total mass (float), and centre of mass (float or 3-vector).
- **FR-1.6** `Constraints` module exposes functions to lock/unlock individual joints by name and to override `gravity` in a `SimConfig` instance; both are pure functions (no side-effects on global state).

### FR-2 · Sensors & Actuators (`body/sensors_actuators/`)

- **FR-2.1** `Sensor` reads a scalar state value from a `Joint` and adds Gaussian noise with configurable `std` (default 0); returns a float.
- **FR-2.2** `Actuator` accepts a desired torque, clamps it to `[-torque_max, +torque_max]`, records whether clamping occurred (a boolean flag per call), and returns the applied torque.
- **FR-2.3** `Observation` is the Pydantic v2 model defined in the approved contracts (see §Contracts). All fields are required except `symbolic_context`, which defaults to `{}`.
- **FR-2.4** `VitalSigns` is the Pydantic v2 model defined in the approved contracts.

### FR-3 · Homeostasis (`body/homeostasis/`)

- **FR-3.1** `Regulator.update()` takes the current `VitalSigns`, the applied joint torques, and contact forces for the current time-step, and returns updated `VitalSigns`.
- **FR-3.2** Energy decreases as a function of `|torque|` magnitude; the relationship is monotonic (higher effort → faster energy depletion).
- **FR-3.3** Temperature rises with sustained high effort (cumulative high `|torque|`) and decays slowly toward baseline when effort is low.
- **FR-3.4** `mechanical_stress` increases with high contact forces and decays when contact forces are low.
- **FR-3.5** `integrity` monotonically decreases as damage accumulates; it does not recover within an episode.
- **FR-3.6** `viability` is a weighted average of energy, temperature (inverted: high temperature → lower viability contribution), mechanical_stress (inverted), and integrity.
- **FR-3.7** When `viability < safe_stop_viability` (from `SimConfig`), `Regulator` raises or returns a signal indicating safe-stop; the `SimLoop` must respond by ending the episode.

### FR-4 · Physics & World (`world/`)

- **FR-4.1** `step_physics(state, torque, dt, gravity, length, mass, friction)` implements inverted-pendulum dynamics in pure NumPy: state is `[θ, ω]`; returns next `[θ, ω]`. No external physics engine is used.
- **FR-4.2** `step_physics` is a pure function (no global state); given the same inputs it always returns the same output.
- **FR-4.3** `balance_1dof` implements `BaseScenario`. `reset(seed)` initialises the pendulum near the upright equilibrium with bounded random perturbation seeded by `seed`. `step(action)` returns `(Observation, reward, done, info)`.
- **FR-4.4** Reward formula: `−|θ| − 0.1·|ω| − 0.01·|τ|`.
- **FR-4.5** Episode terminates (`done=True`) when `|θ| > π/2` OR `viability < safe_stop_viability`.
- **FR-4.6** `Perturbations` module generates impulsive external torques, either periodic (fixed interval) or stochastic (random with configurable probability per step). Perturbations are additive on top of the action torque.
- **FR-4.7** `SimLoop` runs the cycle: `reset → [perceive → decide (watchdog) → step → learn_step → log] × max_steps`. It returns an `EpisodeSummary`.
- **FR-4.8** `SimLoop` enforces a rate limiter so wall-clock time between steps stays close to `dt`; it does not busy-wait indefinitely if the step executes faster than real time.
- **FR-4.9** Watchdog: if `decide()` takes longer than `brain_timeout_ms` milliseconds, `SimLoop` substitutes a safe action (`joint_torques=[0.0, ...]`) and records `watchdog_triggered=True` in that step's telemetry.

### FR-5 · Brain Interface (`brain_interface/`)

- **FR-5.1** `BrainAdapter` is an ABC with the three methods from the approved contracts: `perceive(obs, symbolic_context)`, `decide() → Action`, `learn_step(obs, action, reward, next_obs, done)`.
- **FR-5.2** `DummyBrain` samples joint torques uniformly at random within `[-torque_max, +torque_max]` for each joint. It stores a history list of `(obs, action, reward)` tuples internally. `learn_step` is a no-op.
- **FR-5.3** `external_stub.py` subclasses `BrainAdapter` and implements every method as `raise NotImplementedError` with a docstring explaining what a real AI must provide. It serves as the integration template for future AI backends.
- **FR-5.4** Neither `body/` nor `world/` may import from `brain_interface/`. `brain_interface/` may import types from `body/` (e.g., `Observation`, `Action`) but not from `world/`.

### FR-6 · Telemetry (`telemetry/`)

- **FR-6.1** `EpisodeLogger` writes one JSONL file; each line is a JSON object with fields: `episode_id`, `t`, `dt`, `obs` (serialised Observation), `action`, `reward`, `homeostasis` (serialised VitalSigns), `latency_ms`, and `flags` (`{clamped: bool, safe_stop: bool, watchdog_triggered: bool}`).
- **FR-6.2** `LoopProfiler` measures wall-clock duration of each named phase per step (perceive, decide, step, log) and can report mean and std per phase over an episode.
- **FR-6.3** `TrajectoryStore` accumulates observations across steps, computes per-step novelty as the L2 distance between consecutive observation vectors, and exposes the novelty signal as an optional intrinsic reward.
- **FR-6.4** `telemetry/` must not import from `brain_interface/` or `world/`.

### FR-7 · Validation Experiment (`experiments/validate_balance.py`)

- **FR-7.1** The script is executable directly (`python experiments/validate_balance.py`).
- **FR-7.2** It creates a 1-joint `BodyConfig` for the pendulum, instantiates `balance_1dof` with `SimConfig(seed=42, noise_std=0.01)`, and runs `DummyBrain` for 3 episodes of up to 500 steps each.
- **FR-7.3** At the end, it prints: steps until fall per episode, total reward per episode, total clamping count, whether safe-stop activated, and mean loop latency.
- **FR-7.4** Telemetry is saved to `logs/validate_balance.jsonl` (path relative to workspace root); the directory is created if absent.

### FR-8 · Tests (`tests/`)

- **FR-8.1** `test_morphology`: joint clamps position to limits; `locked=True` joints do not change position when torque is applied.
- **FR-8.2** `test_homeostasis`: viability decreases under extreme torques over multiple steps; safe-stop signal is raised when viability falls below the threshold.
- **FR-8.3** `test_sensors_actuators`: sensor output noise has mean ≈ 0 and std ≈ `noise_std` over many samples; actuator clamps correctly and sets the clamped flag.
- **FR-8.4** `test_brain_interface`: `DummyBrain.decide()` returns a valid `Action`; a `symbolic_context` dict passed to `perceive()` is accessible inside the call.
- **FR-8.5** `test_sim_loop`: two runs with `seed=42` produce identical `EpisodeSummary` values (determinism); a brain that always sleeps beyond `brain_timeout_ms` causes `watchdog_triggered=True` in the step flags.

### FR-9 · Package Configuration

- **FR-9.1** `pyproject.toml` uses the approved content: `name="robotica"`, `version="0.1.0"`, `requires-python=">=3.11"`, runtime dependencies `pydantic>=2.0` and `numpy>=1.24`, dev extras `pytest>=7.0` and `pytest-cov`.
- **FR-9.2** The package must be importable as `body`, `world`, `brain_interface`, `telemetry` from the workspace root (editable install or `src`-less layout).

---

## Non-Functional Requirements

- **NFR-1 · Determinism.** Given the same `seed`, every run of a scenario produces byte-identical observations, rewards, and telemetry. This requires all random number generation to flow through a single NumPy `Generator` created from that seed, passed explicitly rather than via global state.
- **NFR-2 · Dependency constraints.** Runtime: only `pydantic>=2.0` and `numpy>=1.24`. No simulation engine (PyBullet, MuJoCo, Gym). Test: only `pytest>=7.0` and `pytest-cov`.
- **NFR-3 · Type coverage.** Every public function and method has complete PEP 484 type annotations. Every public class and method has a docstring.
- **NFR-4 · Module isolation.** Import graph must respect: `body/` ← `world/` ← `sim_loop`; `brain_interface/` imports `body/` types only; `telemetry/` imports `body/` types only. No cycles. `SimLoop` is the single orchestrator that holds references to all subsystems.
- **NFR-5 · Minimal blast radius.** No use of global mutable state or module-level singletons. All configuration flows through `SimConfig` and `BodyConfig`.
- **NFR-6 · Test pass gate.** `python -m pytest tests/ -v` must exit 0 with all tests passing. `python experiments/validate_balance.py` must run without exceptions and produce `logs/validate_balance.jsonl`.

---

## Acceptance Criteria

1. `python -m pytest tests/ -v` exits with code 0 and all five test modules report at least the tests listed in FR-8.
2. Running `python experiments/validate_balance.py` twice with no code changes produces two `logs/validate_balance.jsonl` files whose contents are byte-identical.
3. `Joint.clamp_position()` on a joint with `limits=[-1.0, 1.0]` and `position=2.0` sets `position` to `1.0`.
4. Setting `locked=True` on a joint and applying any non-zero torque leaves `position` and `velocity` unchanged.
5. `Actuator` applied to a torque command of `200.0` with `torque_max=10.0` returns `10.0` and sets its `clamped` flag to `True`.
6. `Sensor` over 10 000 samples with `noise_std=0.05` produces a sample mean within `±0.01` of the noiseless reading and sample std within `±0.005` of `0.05`.
7. After enough steps with maximum-effort torques, `Regulator` lowers `viability` below `0.2`; at that point calling `Regulator.update()` (or checking its return) indicates safe-stop.
8. `balance_1dof.reset(seed=42)` followed by 10 `step()` calls with the same `Action` sequence produces the same `Observation` sequence on two independent runs.
9. A `DummyBrain` whose `decide()` sleeps for `brain_timeout_ms + 50 ms` triggers `watchdog_triggered=True` in the first step's telemetry flags.
10. Each line of `logs/validate_balance.jsonl` is valid JSON containing the keys: `episode_id`, `t`, `dt`, `obs`, `action`, `reward`, `homeostasis`, `latency_ms`, `flags`.
11. `python -c "from body.morphology.joint import Joint; from world.sim_loop import SimLoop; from brain_interface.dummy_brain import DummyBrain; from telemetry.episode_logger import EpisodeLogger"` executes without import errors.
12. `external_stub.py` calling any of `perceive`, `decide`, or `learn_step` raises `NotImplementedError`.

---

## Out of Scope

- Integration with any real physics engine (PyBullet, MuJoCo, Gazebo, Webots, ROS) — the architecture must accommodate future connectors but none are implemented here.
- Multi-DOF bodies beyond the 1-joint pendulum validation scenario.
- Any real AI backend (LLM, trained RL policy, neural network) — only `DummyBrain` and `external_stub` are in scope.
- Graphical rendering or visualisation beyond the optional `render()` stub required by `BaseScenario`.
- Network transport or remote brain execution (gRPC, REST, ZMQ).
- Persistent model weights, checkpointing, or replay buffers beyond the in-memory history in `DummyBrain`.
- Distributed or parallel episode execution.
- CI/CD pipeline or container configuration.
- Performance optimisation beyond basic rate limiting in `SimLoop`.

---

## Assumptions

> These were inferred from context. The design review should flag any that do not hold.

- **A1.** `BodyConfig` stores joints as a plain Python `list[Joint]`; joints are referenced by index (matching the order of `joint_positions` etc. in `Observation`) and by name for constraint functions.
- **A2.** The `Joint` dataclass is mutable (not frozen) so that `SimLoop` can update position/velocity each step in-place.
- **A3.** `VitalSigns` values are clamped to `[0, 1]` by the `Regulator` before returning; Pydantic validators enforce the range on construction but the regulator is responsible for not exceeding it.
- **A4.** `contact_forces` in `Observation` for the 1-DOF pendulum is a list of one element representing ground-contact force equivalent; it is computed from the physics state rather than a separate collision system.
- **A5.** `proprioception` in `Observation` is a dict of named derived signals (e.g., `{"angle_sin": ..., "angle_cos": ...}`) computed from joint state; the exact keys are defined in `balance_1dof` and not constrained here.
- **A6.** `EpisodeSummary` (returned by `SimLoop`) is a Pydantic or dataclass type containing at minimum: `episode_id`, `total_steps`, `total_reward`, `clamp_count`, `safe_stop_triggered`, and `mean_latency_ms`.
- **A7.** `LoopProfiler` and `EpisodeLogger` are instantiated per episode (or reset between episodes) so that statistics do not bleed across episodes.
- **A8.** The rate limiter in `SimLoop` uses `time.sleep()` for wall-clock pacing; it does not guarantee hard real-time scheduling.
- **A9.** The `logs/` directory is relative to the current working directory when the experiment script is run, not to the package root.
- **A10.** `specs/architecture.md`, `specs/interfaces.md`, and `specs/tasks.md` are documentation files written as Markdown; they are not executable or imported.
