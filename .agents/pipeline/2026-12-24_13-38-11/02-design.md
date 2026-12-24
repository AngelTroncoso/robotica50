# Technical Design: Simulated Decoupled Body for AI Integration
*(Revision 4 — findings from design-review.json addressed)*

## Overview

The system is a pure-Python, NumPy-physics simulation skeleton that exposes a stable `BrainAdapter` contract so any AI backend can be swapped in without touching the sensing or physics layers. The architecture has five dependency layers arranged in a strict DAG: `body/` (data types and physical state) ← `world/` (physics and scenarios) ← `sim_loop` (orchestrator); `brain_interface/` imports `body/` types only; `telemetry/` imports `body/` types only. No layer imports from a later one; `SimLoop` is the only module that holds references to all subsystems simultaneously.

The workspace is a fresh git repository with no existing source code, build configs, or conventions to match. All design decisions below are established from scratch following the locked interface contracts, the approved requirements document, and idiomatic Python 3.11+ practices.

---

## Technology Stack (locked)

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| Data models / validation | Pydantic v2 (`pydantic>=2.0`) |
| Numerics / physics | NumPy (`numpy>=1.24`) |
| Testing | pytest (`pytest>=7.0`), pytest-cov |
| Random number generation | `numpy.random.default_rng(seed)` — one `Generator` per episode, passed explicitly |
| Package layout | Flat (no `src/`), editable install via `pyproject.toml` |
| Serialisation | Pydantic `.model_dump()` → `json.dumps()` for JSONL |

---

## Package Layout and Import Boundaries

```
robotica/              ← workspace root (also the Python path root)
├── body/
│   ├── __init__.py
│   ├── sim_config.py          # SimConfig — defined here, re-exported from world/
│   ├── morphology/
│   │   ├── __init__.py
│   │   ├── joint.py           # Joint dataclass
│   │   ├── body_config.py     # BodyConfig Pydantic model
│   │   └── constraints.py     # pure functions: lock_joint, unlock_joint, set_gravity
│   ├── sensors_actuators/
│   │   ├── __init__.py
│   │   ├── sensor.py          # Sensor
│   │   ├── actuator.py        # Actuator
│   │   └── observation.py     # Observation, VitalSigns, Action
│   └── homeostasis/
│       ├── __init__.py
│       ├── vital_signs.py     # re-export of VitalSigns for ergonomic imports
│       └── regulator.py       # Regulator
├── world/
│   ├── __init__.py
│   ├── physics.py             # step_physics pure function
│   ├── sim_loop.py            # SimLoop, EpisodeSummary
│   ├── perturbations.py       # Perturbations
│   └── scenarios/
│       ├── __init__.py
│       ├── base_scenario.py   # BaseScenario ABC; re-exports SimConfig
│       └── balance_1dof.py    # Balance1DOF
├── brain_interface/
│   ├── __init__.py
│   ├── brain_adapter.py       # BrainAdapter ABC
│   ├── dummy_brain.py         # DummyBrain
│   └── external_stub.py       # ExternalBrainStub
├── telemetry/
│   ├── __init__.py
│   ├── episode_logger.py      # EpisodeLogger
│   ├── loop_profiler.py       # LoopProfiler
│   └── trajectory_store.py   # TrajectoryStore
├── experiments/
│   └── validate_balance.py
├── tests/
│   ├── test_morphology.py
│   ├── test_homeostasis.py
│   ├── test_sensors_actuators.py
│   ├── test_brain_interface.py
│   └── test_sim_loop.py
├── specs/
│   ├── architecture.md
│   ├── interfaces.md
│   └── tasks.md
├── pyproject.toml
└── README.md
```

Enforced import rules (design contracts, not automatically checked):

- `body/` imports only: Python stdlib, `pydantic`, `numpy`.
- `world/` imports only: `body/`, stdlib, `numpy`.
- `brain_interface/` imports only: `body/` types, stdlib.
- `telemetry/` imports only: `body/` types, stdlib, `numpy`.
- `sim_loop.py` imports from all four subsystems — it is the only module permitted to do so.

---

## `pyproject.toml`

Standard PEP 517 / PEP 660 editable layout. No `src/` directory; the workspace root is on `sys.path` via editable install (`pip install -e .`). Tests run from the workspace root with `python -m pytest tests/ -v`.

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "robotica"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["pydantic>=2.0", "numpy>=1.24"]

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-cov"]

[tool.setuptools.packages.find]
where = ["."]
include = ["body*", "world*", "brain_interface*", "telemetry*"]
```

---

## `body/` Layer

### `body/sim_config.py` — `SimConfig`

Defined in `body/` to avoid an import cycle (see constraints.py note below). Re-exported from `world/scenarios/base_scenario.py` for convenience.

```python
# body/sim_config.py
from pydantic import BaseModel

class SimConfig(BaseModel):
    dt: float = 0.02
    gravity: float = -9.81
    seed: int | None = None
    brain_timeout_ms: float = 50.0
    noise_std: float = 0.01
    safe_stop_viability: float = 0.2
```

`body/__init__.py` exports it. All modules that need `SimConfig` import it from `body.sim_config` directly; `world/scenarios/base_scenario.py` does `from body.sim_config import SimConfig` and re-exports it.

---

### `body/morphology/joint.py` — `Joint`

`Joint` is a **mutable dataclass** (not frozen; assumption A2 from requirements). No class-level mutable defaults.

```python
@dataclass
class Joint:
    name: str
    position: float          # radians
    velocity: float          # rad/s
    torque: float            # N·m (last applied)
    limits: tuple[float, float]   # (min_rad, max_rad)
    torque_max: float
    friction: float          # viscous coefficient
    inertia: float           # kg·m²
    locked: bool = False
```

**`clamp_position(self) -> None`**: sets `self.position = max(limits[0], min(limits[1], self.position))`. Returns immediately if `locked=True`. Called after every physics update.

**`apply_friction(self, dt: float) -> None`**: applies viscous friction `self.velocity -= self.friction * self.velocity * dt`. This method exists as a utility for non-physics-driven joint updates (e.g., future multi-DOF scenarios without an ODE integrator). It **must not** be called after `step_physics` for the same joint, because `step_physics` already incorporates the identical friction term in its ODE. `Balance1DOF.step()` does not call `apply_friction`. This is documented in the method's docstring. Returns immediately if `locked=True`.

**Locking invariant**: both `clamp_position` and `apply_friction` check `self.locked` and return immediately if `True`. The actuator also returns `(0.0, False)` for a locked joint. Joint itself does not enforce the invariant on arbitrary external writes — the physics layer and actuator are responsible. This is acceptable because `Joint` is a data container, not a domain entity with private state.

**`__post_init__`**: asserts `limits[0] <= limits[1]`, `torque_max > 0`, and `inertia > 0`; violation raises `ValueError` at construction time.

**Failure modes**: all operations are arithmetic on validated floats. No runtime failures once a valid `Joint` is constructed.

---

### `body/morphology/body_config.py` — `BodyConfig`

Pydantic v2 model. `joints` is `list[Joint]`; because `Joint` is a dataclass (not a Pydantic model), Pydantic v2 handles it via `arbitrary_types_allowed = True` in the model config.

```python
class BodyConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    joints: list[Joint]
    total_mass: float          # kg
    center_of_mass: list[float]  # [x, y, z] metres; [length/2] for 1-DOF

    @field_validator("joints")
    @classmethod
    def joints_non_empty(cls, v: list) -> list:
        if len(v) == 0:
            raise ValueError("joints list must not be empty")
        return v

    @field_validator("total_mass")
    @classmethod
    def total_mass_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"total_mass must be > 0, got {v}")
        return v
```

`center_of_mass` is a list of floats to allow both 1-D and 3-D bodies. For the 1-DOF pendulum, the convention is `[length/2]` where length is the pendulum rod length passed to `step_physics`.

Both validators raise `ValueError` on failure — Pydantic wraps this in `ValidationError` for the caller.

---

### `body/morphology/constraints.py` — Constraint Functions

Pure functions; no global state.

```python
def lock_joint(config: BodyConfig, name: str) -> BodyConfig: ...
def unlock_joint(config: BodyConfig, name: str) -> BodyConfig: ...
def set_gravity(sim_config: SimConfig, gravity: float) -> SimConfig: ...
```

`lock_joint` / `unlock_joint` return a **new** `BodyConfig` with the named joint's `locked` flag toggled. They do not mutate the input. If `name` does not match any joint, they raise `ValueError`.

`set_gravity` returns a new `SimConfig` with `gravity` replaced, using Pydantic v2's `.model_copy(update={"gravity": value})`.

**Import note**: `constraints.py` imports `SimConfig` from `body.sim_config` (not from `world/`), so there is no import cycle.

---

### `body/sensors_actuators/observation.py` — Shared Types

This file defines the three cross-layer Pydantic models importable from both `body/` and `brain_interface/`:

**`VitalSigns`** (Pydantic v2):
```python
class VitalSigns(BaseModel):
    energy: float            # [0,1]; ge=0, le=1
    temperature: float       # [0,1]; ge=0, le=1
    mechanical_stress: float # [0,1]; ge=0, le=1
    integrity: float         # [0,1]; ge=0, le=1
    viability: float         # [0,1]; ge=0, le=1; set by Regulator
```
All five fields carry `ge=0, le=1` validators. `viability` is accepted as a regular input field — the `Regulator` computes and sets it explicitly after calculating the weighted average.

**`Observation`** (Pydantic v2):
```python
class Observation(BaseModel):
    timestamp: float
    joint_positions: list[float]
    joint_velocities: list[float]
    joint_torques: list[float]
    contact_forces: list[float]
    proprioception: dict[str, float]
    vital_signs: VitalSigns
    symbolic_context: dict[str, Any] = {}
```
No field validators beyond type enforcement. `symbolic_context` defaults to `{}` via Pydantic's `default_factory`.

**`Action`** (Pydantic v2):
```python
from pydantic import Field

class Action(BaseModel):
    joint_torques: list[float] = Field(min_length=1)
    mode: Literal['torque', 'position', 'velocity'] = 'torque'
```
`joint_torques` has `min_length=1`, enforced by Pydantic at construction time. This prevents `Action(joint_torques=[])` from silently creating an object that causes `IndexError` downstream.

**Placement rationale**: all three live in `body/sensors_actuators/observation.py`. Both `world/` and `brain_interface/` import from there. `VitalSigns` is re-exported from `body/homeostasis/vital_signs.py` for ergonomic imports, but the canonical definition lives here.

---

### `body/sensors_actuators/sensor.py` — `Sensor`

```python
class Sensor:
    def __init__(self, joint: Joint, attribute: str, noise_std: float = 0.0,
                 rng: np.random.Generator | None = None) -> None: ...
    def read(self) -> float: ...
```

`attribute` names which `Joint` field to read (`"position"`, `"velocity"`, `"torque"`). The constructor validates `attribute in {"position", "velocity", "torque"}` and raises `ValueError` if not. `noise_std < 0` raises `ValueError`.

`read()` calls `getattr(self.joint, self.attribute)` and adds `self._rng.normal(0, self.noise_std)` if `noise_std > 0`. The design rule is: **the caller always passes an `rng` when `noise_std > 0`**. If `rng` is `None` and `noise_std > 0`, the sensor creates `np.random.default_rng()` at construction time — this is documented as non-deterministic in the docstring.

**Key design point**: `Sensor` holds a reference to the `rng` object. When the scenario calls `reset()` and rebinds `self._rng = np.random.default_rng(seed)`, this new object is **not** automatically visible to a `Sensor` created in `__init__`. Therefore, the `Sensor` is recreated inside `reset()`, after `self._rng` is established.

---

### `body/sensors_actuators/actuator.py` — `Actuator`

```python
class Actuator:
    def __init__(self, joint: Joint) -> None: ...
    def apply(self, desired_torque: float) -> tuple[float, bool]: ...
```

`apply()` clamps `desired_torque` to `[-joint.torque_max, +joint.torque_max]`, sets `joint.torque = clamped_torque`, and returns `(clamped_torque, was_clamped)`. `was_clamped` is `True` iff `abs(desired_torque) > joint.torque_max`. It does not update `joint.position` or `joint.velocity`. If `joint.locked`, it sets torque to `0.0` and returns `(0.0, False)`.

**Locked joint flag semantics**: `was_clamped` reflects torque-limit clamping only, not joint locking. A locked joint always returns `(0.0, False)` regardless of the requested torque. This distinction is documented in the method's docstring. The telemetry `flags.clamped` field will therefore be `False` for a locked joint even when a large torque was requested. This is the intended behaviour — the flag signals actuator saturation, not joint constraint.

---

### `body/homeostasis/regulator.py` — `Regulator`

```python
class Regulator:
    def __init__(self, safe_stop_threshold: float = 0.2) -> None: ...
    def update(
        self,
        vitals: VitalSigns,
        joint_torques: list[float],
        contact_forces: list[float],
        dt: float,
    ) -> tuple[VitalSigns, bool]:  # (updated_vitals, safe_stop_triggered)
        ...
```

Returns `(VitalSigns, bool)`. `safe_stop_triggered` is `True` when the newly computed `viability < safe_stop_threshold`.

**Update equations** (all values clamped to `[0,1]` after update):

| Field | Update rule |
|---|---|
| `energy` | `energy - α_e * sum(|τ_i|) * dt`; α_e = 0.01 |
| `temperature` | `temperature + α_t * sum(|τ_i|)² * dt - β_t * temperature * dt`; α_t = 0.005, β_t = 0.02 |
| `mechanical_stress` | `stress + α_s * sum(f_i) * dt - β_s * stress * dt`; α_s = 0.1, β_s = 0.05 |
| `integrity` | `integrity - α_i * max(contact_forces, default=0)`; α_i = 0.001; non-recoverable |
| `viability` | `0.4*energy + 0.2*(1-temperature) + 0.2*(1-stress) + 0.2*integrity` |

Weights sum to 1.0. Coefficients are module-level constants at the top of `regulator.py`. `Regulator` is stateless between calls — all state lives in `VitalSigns`. `integrity` uses `max(contact_forces)` without `dt` because impacts are instantaneous.

**Initial VitalSigns for a new episode**: `VitalSigns(energy=1.0, temperature=0.0, mechanical_stress=0.0, integrity=1.0, viability=1.0)`. Temperature starts at 0.0 (baseline), not 1.0.

---

## `world/` Layer

### `world/physics.py` — `step_physics`

```python
def step_physics(
    state: np.ndarray,          # [θ, ω]
    torque: float,
    dt: float,
    gravity: float,
    length: float,
    mass: float,
    friction: float,
) -> np.ndarray:                # [θ_new, ω_new]
```

Implements the inverted-pendulum ODE using semi-implicit (symplectic) Euler integration:

```
α = (gravity/length) * sin(θ) + (torque - friction*ω) / (mass * length²)
ω_new = ω + α * dt
θ_new = θ + ω_new * dt
```

The friction term `- friction * ω` appears here and **only here**. `Balance1DOF.step()` does not call `joint.apply_friction()` after invoking `step_physics`, because that would apply damping a second time (double the specified coefficient). `Joint.apply_friction` exists as a utility for non-ODE contexts and its docstring explicitly prohibits calling it alongside `step_physics`.

This is a **pure function** with no side effects. `state` is never mutated. The function does not clamp `θ` — the scenario's `done` check handles termination.

**Failure modes**: if `length <= 0` or `mass <= 0`, the result is numerically undefined. The scenario validates these at construction time. `step_physics` itself does not validate — it is a hot-path pure function.

---

### `world/scenarios/base_scenario.py` — `BaseScenario` and `SimConfig`

```python
from body.sim_config import SimConfig  # re-exported here for convenience

class BaseScenario(ABC):
    @property
    @abstractmethod
    def n_joints(self) -> int: ...

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation: ...

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, float, bool, dict]: ...

    def render(self) -> None:
        """No-op default; override for visualisation."""
        pass
```

`n_joints` is an abstract property that returns the number of joints in the scenario's body. `SimLoop` reads `scenario.n_joints` to build the safe fallback action — no access to private scenario attributes. `render()` has a default no-op so subclasses are not forced to implement it.

---

### `world/scenarios/balance_1dof.py` — `Balance1DOF`

`Balance1DOF(BaseScenario)` is the main validation scenario.

**Constructor**:

```python
def __init__(
    self,
    body_config: BodyConfig,
    sim_config: SimConfig,
    perturbations: Perturbations | None = None,
) -> None:
    self._body_config = body_config      # stored for n_joints and future use
    self._sim_config = sim_config
    self._joint = body_config.joints[0]  # 1-DOF shortcut
    self._actuator = Actuator(self._joint)
    self._regulator = Regulator(sim_config.safe_stop_viability)
    self._perturbations = perturbations

    # Physical parameters derived from body_config
    self._mass = body_config.total_mass
    self._length = body_config.center_of_mass[0] * 2
    self._friction = self._joint.friction

    # Validate at construction time (step_physics is unprotected)
    if self._mass <= 0:
        raise ValueError(f"total_mass must be > 0, got {self._mass}")
    if self._length <= 0:
        raise ValueError(f"derived length must be > 0, got {self._length}")
    # Sensor is NOT created here — it is created in reset() where the RNG exists.
    self._sensor: Sensor | None = None
    self._state: np.ndarray = np.zeros(2)
    self._vitals = VitalSigns(energy=1.0, temperature=0.0,
                              mechanical_stress=0.0, integrity=1.0, viability=1.0)
    self._t: int = 0   # step counter — also initialised here as a safety default
```

**`n_joints` property**: `return len(self._body_config.joints)` — reads `self._body_config`, which is always set by the constructor.

**`reset(seed=None)`**:

```python
def reset(self, seed: int | None = None) -> Observation:
    # Step 1: Resolve effective seed
    effective_seed = seed if seed is not None else self._sim_config.seed
    # Step 2: Create episode RNG — all randomness in this episode flows from here
    # RNG draw order per episode:
    #   (1) joint initial position  — in this method
    #   (2) sensor reads            — one per step, in _make_observation
    #   (3) perturbation samples    — one per step, in Perturbations.sample
    self._rng = np.random.default_rng(effective_seed)
    # Step 3: Recreate the sensor so it holds the new episode's RNG reference
    self._sensor = Sensor(self._joint, "position", self._sim_config.noise_std,
                          rng=self._rng)
    # Step 4: Randomise initial joint state
    self._joint.position = float(self._rng.uniform(-0.1, 0.1))
    self._joint.velocity = 0.0
    self._joint.torque = 0.0
    # Step 5: Sync physics state vector
    self._state = np.array([self._joint.position, self._joint.velocity])
    # Step 6: Fresh vital signs
    self._vitals = VitalSigns(energy=1.0, temperature=0.0,
                              mechanical_stress=0.0, integrity=1.0, viability=1.0)
    # Step 7: Reset step counter
    self._t = 0
    # Step 8: Reset perturbations
    if self._perturbations is not None:
        self._perturbations.reset()
    # Step 9: Return initial observation (timestamp = 0.0 — documented convention;
    #         use the JSONL 't' field for unique step indexing)
    return self._make_observation(timestamp=0.0, vitals=self._vitals)
```

**`step(action: Action)`** — this is the corrected version that addresses Review Findings 1 and 2:

```python
def step(self, action: Action) -> tuple[Observation, float, bool, dict]:
    dt = self._sim_config.dt

    # 1. Apply actuator (clamping + locked check)
    applied_torque, was_clamped = self._actuator.apply(action.joint_torques[0])

    # 2. Advance physics — skip entirely for locked joints (FR-1.4, AC-4)
    #    When locked, the physics state is frozen; gravity has no effect.
    if self._joint.locked:
        new_state = self._state.copy()
    else:
        # 2a. Sample perturbation (only when physics runs)
        perturbation = (
            self._perturbations.sample(self._rng)
            if self._perturbations is not None
            else 0.0
        )
        # 2b. Advance physics (pure function; friction applied once inside the ODE)
        new_state = step_physics(
            self._state, applied_torque + perturbation,
            dt, self._sim_config.gravity, self._length, self._mass, self._friction
        )

    # 3. Update joint state
    self._state = new_state
    self._joint.position = float(new_state[0])
    self._joint.velocity = float(new_state[1])

    # 4. Clamp joint position and re-sync physics state
    #    joint.clamp_position() mutates joint.position in-place; we must write
    #    the clamped value back to self._state to keep the physics integrator and
    #    the observation in sync (FR-4.2, prevents state desync on tight limits).
    self._joint.clamp_position()
    self._state[0] = self._joint.position   # re-sync after clamp

    # (joint.apply_friction is NOT called here — friction lives in the ODE)

    # 5. Compute contact force proxy
    contact_forces = [abs(applied_torque) * 0.1]

    # 6. Update homeostasis
    self._vitals, safe_stop = self._regulator.update(
        self._vitals, [applied_torque], contact_forces, dt
    )

    # 7. Build observation using current self._t, then advance counter
    obs = self._make_observation(timestamp=self._t * dt, vitals=self._vitals)
    self._t += 1

    # 8. Compute reward
    reward = -(
        abs(new_state[0])
        + 0.1 * abs(new_state[1])
        + 0.01 * abs(applied_torque)
    )

    # 9. Termination check
    done = abs(new_state[0]) > math.pi / 2 or safe_stop

    return obs, reward, done, {"clamped": was_clamped, "safe_stop": safe_stop}
```

**Timestamp convention** (NIT-1 addressed): `reset()` returns `timestamp=0.0`. The first call to `step()` builds the observation with `self._t=0` (so `timestamp=0.0`) and then increments `self._t`. Both the reset observation and the first step observation have `timestamp=0.0` by design. The JSONL `t` field (integer step index) provides unique step identification. This is documented in `Balance1DOF`'s docstring and in `specs/interfaces.md`. An alternative would be to use `timestamp=(self._t + 1) * dt` before incrementing, but that would make the reset observation and step-0 observation use inconsistent `t` values relative to the integer index; the current convention is simpler and the trade-off is documented.

`_make_observation(timestamp, vitals)`: reads `self._sensor.read()` for position (with noise), reads `self._joint.velocity` and `self._joint.torque` directly (no noise for velocity/torque in this scenario), builds `proprioception = {"sin_theta": math.sin(θ), "cos_theta": math.cos(θ)}` where `θ` is the clamped joint position, then assembles `Observation`.

**`render()`**: inherits the no-op default from `BaseScenario`.

---

### `world/perturbations.py` — `Perturbations`

```python
class Perturbations:
    def __init__(
        self,
        mode: Literal['periodic', 'stochastic'] = 'stochastic',
        impulse_magnitude: float = 1.0,
        period: int = 50,
        probability: float = 0.05,
    ) -> None: ...
    def sample(self, rng: np.random.Generator) -> float: ...
    def reset(self) -> None: ...
```

`sample()` returns an external torque: in `periodic` mode it tracks `self._step_count` and returns `impulse_magnitude` every `period` steps, then increments `self._step_count`. In `stochastic` mode it returns `rng.choice([0.0, impulse_magnitude], p=[1-probability, probability])`. The `rng` is passed in from the scenario (not stored), preserving determinism. `reset()` resets `self._step_count = 0`.

---

### `world/sim_loop.py` — `SimLoop` and `EpisodeSummary`

**`EpisodeSummary`** (dataclass — not serialised to JSON directly):

```python
@dataclass
class EpisodeSummary:
    episode_id: int
    total_steps: int
    total_reward: float
    clamp_count: int
    safe_stop_triggered: bool
    mean_latency_ms: float
    watchdog_count: int
```

**`SimLoop`**:

```python
class SimLoop:
    def __init__(
        self,
        scenario: BaseScenario,
        brain: BrainAdapter,
        sim_config: SimConfig,
        logger: EpisodeLogger,
        profiler: LoopProfiler,
        trajectory_store: TrajectoryStore,
        max_steps: int = 500,
    ) -> None: ...
    def run_episode(self, episode_id: int = 0) -> EpisodeSummary: ...
```

All three telemetry subsystems (`logger`, `profiler`, `trajectory_store`) are **required** constructor parameters with no `None` default.

**`run_episode` logic** — corrected version addressing Review Findings 4 and 5:

```python
def run_episode(self, episode_id: int = 0) -> EpisodeSummary:
    # Reset per-episode telemetry state before the scenario resets (Finding 4)
    self._profiler.reset()
    self._trajectory_store.reset()

    obs = self._scenario.reset(seed=self._sim_config.seed)

    total_reward = 0.0
    clamp_count = 0
    safe_stop_triggered = False
    watchdog_count = 0

    for t in range(self._max_steps):
        step_start = time.monotonic()

        self._profiler.start("perceive")
        self._brain.perceive(obs, obs.symbolic_context)
        self._profiler.end("perceive")

        self._profiler.start("decide")
        action, watchdog_triggered = _timed_decide(
            self._brain, self._sim_config.brain_timeout_ms, self._scenario.n_joints
        )
        self._profiler.end("decide")

        self._profiler.start("step")
        next_obs, reward, done, info = self._scenario.step(action)
        self._profiler.end("step")

        self._profiler.start("learn")
        self._brain.learn_step(obs, action, reward, next_obs, done)
        self._profiler.end("learn")

        self._profiler.start("log")
        latency_ms = self._profiler.last_total_ms()
        self._logger.log(
            episode_id, t, self._sim_config.dt,
            obs, action, reward,
            next_obs.vital_signs, latency_ms,
            clamped=info["clamped"],
            safe_stop=info["safe_stop"],
            watchdog_triggered=watchdog_triggered,
        )
        self._trajectory_store.add(next_obs)
        self._profiler.end("log")

        # Accumulate episode counters
        total_reward += reward
        if info["clamped"]:
            clamp_count += 1
        if info["safe_stop"]:
            safe_stop_triggered = True
        if watchdog_triggered:
            watchdog_count += 1

        # Rate limiter — sleep for remaining wall-clock dt after all processing
        elapsed = time.monotonic() - step_start
        sleep_time = self._sim_config.dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        obs = next_obs
        if done:
            break

    # Compute mean total latency across all five phases (Finding 5)
    phase_summary = self._profiler.summary()
    mean_latency = sum(v.get("mean", 0.0) for v in phase_summary.values())

    return EpisodeSummary(
        episode_id=episode_id,
        total_steps=t + 1,
        total_reward=total_reward,
        clamp_count=clamp_count,
        safe_stop_triggered=safe_stop_triggered,
        mean_latency_ms=mean_latency,
        watchdog_count=watchdog_count,
    )
```

**Why reset before scenario.reset()**: `self._profiler.reset()` and `self._trajectory_store.reset()` are called at the top of `run_episode()`, before `scenario.reset()`. This ensures that the first `add()` and first `start()`/`end()` pairs within the episode measure only the current episode. The alternative — resetting after `scenario.reset()` — would also be correct, but resetting first is simpler (no partial state from a failed `scenario.reset()`).

**Mean latency correctness**: `sum(v.get("mean", 0.0) for v in phase_summary.values())` sums the per-phase means over the current episode (after the profiler was reset). This equals the mean of `last_total_ms()` across all steps, because for each step the total is the sum of its phase durations. This matches the per-record `latency_ms` in JSONL semantics.

**Watchdog implementation** (`_timed_decide`): a module-level helper that runs `brain.decide()` in a `threading.Thread`. The main thread joins with timeout `brain_timeout_ms / 1000` seconds. If the thread is still alive, the safe action `Action(joint_torques=[0.0] * n_joints)` is returned with `watchdog_triggered=True`. The thread is left as a daemon thread.

**Thread-safety warning** (documented in `_timed_decide` docstring and in `ExternalBrainStub.decide` docstring): a timed-out `decide()` thread that eventually completes will access brain state concurrently with the main thread running the next step's `perceive()`. For `DummyBrain` this is harmless. For a real AI backend (`ExternalBrainStub`), the `decide()` implementation must be thread-safe or guaranteed to complete within the timeout. The system does not cancel the pending call.

```python
def _timed_decide(
    brain: BrainAdapter,
    timeout_ms: float,
    n_joints: int,
) -> tuple[Action, bool]:
    """
    Run brain.decide() in a daemon thread with a timeout.

    WARNING: If decide() exceeds the timeout, the thread continues running
    as a daemon and may access shared brain state concurrently with the next
    step's perceive() call. ExternalBrainStub implementations must be
    thread-safe or reliably complete within timeout_ms.
    """
    result: list[Action] = []

    def _target() -> None:
        result.append(brain.decide())

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout=timeout_ms / 1000.0)

    if thread.is_alive():
        return Action(joint_torques=[0.0] * n_joints), True
    return result[0], False
```

**Rate limiter**: `time.monotonic()` measured at the start of each iteration, computes `elapsed` after all processing including logging, sleeps for `max(0, dt - elapsed)`. No busy-wait.

**Determinism note**: the seed flows through `SimConfig.seed` → `scenario.reset()` → `np.random.default_rng(seed)`. The same seed always produces the same RNG sequence. The only non-deterministic source is wall-clock timing (watchdog). The watchdog test uses a `SlowBrain` that sleeps, and checks for `watchdog_triggered` in the first step's logged flags.

---

## `brain_interface/` Layer

### `brain_interface/brain_adapter.py` — `BrainAdapter`

```python
class BrainAdapter(ABC):
    @abstractmethod
    def perceive(self, obs: Observation, symbolic_context: dict[str, Any] | None = None) -> None: ...
    @abstractmethod
    def decide(self) -> Action: ...
    @abstractmethod
    def learn_step(self, obs: Observation, action: Action, reward: float,
                   next_obs: Observation, done: bool) -> None: ...
```

`perceive` and `decide` are intentionally split so a stateful brain can accumulate state in `perceive` and act in `decide`. This matches the loop structure in `SimLoop`.

---

### `brain_interface/dummy_brain.py` — `DummyBrain`

```python
class DummyBrain(BrainAdapter):
    def __init__(self, torque_limits: list[tuple[float, float]],
                 rng: np.random.Generator | None = None) -> None: ...
```

`torque_limits` is a list of `(min, max)` pairs, one per joint. `decide()` samples `self._rng.uniform(min, max)` for each joint. The internal history is `self._history: list[tuple[Observation, Action, float]] = []`, appended in `learn_step`. `perceive` stores the last observation in `self._last_obs`. `learn_step` appends to history but does no computation (intentional no-op per FR-5.2).

**Determinism**: `DummyBrain` requires an `rng` from outside. If `rng=None`, it creates `np.random.default_rng()` (non-deterministic) and writes a warning to `sys.stderr`.

---

### `brain_interface/external_stub.py` — `ExternalBrainStub`

```python
class ExternalBrainStub(BrainAdapter):
    def perceive(self, obs: Observation, symbolic_context: dict[str, Any] | None = None) -> None:
        """
        Called once per step before decide().
        Store obs and symbolic_context; update internal state representation.
        Real implementation: forward obs to your model's observation buffer.

        Thread-safety note: if decide() times out and continues running in a
        daemon thread, perceive() may be called on the main thread concurrently.
        Real implementations must guard shared mutable state accordingly.
        """
        raise NotImplementedError

    def decide(self) -> Action:
        """
        Called once per step after perceive().
        Return an Action with joint_torques sized to match the body's DOF.
        Real implementation: run inference on your model; return the action.
        Must complete within brain_timeout_ms milliseconds (SimLoop watchdog).

        Thread-safety note: if this method exceeds brain_timeout_ms, SimLoop
        substitutes a safe action and continues. This call keeps running in a
        daemon thread and may overlap with the next perceive() call. Implement
        with thread safety or ensure reliable completion within the timeout.
        """
        raise NotImplementedError

    def learn_step(self, obs: Observation, action: Action, reward: float,
                   next_obs: Observation, done: bool) -> None:
        """
        Called once per step after step().
        Real implementation: add (obs, action, reward, next_obs, done) to replay buffer;
        trigger gradient update if applicable.
        """
        raise NotImplementedError
```

---

## `telemetry/` Layer

### `telemetry/episode_logger.py` — `EpisodeLogger`

```python
class EpisodeLogger:
    def __init__(self, path: str | Path) -> None: ...
    def log(self, episode_id: int, t: int, dt: float,
            obs: Observation, action: Action, reward: float,
            homeostasis: VitalSigns, latency_ms: float,
            clamped: bool, safe_stop: bool, watchdog_triggered: bool) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> "EpisodeLogger": ...
    def __exit__(self, *args: object) -> None: ...
```

`__init__` creates the parent directory (`Path.mkdir(parents=True, exist_ok=True)`) and opens the file in **write mode (`'w'`)**. Each run overwrites the file cleanly, ensuring that two runs with the same seed produce byte-identical output files.

`log()` assembles the JSONL record as follows, then writes one line + `\n`:

```python
record = {
    "episode_id": episode_id,
    "t": t,
    "dt": dt,
    "obs": obs.model_dump(),
    "action": action.model_dump(),
    "reward": reward,
    "homeostasis": homeostasis.model_dump(),
    "latency_ms": latency_ms,
    "flags": {
        "clamped": clamped,
        "safe_stop": safe_stop,
        "watchdog_triggered": watchdog_triggered,
    },
}
self._fh.write(json.dumps(record) + "\n")
```

The three boolean flags are nested under the `"flags"` key, satisfying FR-6.1 and AC-10. `json.dumps` is used directly — no custom encoder is needed because `obs.model_dump()` and `homeostasis.model_dump()` already return plain Python dicts with JSON-serialisable values.

`close()` flushes and closes the file handle. The logger is used as a context manager (`__enter__`/`__exit__`) in `validate_balance.py` to ensure the file is closed on exception.

**Error handling**: `IOError` on write is fatal — it propagates to the caller. The file is never silently truncated.

---

### `telemetry/loop_profiler.py` — `LoopProfiler`

```python
class LoopProfiler:
    PHASES = ("perceive", "decide", "step", "learn", "log")

    def __init__(self) -> None: ...
    def start(self, phase: str) -> None: ...
    def end(self, phase: str) -> None: ...
    def last_total_ms(self) -> float: ...
    def summary(self) -> dict[str, dict[str, float]]: ...
    def reset(self) -> None: ...
```

**Extension of FR-6.2**: FR-6.2 specifies four phases (perceive, decide, step, log). This design adds a fifth — `"learn"` — to cover the full step cycle. The `run_episode` pseudo-code wraps `brain.learn_step()` with `profiler.start("learn")` / `profiler.end("learn")`. Including `learn` gives a complete latency budget and surfaces slow `learn_step` implementations that could starve the rate limiter. `PHASES` and the pseudo-code are consistent: five phases named identically.

Internally stores `dict[str, list[float]]` of durations per phase (milliseconds). `start()` records `time.monotonic()`. `end()` computes `(time.monotonic() - start) * 1000` and appends. `last_total_ms()` returns the sum of the last duration of each phase (measured over the most recently completed set of phases). `summary()` returns `{"phase": {"mean": float, "std": float}}` for all phases with at least one sample, computed with `np.mean` / `np.std`. Invalid phase name in `start()` or `end()` raises `ValueError`. `reset()` clears all stored durations.

---

### `telemetry/trajectory_store.py` — `TrajectoryStore`

```python
class TrajectoryStore:
    def __init__(self) -> None: ...
    def add(self, obs: Observation) -> None: ...
    def novelty(self) -> list[float]: ...
    def reset(self) -> None: ...
```

`add()` appends a flat vector `np.array(obs.joint_positions + obs.joint_velocities + obs.joint_torques + obs.contact_forces)` to `self._trajectory: list[np.ndarray]`. `novelty()` returns `[np.linalg.norm(trajectory[i+1] - trajectory[i]) for i in range(len-1)]`. `reset()` clears the trajectory list. `proprioception` and `vital_signs` are excluded from the novelty vector to keep the signal focused on kinematics.

---

## `experiments/validate_balance.py`

```python
#!/usr/bin/env python3
"""Validation experiment: 1-DOF inverted pendulum with DummyBrain."""
```

Execution flow:

1. Build `BodyConfig` with one `Joint`: `name="pendulum"`, `limits=(-math.pi, math.pi)`, `torque_max=5.0`, `friction=0.1`, `inertia=0.1`, `position=0.0`, `velocity=0.0`, `torque=0.0`, `locked=False`; `total_mass=1.0`, `center_of_mass=[0.5]`.
2. Build `SimConfig(seed=42, noise_std=0.01, dt=0.02, brain_timeout_ms=50.0)`.
3. Create `rng_brain = np.random.default_rng(42)` — **shared across all three episodes** (see reproducibility note below).
4. Create `Balance1DOF(body_config, sim_config)`.
5. Create `DummyBrain(torque_limits=[(-5.0, 5.0)], rng=rng_brain)`.
6. Open `EpisodeLogger("logs/validate_balance.jsonl")` as a context manager (creates `logs/` if absent; file opened in write mode — overwrites on each run).
7. Create `LoopProfiler()`, `TrajectoryStore()`.
8. Create `SimLoop(scenario, brain, sim_config, logger, profiler, trajectory_store, max_steps=500)`.
9. Loop over `episode_id` in `[0, 1, 2]`, call `sim_loop.run_episode(episode_id)`, collect `EpisodeSummary` objects.
10. Print per-episode summary (steps until fall, total reward, clamping count, safe-stop activated, mean loop latency) and aggregate summary.
11. Context manager closes `EpisodeLogger`.

**Reproducibility**: `rng_brain` is seeded with `42` once before the loop and shared across all three episodes. `SimConfig.seed=42` causes `Balance1DOF.reset()` to reseed the physics RNG at the start of each episode. These are two separate RNG instances:

- The physics/sensor/perturbation RNG is reseeded to `42` at every `reset()`, so physics draws are identical across all three episodes.
- `rng_brain` is **never reseeded between episodes**. The DummyBrain's actions in episode 1 depend on the cumulative draw count from episode 0, and episode 2 depends on episodes 0 and 1.

This design satisfies AC-2 (whole-run byte identity) because the entire three-episode sequence starts from the same seed on every run. However, **per-episode isolation is not possible without replaying all prior episodes**. If a future use case requires stand-alone episode replay, the caller must create a new `DummyBrain` per episode, each reseeded with a deterministic per-episode value (e.g., `seed + episode_id`). This coupling is intentional and documented here rather than being a hidden behaviour.

---

## `tests/` Design

Each test file is a standalone pytest module. Tests use `np.random.default_rng(0)` where RNGs are needed to avoid flakiness.

### `test_morphology.py`

- **`test_clamp_position`**: create `Joint(limits=(-1.0, 1.0), position=2.0, ...)`, call `clamp_position()`, assert `position == 1.0`.
- **`test_clamp_position_low`**: set `position = -2.0`, assert `position == -1.0` after clamp.
- **`test_locked_joint_no_movement`**: create `Joint(locked=True, ...)` with `position=0.0`. Create `Actuator`, call `apply(10.0)`. Assert returned torque `== 0.0` and `joint.position == 0.0`.
- **`test_locked_joint_through_scenario_step`** (addresses Review Finding 6 — added to `test_morphology.py` as it tests a morphology invariant exercised through the scenario):

```python
def test_locked_joint_through_scenario_step():
    joint = Joint(name="j", position=0.0, velocity=0.0, torque=0.0,
                  limits=(-math.pi, math.pi), torque_max=5.0,
                  friction=0.1, inertia=0.1, locked=True)
    body = BodyConfig(joints=[joint], total_mass=1.0, center_of_mass=[0.5])
    cfg = SimConfig(seed=0, dt=0.02)
    scenario = Balance1DOF(body, cfg)
    scenario.reset(seed=0)
    obs, _, _, _ = scenario.step(Action(joint_torques=[10.0]))
    assert obs.joint_positions[0] == pytest.approx(0.0)
    assert obs.joint_velocities[0] == pytest.approx(0.0)
```

This test validates AC-4 end-to-end: gravity does not move a locked joint because `Balance1DOF.step()` now skips `step_physics` entirely when `self._joint.locked` is `True`.

### `test_homeostasis.py`

- **`test_viability_decreases_under_extreme_torques`**: create `VitalSigns(energy=1.0, temperature=0.0, mechanical_stress=0.0, integrity=1.0, viability=1.0)`, create `Regulator`. Call `update(vitals, [100.0], [0.0], dt=0.02)` in a loop for 200 iterations. Assert `final_vitals.viability < 0.5`.
- **`test_safe_stop_triggered`**: run the same loop until `safe_stop_triggered` is `True`. Assert it triggers before `viability` reaches `0.0`.

### `test_sensors_actuators.py`

- **`test_sensor_noise_statistics`**: create `Joint(position=1.0, ...)`, `Sensor(joint, "position", noise_std=0.05, rng=default_rng(0))`. Call `read()` 10 000 times. Assert `|mean - 1.0| < 0.01` and `|std - 0.05| < 0.005`.
- **`test_actuator_clamping`**: create `Joint(torque_max=10.0, ...)`, `Actuator`. Call `apply(200.0)`. Assert returns `(10.0, True)`.
- **`test_actuator_no_clamp`**: call `apply(5.0)`. Assert returns `(5.0, False)`.

### `test_brain_interface.py`

- **`test_dummy_brain_valid_action`**: create `DummyBrain(torque_limits=[(-5.0, 5.0)], rng=default_rng(0))`. Call `decide()`. Assert result is `Action`, `len(result.joint_torques) == 1`, `abs(result.joint_torques[0]) <= 5.0`.
- **`test_symbolic_context_reaches_perceive`**: subclass `BrainAdapter` in the test; override `perceive` to capture `symbolic_context`. Call `perceive(obs, {"key": 1.0})`. Assert captured value equals `{"key": 1.0}`.

### `test_sim_loop.py`

- **`test_episode_determinism`** (addresses Review Finding 3 — byte-identical comparison replaced with field-by-field comparison excluding `latency_ms`):

  Create **two separate** `DummyBrain` instances, each constructed with `rng=np.random.default_rng(42)`. Run `SimLoop` once per brain, both with `seed=42`. Write JSONL output to two separate temp files via pytest's `tmp_path` fixture. Collect two `EpisodeSummary` objects.

  Compare `EpisodeSummary` values: assert `total_reward`, `total_steps`, and `clamp_count` are identical.

  Compare JSONL records field-by-field, **excluding `latency_ms`** (which is wall-clock non-deterministic):

  ```python
  def _records_equal_ignoring_timing(a: dict, b: dict) -> bool:
      skip = {"latency_ms"}
      return all(a[k] == b[k] for k in a if k not in skip)

  for line_a, line_b in zip(lines_a, lines_b):
      assert _records_equal_ignoring_timing(json.loads(line_a), json.loads(line_b))
  ```

  Fields compared per record: `episode_id`, `t`, `dt`, `obs`, `action`, `reward`, `homeostasis`, `flags`. This validates determinism of physics, sensors, homeostasis, and brain decisions, which is what AC-8 and NFR-1 require.

- **`test_watchdog_triggers`**: create `SlowBrain(BrainAdapter)` whose `decide()` calls `time.sleep(0.2)` (200 ms, well over the 50 ms timeout). Create `SimLoop` with `sim_config=SimConfig(brain_timeout_ms=50)`. Run one episode (1 step, via `max_steps=1`). Assert the first logged record has `flags["watchdog_triggered"] == True`. Parse the JSONL from the temp file to verify.

---

## `specs/` Documentation Files

Three Markdown files are created as documentation — not executable or imported.

- **`specs/architecture.md`**: overview of layers, import rules, design principles (embodiment, enaction, symbolic bridge, curiosity).
- **`specs/interfaces.md`**: full listing of all approved interface contracts with types and invariants; includes the timestamp convention note (see NIT-1 disposition below).
- **`specs/tasks.md`**: ordered implementation task plan (morphology → sensors → homeostasis → physics → scenario → sim_loop → brain_interface → telemetry → experiment → tests).

---

## Edge Cases and Error Handling Summary

| Scenario | Layer | Behaviour |
|---|---|---|
| `torque_max = 0` | `Joint.__post_init__` | Raises `ValueError` at construction |
| `limits[0] > limits[1]` | `Joint.__post_init__` | Raises `ValueError` |
| Physics divergence (θ → inf) | `Balance1DOF.step` | Caught by `done = abs(θ) > π/2` within one step |
| `decide()` timeout | `SimLoop._timed_decide` | Returns safe action; `watchdog_triggered=True` |
| `viability < threshold` | `Regulator.update` | Returns `safe_stop=True`; `Balance1DOF.step` sets `done=True` |
| File write failure | `EpisodeLogger.log` | Propagates `IOError`; caller (SimLoop) re-raises |
| `seed=None` | `Balance1DOF.reset` | Uses `np.random.default_rng()` (non-deterministic); documented |
| Locked joint + non-zero torque | `Balance1DOF.step` | Skips `step_physics`; `self._state` unchanged; returns `(0.0, False)` from actuator |
| `noise_std=0` | `Sensor.read` | Skips RNG call; returns exact value |
| `Action(joint_torques=[])` | Pydantic validation | Raises `ValidationError` at construction (Field min_length=1) |
| `length <= 0` or `mass <= 0` | `Balance1DOF.__init__` | Raises `ValueError` before first step |
| Joint clamping with tight limits | `Balance1DOF.step` | `clamp_position()` followed by `self._state[0] = self._joint.position`; physics and observation remain in sync |
| `joints=[]` in BodyConfig | `BodyConfig.joints_non_empty` | Raises `ValidationError` at construction |

---

## Testability Notes

- `step_physics` and `Regulator.update` are pure functions — fully unit-testable with no mocks.
- `Joint`, `BodyConfig`, `Observation`, `Action`, `VitalSigns`, `SimConfig` are dataclasses or Pydantic models — constructed inline in tests with no fixtures.
- `Balance1DOF`, `SimLoop`, `EpisodeLogger` have file-system or threading dependencies but are injectable: logger path, profiler, and trajectory store are constructor parameters, so tests can pass temp-file paths via pytest's `tmp_path`.
- `LoopProfiler.summary()` is testable by calling `start`/`end` with known sleep durations.
- The watchdog test requires a real `time.sleep` and threading — this is an integration test, appropriately in `test_sim_loop.py`.
- `test_locked_joint_through_scenario_step` crosses module boundaries (`morphology` + `world`); it lives in `test_morphology.py` because it tests a morphology invariant (locked joint immobility), not a simulation-loop property.

---

## `README.md` Structure

1. Project description (one paragraph).
2. Quick start: `pip install -e ".[dev]"`, then `python experiments/validate_balance.py`.
3. How to plug in a real AI: subclass `ExternalBrainStub`, implement the three methods, pass to `SimLoop`.
4. Test run: `python -m pytest tests/ -v`.
5. Dependency and Python version note.

---

## Review Findings Response (Revision 4)

This revision addresses all 8 findings from `design-review.json` and `03-design-review.md`. Prior findings 1–9 from the second review were fully addressed in Revision 3 (confirmed closed in `03-design-review.md`).

| # | Severity | Title | Disposition |
|---|---|---|---|
| 1 | HIGH | Locked joint position and velocity change under gravity — `Balance1DOF.step()` violates AC-4 | **Addressed.** `Balance1DOF.step()` now checks `self._joint.locked` immediately after the actuator call. When `True`, it sets `new_state = self._state.copy()` and skips `step_physics` and perturbation sampling entirely. The physics state is frozen; gravity has no effect. The corrected `step()` pseudo-code is shown in full above. |
| 2 | HIGH | State desync between `self._state` and `self._joint.position` after `clamp_position()` | **Addressed.** After calling `self._joint.clamp_position()`, the step implementation now writes the clamped value back: `self._state[0] = self._joint.position`. This keeps the physics integrator and the observation in sync for all subsequent steps. Added to the edge-case table as well. |
| 3 | HIGH | `test_episode_determinism` claims byte-identical JSONL but `latency_ms` is wall-clock non-deterministic | **Addressed.** The test design no longer claims byte-identical file comparison. Instead it uses a helper `_records_equal_ignoring_timing(a, b)` that excludes the `latency_ms` key from each record. `EpisodeSummary` scalar fields (`total_reward`, `total_steps`, `clamp_count`) are still compared for exact equality. The seven deterministic fields per record (`episode_id`, `t`, `dt`, `obs`, `action`, `reward`, `homeostasis`, `flags`) are compared field-by-field. |
| 4 | MEDIUM | `LoopProfiler` and `TrajectoryStore` not reset between episodes | **Addressed.** `run_episode()` now calls `self._profiler.reset()` and `self._trajectory_store.reset()` as the first two statements, before `scenario.reset()`. The rationale (why before, not after) is documented inline. |
| 5 | MEDIUM | `EpisodeSummary.mean_latency_ms` reports only the physics-step phase duration | **Addressed.** The final latency computation in `run_episode()` is now `mean_latency = sum(v.get("mean", 0.0) for v in phase_summary.values())`, summing all five phase means. The docstring note explains why this equals the mean of `last_total_ms()` across all steps. |
| 6 | MEDIUM | `test_morphology` locked-joint test does not exercise `step_physics` — AC-4 is not validated | **Addressed.** A new test `test_locked_joint_through_scenario_step` is added to `test_morphology.py`. It constructs a full `Balance1DOF` scenario with a locked joint, calls `scenario.step(Action(joint_torques=[10.0]))`, and asserts that both `obs.joint_positions[0]` and `obs.joint_velocities[0]` remain at the reset values (`approx(0.0)`). This test validates AC-4 end-to-end. |
| 7 (NIT-1) | NIT | `Observation.timestamp` is `0.0` for both `reset()` output and the first `step()` output | **Addressed (documented, not changed).** The duplicate-timestamp convention is now documented in the `reset()` comment block ("documented convention; use the JSONL 't' field for unique step indexing") and in the timestamp convention section of the `step()` description. The alternative (incrementing before building the observation) is discussed and rejected: it would create a mismatch between the integer `t` index (0-based loop counter) and the float `timestamp` (which would then start at `dt`, not `0.0`). The `specs/interfaces.md` file must include this note. |
| 8 (NIT-2) | NIT | `BodyConfig` empty-joints validation is claimed but not specified | **Addressed.** The `BodyConfig` section now contains an explicit `@field_validator("joints")` snippet with the `joints_non_empty` classmethod, mirroring the existing `total_mass_positive` validator. Both validators are shown in the same code block. |

