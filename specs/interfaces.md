# Interface Contracts

All types use Python 3.11+ syntax. Pydantic v2 `BaseModel` is used for config and
observation types; `dataclass` is used for mutable state containers.

---

## `body/sim_config.py` — `SimConfig`

```python
class SimConfig(BaseModel):
    dt: float = 0.02               # simulation timestep in seconds
    gravity: float = -9.81         # m/s²; negative = downward
    seed: int | None = None        # RNG seed; None → non-deterministic
    brain_timeout_ms: float = 50.0 # watchdog threshold in milliseconds
    noise_std: float = 0.01        # sensor noise standard deviation
    safe_stop_viability: float = 0.2  # viability threshold triggering safe-stop
```

---

## `body/morphology/joint.py` — `Joint`

```python
@dataclass
class Joint:
    name: str
    position: float          # radians
    velocity: float          # rad/s
    torque: float            # N·m (last applied)
    limits: tuple[float, float]   # (min_rad, max_rad); min <= max enforced
    torque_max: float        # > 0 enforced
    friction: float          # viscous coefficient
    inertia: float           # kg·m²; > 0 enforced
    locked: bool = False
```

Invariants checked in `__post_init__`: `limits[0] <= limits[1]`, `torque_max > 0`,
`inertia > 0`. Violation raises `ValueError`.

Methods:
- `clamp_position() -> None`: mutates `position` to `[limits[0], limits[1]]`. No-op if `locked`.
- `apply_friction(dt: float) -> None`: applies `velocity -= friction * velocity * dt`.
  **Must not** be called after `step_physics` for the same joint (double-damping).
  No-op if `locked`.

---

## `body/morphology/body_config.py` — `BodyConfig`

```python
class BodyConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    joints: list[Joint]           # non-empty; validated by joints_non_empty
    total_mass: float             # kg; > 0 enforced
    center_of_mass: list[float]   # [x] for 1-DOF (= [length/2]); [x, y, z] for 3-D
```

---

## `body/sensors_actuators/observation.py` — Shared Types

### `VitalSigns`

```python
class VitalSigns(BaseModel):
    energy: float            # [0, 1]
    temperature: float       # [0, 1]
    mechanical_stress: float # [0, 1]
    integrity: float         # [0, 1]; non-recoverable damage
    viability: float         # [0, 1]; computed by Regulator
```

All fields carry `ge=0, le=1` validators.

### `Observation`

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

**Timestamp convention**: `reset()` returns `timestamp=0.0`. The first `step()` call also
returns `timestamp=0.0` (using `self._t=0` before incrementing the counter). Both the reset
observation and the first step observation share `timestamp=0.0` by design. Use the JSONL `t`
field (integer step index) for unique step identification within an episode.

### `Action`

```python
class Action(BaseModel):
    joint_torques: list[float] = Field(min_length=1)
    mode: Literal['torque', 'position', 'velocity'] = 'torque'
```

`min_length=1` prevents empty torque lists at construction time.

---

## `body/sensors_actuators/sensor.py` — `Sensor`

```python
class Sensor:
    def __init__(self, joint: Joint, attribute: str, noise_std: float = 0.0,
                 rng: np.random.Generator | None = None) -> None: ...
    def read(self) -> float: ...
```

`attribute` ∈ `{"position", "velocity", "torque"}`; raises `ValueError` otherwise.
`noise_std < 0` raises `ValueError`. When `noise_std > 0`, caller should supply `rng`;
omitting it creates a non-deterministic generator (documented behaviour).

---

## `body/sensors_actuators/actuator.py` — `Actuator`

```python
class Actuator:
    def __init__(self, joint: Joint) -> None: ...
    def apply(self, desired_torque: float) -> tuple[float, bool]: ...
```

`apply()` returns `(clamped_torque, was_clamped)`.
- `was_clamped` is `True` iff `abs(desired_torque) > joint.torque_max`.
- Locked joint: returns `(0.0, False)` regardless of `desired_torque`.

---

## `body/homeostasis/regulator.py` — `Regulator`

```python
class Regulator:
    def __init__(self, safe_stop_threshold: float = 0.2) -> None: ...
    def update(
        self,
        vitals: VitalSigns,
        joint_torques: list[float],
        contact_forces: list[float],
        dt: float,
    ) -> tuple[VitalSigns, bool]: ...  # (updated_vitals, safe_stop_triggered)
```

Stateless between calls; all state lives in `VitalSigns`.

---

## `world/physics.py` — `step_physics`

```python
def step_physics(
    state: np.ndarray,   # [θ, ω]
    torque: float,
    dt: float,
    gravity: float,
    length: float,
    mass: float,
    friction: float,
) -> np.ndarray:          # [θ_new, ω_new]
```

Pure function. Semi-implicit Euler integration of the inverted-pendulum ODE.
Does not clamp θ or validate `length`/`mass` — caller is responsible.

---

## `world/scenarios/base_scenario.py` — `BaseScenario`

```python
class BaseScenario(ABC):
    @property
    @abstractmethod
    def n_joints(self) -> int: ...

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation: ...

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, float, bool, dict]: ...

    def render(self) -> None: ...  # no-op default
```

`step()` returns `(observation, reward, done, info)`.
`info` dict always contains `{"clamped": bool, "safe_stop": bool}`.

---

## `brain_interface/brain_adapter.py` — `BrainAdapter`

```python
class BrainAdapter(ABC):
    @abstractmethod
    def perceive(self, obs: Observation,
                 symbolic_context: dict[str, Any] | None = None) -> None: ...

    @abstractmethod
    def decide(self) -> Action: ...

    @abstractmethod
    def learn_step(self, obs: Observation, action: Action, reward: float,
                   next_obs: Observation, done: bool) -> None: ...
```

`perceive` and `decide` are split so a stateful brain accumulates state in `perceive`
and acts in `decide`. `symbolic_context` is optional for forward compatibility.

---

## `telemetry/episode_logger.py` — `EpisodeLogger`

Context manager. Opens the log file in write mode on `__enter__`; closes on `__exit__`.

JSONL record schema per step:

```json
{
  "episode_id": int,
  "t": int,
  "dt": float,
  "obs": { ...Observation.model_dump()... },
  "action": { ...Action.model_dump()... },
  "reward": float,
  "homeostasis": { ...VitalSigns.model_dump()... },
  "latency_ms": float,
  "flags": {
    "clamped": bool,
    "safe_stop": bool,
    "watchdog_triggered": bool
  }
}
```

---

## `telemetry/loop_profiler.py` — `LoopProfiler`

Tracks five phases per step: `perceive`, `decide`, `step`, `learn`, `log`.

```python
class LoopProfiler:
    PHASES = ("perceive", "decide", "step", "learn", "log")
    def start(self, phase: str) -> None: ...  # raises ValueError for unknown phase
    def end(self, phase: str) -> None: ...
    def last_total_ms(self) -> float: ...      # sum of last duration per phase
    def summary(self) -> dict[str, dict[str, float]]: ...  # {"phase": {"mean", "std"}}
    def reset(self) -> None: ...
```

---

## `telemetry/trajectory_store.py` — `TrajectoryStore`

```python
class TrajectoryStore:
    def add(self, obs: Observation) -> None: ...
    def novelty(self) -> list[float]: ...  # L2 distances between consecutive states
    def reset(self) -> None: ...
```

State vector per step: `joint_positions + joint_velocities + joint_torques + contact_forces`.
`proprioception` and `vital_signs` are excluded to keep the signal focused on kinematics.
