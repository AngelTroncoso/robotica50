# Architecture: Simulated Decoupled Body for AI Integration

## Overview

The system is a pure-Python, NumPy-physics simulation skeleton that exposes a stable `BrainAdapter`
contract so any AI backend can be swapped in without touching the sensing or physics layers.

## Five-Layer DAG

```
body/  ←  world/  ←  sim_loop
 ↑              ↑
brain_interface/ telemetry/
```

Dependency rules (strict DAG — no cycles):

1. **`body/`** — lowest layer. Defines all shared data types (`SimConfig`, `Joint`, `BodyConfig`,
   `Observation`, `Action`, `VitalSigns`, `Sensor`, `Actuator`, `Regulator`).
   Imports only: Python stdlib, `pydantic`, `numpy`.

2. **`world/`** — physics and scenario layer. Implements `step_physics`, `BaseScenario`,
   `Balance1DOF`, `Perturbations`, `SimLoop`, and `EpisodeSummary`.
   Imports only: `body/`, stdlib, `numpy`.

3. **`brain_interface/`** — AI adapter layer. Defines `BrainAdapter` ABC, `DummyBrain`,
   and `ExternalBrainStub`.
   Imports only: `body/` types, stdlib.

4. **`telemetry/`** — logging and metrics layer. Contains `EpisodeLogger`, `LoopProfiler`,
   and `TrajectoryStore`.
   Imports only: `body/` types, stdlib, `numpy`.

5. **`sim_loop` (`world/sim_loop.py`)** — orchestrator. The only module permitted to import
   from all four subsystems simultaneously.

## Design Principles

### Embodiment and Morphology (Lungarella et al., Eaton)
The `body/morphology/` package defines degrees of freedom (DOF), joint limits, inertia, friction,
and mass. These parameters shape the action/perception space. Constraints (`lock_joint`,
`set_gravity`) allow runtime reconfiguration without touching physics or brain code.

### Enaction and Autoregulation (Vernon & Furlong, Froese)
`body/homeostasis/` runs a synchronous viability cycle. `Regulator.update()` maintains energy,
temperature, mechanical stress, and structural integrity as internal state. When `viability` falls
below the configured threshold, a `safe_stop` signal terminates the episode, embodying the idea
that survival constraints condition the relevance of external stimuli.

### Subsymbolic–Symbolic Bridge (Nilsson, Steels)
Every `Observation` carries both a continuous sensor vector (`joint_positions`, `joint_velocities`,
`joint_torques`, `contact_forces`) and an optional `symbolic_context: dict[str, Any]` field.
This allows the brain to attach structured summaries or memory tokens to any observation without
coupling the body layer to any specific AI backend.

### Curiosity and Transferability (Schmidhuber, Eaton)
`telemetry/trajectory_store.py` records per-step state vectors. `TrajectoryStore.novelty()`
computes step-wise L2 distance in state space — a simple intrinsic signal for curiosity-driven
exploration. The `BrainAdapter` interface (`perceive`, `decide`, `learn_step`) is backend-agnostic:
LLM, RL policy, or hybrid system plugs in by subclassing `ExternalBrainStub` without modifying
`body/` or `world/`.

## Import Boundary Rules

| Module | May import from |
|---|---|
| `body/*` | stdlib, `pydantic`, `numpy` |
| `world/*` | `body/*`, stdlib, `numpy` |
| `brain_interface/*` | `body/*`, stdlib |
| `telemetry/*` | `body/*`, stdlib, `numpy` |
| `world/sim_loop.py` | all of the above |

Violations of these rules create hidden coupling that would prevent swapping physics engines
or AI backends without cascading changes.
