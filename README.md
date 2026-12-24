# Robotica — Simulated Decoupled Body for AI Integration

A pure-Python simulation skeleton that provides an embodied physical body (joints, sensors,
actuators, homeostasis) and exposes a backend-agnostic `BrainAdapter` interface. Any AI system —
reinforcement-learning policy, LLM, neural controller, or hybrid — plugs in by implementing three
methods, without touching the physics or sensing layers. The initial scenario is a 1-DOF inverted
pendulum with configurable noise, joint locking, perturbations, and viability-based safe-stop.

## Quick Start

```bash
# 1. Install (editable, with dev dependencies)
pip install -e ".[dev]"

# 2. Run the validation experiment (3 episodes, prints summaries, writes JSONL log)
python experiments/validate_balance.py
```

The experiment writes step-by-step telemetry to `logs/validate_balance.jsonl`.

## How to Plug In a Real AI

Subclass `ExternalBrainStub` from `brain_interface.external_stub`, implement the three methods,
and pass your instance to `SimLoop`:

```python
from brain_interface.external_stub import ExternalBrainStub
from brain_interface.brain_adapter import BrainAdapter
from body.sensors_actuators.observation import Observation, Action
from typing import Any

class MyBrain(ExternalBrainStub):
    def perceive(self, obs: Observation,
                 symbolic_context: dict[str, Any] | None = None) -> None:
        # Store obs; update your model's internal state.
        self._last_obs = obs

    def decide(self) -> Action:
        # Run inference; return action sized to the body's DOF.
        torque = self._model.forward(self._last_obs)
        return Action(joint_torques=[torque])

    def learn_step(self, obs: Observation, action: Action, reward: float,
                   next_obs: Observation, done: bool) -> None:
        # Add to replay buffer or run a gradient step.
        pass

# Then wire it into SimLoop exactly like DummyBrain:
from world.sim_loop import SimLoop
sim_loop = SimLoop(scenario, MyBrain(), sim_config, logger, profiler, trajectory_store)
summary = sim_loop.run_episode(episode_id=0)
```

No changes to `body/` or `world/` are needed.

## Run Tests

```bash
python -m pytest tests/ -v
```

## Dependencies and Python Version

- Python 3.11 or newer
- `pydantic >= 2.0`
- `numpy >= 1.24`
- Dev extras: `pytest >= 7.0`, `pytest-cov`
