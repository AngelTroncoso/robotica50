"""Validation experiment: run 3 episodes of Balance1DOF with DummyBrain.

Usage:
    python experiments/validate_balance.py
"""
from __future__ import annotations

import numpy as np

from body.morphology.joint import Joint
from body.morphology.body_config import BodyConfig
from body.sensors_actuators.observation import Action
from body.sim_config import SimConfig
from brain_interface.dummy_brain import DummyBrain
from telemetry.episode_logger import EpisodeLogger
from telemetry.loop_profiler import LoopProfiler
from telemetry.trajectory_store import TrajectoryStore
from world.scenarios.balance_1dof import Balance1DOF
from world.sim_loop import EpisodeSummary, SimLoop

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LOG_PATH = r"c:\Users\angel\OneDrive\Escritorio\robotica\logs\validate_balance.jsonl"
N_EPISODES = 3
SEED = 42
MAX_STEPS = 200


def _make_body_config() -> BodyConfig:
    joint = Joint(
        name="joint0",
        position=0.0,
        velocity=0.0,
        torque=0.0,
        limits=(-3.14, 3.14),
        torque_max=10.0,
        friction=0.1,
        inertia=1.0,
    )
    return BodyConfig(
        joints=[joint],
        total_mass=1.0,
        center_of_mass=[0.5, 0.0, 0.0],
    )


def main() -> None:
    sim_config = SimConfig(dt=0.02, seed=SEED)
    body_config = _make_body_config()

    brain = DummyBrain.from_body_config(body_config, rng=np.random.default_rng(SEED))

    scenario = Balance1DOF(body_config=body_config, sim_config=sim_config)
    profiler = LoopProfiler()
    store = TrajectoryStore()

    summaries: list[EpisodeSummary] = []

    with EpisodeLogger(path=LOG_PATH) as logger:
        sim_loop = SimLoop(
            scenario=scenario,
            brain=brain,
            sim_config=sim_config,
            logger=logger,
            profiler=profiler,
            trajectory_store=store,
            max_steps=MAX_STEPS,
            brain_timeout_ms=100.0,
        )

        for ep_id in range(N_EPISODES):
            summary = sim_loop.run_episode(ep_id)
            summaries.append(summary)
            print(
                f"Episode {summary.episode_id}: "
                f"steps={summary.total_steps}, "
                f"total_reward={summary.total_reward:.4f}, "
                f"mean_latency_ms={summary.mean_latency_ms:.3f}"
            )

    # Aggregate stats
    total_steps = sum(s.total_steps for s in summaries)
    mean_reward = sum(s.total_reward for s in summaries) / len(summaries)

    print(f"\nAggregate: total_steps={total_steps}, mean_total_reward={mean_reward:.4f}")
    print(f"Log written to: {LOG_PATH}")


if __name__ == "__main__":
    main()
