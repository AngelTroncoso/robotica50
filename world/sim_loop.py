"""SimLoop: orchestrates scenario, brain, telemetry, and profiling for one episode."""
from __future__ import annotations
import time
import threading
from dataclasses import dataclass
from body.sim_config import SimConfig
from body.sensors_actuators.observation import Action
from brain_interface.brain_adapter import BrainAdapter
from telemetry.episode_logger import EpisodeLogger
from telemetry.loop_profiler import LoopProfiler
from telemetry.trajectory_store import TrajectoryStore
# Import BaseScenario for type hint only
from world.scenarios.base_scenario import BaseScenario


@dataclass
class EpisodeSummary:
    """Summary statistics for a completed episode."""
    episode_id: int
    total_steps: int
    total_reward: float
    clamp_count: int
    safe_stop_triggered: bool
    mean_latency_ms: float
    watchdog_count: int


def _timed_decide(brain: BrainAdapter, timeout_ms: float, n_joints: int) -> tuple[Action, bool]:
    """Run brain.decide() in a daemon thread with a timeout.

    Returns (action, watchdog_triggered). If the thread does not finish within
    timeout_ms, returns a zero-torque action with watchdog_triggered=True.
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


class SimLoop:
    """Orchestrates a full episode: reset, step loop, logging, profiling, rate-limiting."""

    def __init__(
        self,
        scenario: BaseScenario,
        brain: BrainAdapter,
        sim_config: SimConfig,
        logger: EpisodeLogger,
        profiler: LoopProfiler,
        trajectory_store: TrajectoryStore,
        max_steps: int = 500,
        brain_timeout_ms: float = 100.0,
    ) -> None:
        """All arguments are required."""
        self._scenario = scenario
        self._brain = brain
        self._sim_config = sim_config
        self._logger = logger
        self._profiler = profiler
        self._trajectory_store = trajectory_store
        self._max_steps = max_steps
        self._brain_timeout_ms = brain_timeout_ms

    def run_episode(self, episode_id: int = 0) -> EpisodeSummary:
        """Run one full episode and return its summary."""
        # 1. Reset profiler and trajectory store
        self._profiler.reset()
        self._trajectory_store.reset()

        # 2. Reset scenario
        obs = self._scenario.reset(seed=self._sim_config.seed)

        dt = self._sim_config.dt
        total_reward = 0.0
        clamp_count = 0
        safe_stop_triggered = False
        watchdog_count = 0
        step_num = 0

        for step_num in range(self._max_steps):
            step_start = time.perf_counter()

            # 3a. Perceive
            self._profiler.start("perceive")
            self._brain.perceive(obs)
            self._profiler.end("perceive")

            # 3b. Decide (with watchdog)
            self._profiler.start("decide")
            action, watchdog_triggered = _timed_decide(
                self._brain, self._brain_timeout_ms, self._scenario.n_joints
            )
            self._profiler.end("decide")
            if watchdog_triggered:
                watchdog_count += 1

            # 3c. Step
            self._profiler.start("step")
            next_obs, reward, done, info = self._scenario.step(action)
            self._profiler.end("step")

            total_reward += reward
            if info.get("clamped", False):
                clamp_count += 1
            if info.get("safe_stop", False):
                safe_stop_triggered = True

            # Trajectory store — Observation.contact_forces is list[float]
            self._trajectory_store.add(
                joint_positions=list(next_obs.joint_positions),
                joint_velocities=list(next_obs.joint_velocities),
                joint_torques=list(next_obs.joint_torques),
                contact_forces=list(next_obs.contact_forces),
            )

            # 3d. Learn
            self._profiler.start("learn")
            self._brain.learn_step(obs, action, reward, next_obs, done)
            self._profiler.end("learn")

            # 3e. Log
            self._profiler.start("log")
            latency_ms = self._profiler.last_total_ms()
            # Observation.vital_signs is VitalSigns; pass the model directly
            homeostasis_snapshot = next_obs.vital_signs
            self._logger.log(
                episode_id=episode_id,
                t=step_num,
                dt=dt,
                obs=next_obs,
                action=action,
                reward=reward,
                homeostasis=homeostasis_snapshot,
                latency_ms=latency_ms,
                flags={
                    "clamped": info.get("clamped", False),
                    "safe_stop": info.get("safe_stop", False),
                    "watchdog_triggered": watchdog_triggered,
                },
            )
            self._profiler.end("log")

            obs = next_obs

            # 4. Rate-limit — skip if brain is slower than dt (e.g. LLM)
            elapsed = time.perf_counter() - step_start
            sleep_s = dt - elapsed
            if sleep_s > 0 and elapsed < dt:
                time.sleep(sleep_s)

            if done:
                break

        # 5. Compute mean latency across all phases
        summary_data = self._profiler.summary()
        mean_latency = sum(v.get("mean", 0.0) for v in summary_data.values())

        return EpisodeSummary(
            episode_id=episode_id,
            total_steps=step_num + 1,
            total_reward=total_reward,
            clamp_count=clamp_count,
            safe_stop_triggered=safe_stop_triggered,
            mean_latency_ms=mean_latency,
            watchdog_count=watchdog_count,
        )
