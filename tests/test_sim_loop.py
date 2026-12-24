"""Tests for SimLoop: determinism and watchdog behaviour."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from body.morphology.joint import Joint
from body.morphology.body_config import BodyConfig
from body.sensors_actuators.observation import Action, Observation
from body.sim_config import SimConfig
from brain_interface.brain_adapter import BrainAdapter
from brain_interface.dummy_brain import DummyBrain
from telemetry.episode_logger import EpisodeLogger
from telemetry.loop_profiler import LoopProfiler
from telemetry.trajectory_store import TrajectoryStore
from world.scenarios.balance_1dof import Balance1DOF
from world.sim_loop import EpisodeSummary, SimLoop


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_joint() -> Joint:
    return Joint(
        name="joint0",
        position=0.0,
        velocity=0.0,
        torque=0.0,
        limits=(-3.14, 3.14),
        torque_max=10.0,
        friction=0.1,
        inertia=1.0,
    )


def _make_body_config() -> BodyConfig:
    return BodyConfig(
        joints=[_make_joint()],
        total_mass=1.0,
        center_of_mass=[0.5, 0.0, 0.0],
    )


def _build_sim(
    log_path: str | Path,
    seed: int = 42,
    brain_timeout_ms: float = 100.0,
    max_steps: int = 50,
) -> tuple[SimLoop, EpisodeLogger]:
    """Create a fully independent set of objects for one sim run."""
    body_config = _make_body_config()
    sim_config = SimConfig(dt=0.02, seed=seed)
    scenario = Balance1DOF(body_config=body_config, sim_config=sim_config)
    brain = DummyBrain.from_body_config(body_config, rng=np.random.default_rng(seed))
    logger = EpisodeLogger(path=log_path)
    profiler = LoopProfiler()
    store = TrajectoryStore()
    sim_loop = SimLoop(
        scenario=scenario,
        brain=brain,
        sim_config=sim_config,
        logger=logger,
        profiler=profiler,
        trajectory_store=store,
        max_steps=max_steps,
        brain_timeout_ms=brain_timeout_ms,
    )
    return sim_loop, logger


def _records_equal_ignoring_timing(a: dict, b: dict) -> bool:
    """Compare two JSONL records for equality, ignoring latency_ms."""
    skip = {"latency_ms"}
    keys = set(a.keys()) | set(b.keys())
    for key in keys:
        if key in skip:
            continue
        if a.get(key) != b.get(key):
            return False
    return True


def _read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# (a) Episode determinism
# ---------------------------------------------------------------------------

def test_episode_determinism() -> None:
    """Two independent runs with seed=42 must produce identical scalar summaries
    and identical log records (excluding latency_ms)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log1 = Path(tmpdir) / "ep1.jsonl"
        log2 = Path(tmpdir) / "ep2.jsonl"

        sim1, logger1 = _build_sim(log1, seed=42)
        summary1 = sim1.run_episode(0)
        logger1.close()

        sim2, logger2 = _build_sim(log2, seed=42)
        summary2 = sim2.run_episode(0)
        logger2.close()

        # Read records while the temp directory still exists
        records1 = _read_jsonl(log1)
        records2 = _read_jsonl(log2)

    # Compare deterministic scalar fields
    assert summary1.episode_id == summary2.episode_id
    assert summary1.total_steps == summary2.total_steps
    assert summary1.total_reward == pytest.approx(summary2.total_reward)
    assert summary1.clamp_count == summary2.clamp_count
    assert summary1.safe_stop_triggered == summary2.safe_stop_triggered
    assert summary1.watchdog_count == summary2.watchdog_count

    # Compare JSONL records
    assert len(records1) == len(records2), (
        f"Different record counts: {len(records1)} vs {len(records2)}"
    )
    for i, (r1, r2) in enumerate(zip(records1, records2)):
        assert _records_equal_ignoring_timing(r1, r2), (
            f"Records at step {i} differ:\n  run1: {r1}\n  run2: {r2}"
        )


# ---------------------------------------------------------------------------
# SlowBrain for watchdog test
# ---------------------------------------------------------------------------

class SlowBrain(BrainAdapter):
    """Brain whose decide() sleeps 0.2 s — always triggers a 50 ms watchdog."""

    def __init__(self) -> None:
        self._last_obs: Observation | None = None

    def perceive(self, obs: Observation, symbolic_context=None) -> None:
        self._last_obs = obs

    def decide(self) -> Action:
        time.sleep(0.2)
        return Action(joint_torques=[0.0])

    def learn_step(self, obs, action, reward, next_obs, done) -> None:
        pass


# ---------------------------------------------------------------------------
# (b) Watchdog triggers
# ---------------------------------------------------------------------------

def test_watchdog_triggers() -> None:
    """SlowBrain (200 ms) with brain_timeout_ms=50 and max_steps=1 must log watchdog_triggered=True."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "watchdog.jsonl"

        body_config = _make_body_config()
        sim_config = SimConfig(dt=0.02, seed=0)
        scenario = Balance1DOF(body_config=body_config, sim_config=sim_config)
        brain = SlowBrain()
        logger = EpisodeLogger(path=log_path)
        profiler = LoopProfiler()
        store = TrajectoryStore()

        sim_loop = SimLoop(
            scenario=scenario,
            brain=brain,
            sim_config=sim_config,
            logger=logger,
            profiler=profiler,
            trajectory_store=store,
            max_steps=1,
            brain_timeout_ms=50,
        )

        sim_loop.run_episode(0)
        logger.close()

        records = _read_jsonl(log_path)

    assert len(records) == 1, f"Expected 1 record, got {len(records)}"
    assert records[0]["flags"]["watchdog_triggered"] is True, (
        f"Expected watchdog_triggered=True, got {records[0]['flags']}"
    )
