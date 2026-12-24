"""FastAPI layer for the robotica simulation.

Exposes:
  GET  /          — health check
  GET  /health    — health check (Render probe)
  POST /episode   — run a full simulation episode
  GET  /episode/{episode_id}/trajectory — replay a stored trajectory
"""
from __future__ import annotations

import json
import tempfile
import os
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from body.morphology.joint import Joint
from body.morphology.body_config import BodyConfig
from body.sim_config import SimConfig
from world.scenarios.balance_1dof import Balance1DOF
from world.sim_loop import SimLoop, EpisodeSummary
from brain_interface.dummy_brain import DummyBrain
from telemetry.episode_logger import EpisodeLogger
from telemetry.loop_profiler import LoopProfiler
from telemetry.trajectory_store import TrajectoryStore


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="robotica", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    app.state.episodes: dict[int, list[dict]] = {}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class EpisodeRequest(BaseModel):
    seed: int | None = Field(default=42)
    dt: float = Field(default=0.02)
    gravity: float = Field(default=-9.81)
    noise_std: float = Field(default=0.01)
    brain_timeout_ms: float = Field(default=50.0)
    safe_stop_viability: float = Field(default=0.2)
    max_steps: int = Field(default=200)
    brain: str = Field(default="dummy")


class StepRecord(BaseModel):
    t: int
    theta: float
    omega: float
    torque: float
    viability: float
    reward: float


class EpisodeResponse(BaseModel):
    episode_id: int
    total_steps: int
    total_reward: float
    clamp_count: int
    watchdog_count: int
    safe_stop_triggered: bool
    mean_latency_ms: float
    trajectory: list[StepRecord]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_episode_counter = 0


def _next_episode_id() -> int:
    global _episode_counter
    eid = _episode_counter
    _episode_counter += 1
    return eid


def _parse_trajectory_from_jsonl(path: str) -> list[dict[str, Any]]:
    """Read a JSONL file and extract per-step trajectory fields."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            obs = rec.get("obs", {})
            joint_positions = obs.get("joint_positions", [0.0])
            joint_velocities = obs.get("joint_velocities", [0.0])
            joint_torques = obs.get("joint_torques", [0.0])
            vital_signs = obs.get("vital_signs", {})
            viability = vital_signs.get("viability", 1.0) if isinstance(vital_signs, dict) else 1.0
            records.append(
                {
                    "t": rec["t"],
                    "theta": joint_positions[0] if joint_positions else 0.0,
                    "omega": joint_velocities[0] if joint_velocities else 0.0,
                    "torque": joint_torques[0] if joint_torques else 0.0,
                    "viability": viability,
                    "reward": rec.get("reward", 0.0),
                }
            )
    return records


def _run_episode(req: EpisodeRequest) -> tuple[EpisodeSummary, list[dict[str, Any]]]:
    """Build the simulation objects, run one episode, return summary + trajectory."""
    episode_id = _next_episode_id()

    joint = Joint(
        name="pendulum",
        position=0.0,
        velocity=0.0,
        torque=0.0,
        limits=(-3.14159, 3.14159),
        torque_max=5.0,
        friction=0.1,
        inertia=0.1,
    )
    body_config = BodyConfig(joints=[joint], total_mass=1.0, center_of_mass=[0.5])
    sim_config = SimConfig(
        dt=req.dt,
        gravity=req.gravity,
        seed=req.seed,
        brain_timeout_ms=req.brain_timeout_ms,
        noise_std=req.noise_std,
        safe_stop_viability=req.safe_stop_viability,
    )

    scenario = Balance1DOF(body_config=body_config, sim_config=sim_config)
    brain = DummyBrain.from_body_config(
        body_config,
        rng=np.random.default_rng(req.seed) if req.seed is not None else None,
    )
    profiler = LoopProfiler()
    traj_store = TrajectoryStore()

    # Write to a temp file, read back, then delete.
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    )
    tmp_path = tmp.name
    tmp.close()

    try:
        with EpisodeLogger(tmp_path) as logger:
            loop = SimLoop(
                scenario=scenario,
                brain=brain,
                sim_config=sim_config,
                logger=logger,
                profiler=profiler,
                trajectory_store=traj_store,
                max_steps=req.max_steps,
                brain_timeout_ms=req.brain_timeout_ms,
            )
            summary = loop.run_episode(episode_id=episode_id)
        trajectory = _parse_trajectory_from_jsonl(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return summary, trajectory


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

_HEALTH = {"status": "ok", "project": "robotica", "version": "0.1.0"}


@app.get("/")
def root() -> dict:
    return _HEALTH


@app.get("/health")
def health() -> dict:
    return _HEALTH


@app.post("/episode", response_model=EpisodeResponse)
def post_episode(req: EpisodeRequest) -> EpisodeResponse:
    summary, trajectory = _run_episode(req)

    # Store for later retrieval.
    app.state.episodes[summary.episode_id] = trajectory

    return EpisodeResponse(
        episode_id=summary.episode_id,
        total_steps=summary.total_steps,
        total_reward=summary.total_reward,
        clamp_count=summary.clamp_count,
        watchdog_count=summary.watchdog_count,
        safe_stop_triggered=summary.safe_stop_triggered,
        mean_latency_ms=summary.mean_latency_ms,
        trajectory=[StepRecord(**s) for s in trajectory],
    )


@app.get("/episode/{episode_id}/trajectory", response_model=list[StepRecord])
def get_trajectory(episode_id: int) -> list[StepRecord]:
    episodes: dict[int, list[dict]] = app.state.episodes
    if episode_id not in episodes:
        raise HTTPException(status_code=404, detail=f"Episode {episode_id} not found")
    return [StepRecord(**s) for s in episodes[episode_id]]
