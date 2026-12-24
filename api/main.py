"""FastAPI layer for the robotica simulation.

Exposes:
  GET  /          — health check
  GET  /health    — health check (Render probe)
  POST /episode   — run a full simulation episode
  GET  /episode/{episode_id}/trajectory — replay a stored trajectory
  GET  /docs      — Swagger UI (automatic)
"""
from __future__ import annotations

import json
import os
import tempfile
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
from brain_interface.external_stub import ExternalBrainStub
from body.sensors_actuators.observation import Observation, Action
from telemetry.episode_logger import EpisodeLogger
from telemetry.loop_profiler import LoopProfiler
from telemetry.trajectory_store import TrajectoryStore


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="🤖 Robotica API",
    description=(
        "Simulated decoupled body for AI integration. "
        "Connect a DummyBrain (random policy) or an OpenAI LLM to control "
        "a 1-DOF inverted pendulum and observe what the AI learns."
    ),
    version="0.1.0",
)

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    app.state.episodes: dict[int, list[dict]] = {}


# ---------------------------------------------------------------------------
# LLM Brain
# ---------------------------------------------------------------------------

class GeminiBrain(ExternalBrainStub):
    """Controls the pendulum using Google Gemini (free tier).

    Requires GEMINI_API_KEY environment variable.
    Get a free key at https://aistudio.google.com/app/apikey
    Uses the new google-genai SDK (google.genai).
    """

    def __init__(self, model: str = "gemini-2.0-flash") -> None:
        try:
            from google import genai
            from google.genai import types
            self._genai = genai
            self._types = types
        except ImportError as exc:
            raise ImportError(
                "google-genai package required: pip install google-genai"
            ) from exc

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set")

        self._client = genai.Client(api_key=api_key)
        self._model_name = model
        self._system = (
            "You are a motor controller for a 1-DOF inverted pendulum. "
            "Your goal is to keep the pendulum upright (angle θ = 0). "
            "Each turn you receive the current state and must reply with "
            "ONLY a single number between -5.0 and 5.0: the torque to apply. "
            "Positive torque pushes right, negative pushes left. "
            "No explanation, no units — just the number."
        )
        self._history: list[str] = []
        self._last_obs: Observation | None = None

    def perceive(self, obs: Observation, symbolic_context: dict | None = None) -> None:
        self._last_obs = obs

    def decide(self) -> Action:
        obs = self._last_obs
        if obs is None:
            return Action(joint_torques=[0.0])

        msg = (
            f"θ={obs.joint_positions[0]:.4f} rad  "
            f"ω={obs.joint_velocities[0]:.4f} rad/s  "
            f"energy={obs.vital_signs.energy:.2f}  "
            f"viability={obs.vital_signs.viability:.2f}"
        )

        # Build contents: flat list of alternating user/model strings
        contents = self._history + [msg]

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=contents,
                config=self._types.GenerateContentConfig(
                    system_instruction=self._system,
                    max_output_tokens=16,
                    temperature=0.2,
                ),
            )
            reply = response.text.strip()
            self._history.append(msg)
            self._history.append(reply)
        except Exception:
            reply = "0.0"

        import re
        try:
            torque = float(reply)
        except ValueError:
            nums = re.findall(r"-?\d+\.?\d*", reply)
            torque = float(nums[0]) if nums else 0.0

        torque = max(-5.0, min(5.0, torque))
        return Action(joint_torques=[torque])

    def learn_step(
        self,
        obs: Observation,
        action: Action,
        reward: float,
        next_obs: Observation,
        done: bool,
    ) -> None:
        if self._history:
            self._history.append(f"[reward={reward:.4f}]")


class LLMBrain(ExternalBrainStub):
    """Controls the pendulum by asking GPT for a torque value each step.

    The LLM receives the current angle, angular velocity, and homeostatic
    state, and must respond with a single float between -5.0 and 5.0.
    The conversation history grows within an episode so the LLM can see
    how its past decisions affected the system.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        try:
            import openai
            self._openai = openai
        except ImportError as exc:
            raise ImportError("openai package required: pip install openai") from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")

        self._client = self._openai.OpenAI(api_key=api_key)
        self._model = model
        self._system = (
            "You are a motor controller for a 1-DOF inverted pendulum. "
            "Your goal is to keep the pendulum upright (angle θ = 0). "
            "Each turn you receive the current state and must reply with "
            "ONLY a single number between -5.0 and 5.0: the torque to apply. "
            "Positive torque pushes right, negative pushes left. "
            "No explanation, no units — just the number."
        )
        self._history: list[dict[str, str]] = []
        self._last_obs: Observation | None = None

    def perceive(self, obs: Observation, symbolic_context: dict | None = None) -> None:
        self._last_obs = obs

    def decide(self) -> Action:
        obs = self._last_obs
        if obs is None:
            return Action(joint_torques=[0.0])

        user_msg = (
            f"θ={obs.joint_positions[0]:.4f} rad  "
            f"ω={obs.joint_velocities[0]:.4f} rad/s  "
            f"energy={obs.vital_signs.energy:.2f}  "
            f"viability={obs.vital_signs.viability:.2f}"
        )
        self._history.append({"role": "user", "content": user_msg})

        messages = [{"role": "system", "content": self._system}] + self._history

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=16,
                temperature=0.2,
            )
            reply = response.choices[0].message.content.strip()
        except Exception:
            reply = "0.0"

        self._history.append({"role": "assistant", "content": reply})

        # Parse: try direct float, then extract first number, then default 0
        import re
        try:
            torque = float(reply)
        except ValueError:
            nums = re.findall(r"-?\d+\.?\d*", reply)
            torque = float(nums[0]) if nums else 0.0

        # Clamp to safe range regardless of what the LLM returned
        torque = max(-5.0, min(5.0, torque))
        return Action(joint_torques=[torque])

    def learn_step(
        self,
        obs: Observation,
        action: Action,
        reward: float,
        next_obs: Observation,
        done: bool,
    ) -> None:
        # Append reward as a system note — not as a user turn to avoid
        # confusing the alternating user/assistant pattern.
        if self._history:
            last = self._history[-1]
            if last["role"] == "assistant":
                self._history[-1] = {
                    "role": "assistant",
                    "content": last["content"] + f"  [reward={reward:.4f}]",
                }


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class EpisodeRequest(BaseModel):
    seed: int | None = Field(default=42, description="RNG seed for determinism. None = random.")
    dt: float = Field(default=0.02, description="Simulation timestep in seconds.")
    gravity: float = Field(default=-9.81, description="Gravitational acceleration (m/s²).")
    noise_std: float = Field(default=0.01, description="Gaussian sensor noise std deviation.")
    brain_timeout_ms: float = Field(default=10000.0, description="Watchdog timeout per step (ms). Use 10000+ for LLM, 50 for dummy.")
    safe_stop_viability: float = Field(default=0.2, description="Viability threshold for safe-stop.")
    max_steps: int = Field(default=200, description="Maximum steps per episode.")
    brain: str = Field(
        default="dummy",
        description="Brain type: 'dummy' (random policy), 'openai' (GPT), or 'gemini' (Gemini free tier).",
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI model to use when brain='openai'.",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description=(
            "Gemini model (free tier). Options: "
            "'gemini-4-hydrogen' (most capable), "
            "'gemini-3.8-flash' (~5 RPM free), "
            "'gemini-3.5-flash-lite' (~15 RPM free, default), "
            "'gemini-3.1-flash-lite' (~15 RPM free)."
        ),
    )


class StepRecord(BaseModel):
    t: int
    theta: float
    omega: float
    torque: float
    viability: float
    reward: float


class EpisodeResponse(BaseModel):
    episode_id: int
    brain_used: str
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
            viability = (
                vital_signs.get("viability", 1.0)
                if isinstance(vital_signs, dict)
                else 1.0
            )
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


def _build_brain(req: EpisodeRequest, body_config: BodyConfig):
    if req.brain == "openai":
        return LLMBrain(model=req.openai_model)
    if req.brain == "gemini":
        return GeminiBrain(model=req.gemini_model)
    return DummyBrain.from_body_config(
        body_config,
        rng=np.random.default_rng(req.seed) if req.seed is not None else None,
    )


def _run_episode(req: EpisodeRequest) -> tuple[EpisodeSummary, list[dict[str, Any]], str]:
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
    brain = _build_brain(req, body_config)
    brain_label = req.brain if req.brain in ("openai", "gemini") else "dummy"

    profiler = LoopProfiler()
    traj_store = TrajectoryStore()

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

    return summary, trajectory, brain_label


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

_HEALTH = {"status": "ok", "project": "robotica", "version": "0.1.0"}


@app.get("/", tags=["health"])
def root() -> dict:
    return _HEALTH


@app.get("/health", tags=["health"])
def health() -> dict:
    return _HEALTH


@app.post("/episode", response_model=EpisodeResponse, tags=["simulation"])
def post_episode(req: EpisodeRequest) -> EpisodeResponse:
    """Run one simulation episode.

    - **brain=dummy** — random torque policy (fast, deterministic with seed)
    - **brain=openai** — GPT controls the pendulum step by step (requires OPENAI_API_KEY)
    - **brain=gemini** — Gemini controls the pendulum step by step (requires GEMINI_API_KEY, free tier available)
    """
    try:
        summary, trajectory, brain_label = _run_episode(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    app.state.episodes[summary.episode_id] = trajectory

    return EpisodeResponse(
        episode_id=summary.episode_id,
        brain_used=brain_label,
        total_steps=summary.total_steps,
        total_reward=summary.total_reward,
        clamp_count=summary.clamp_count,
        watchdog_count=summary.watchdog_count,
        safe_stop_triggered=summary.safe_stop_triggered,
        mean_latency_ms=summary.mean_latency_ms,
        trajectory=[StepRecord(**s) for s in trajectory],
    )


@app.get("/episode/{episode_id}/trajectory", response_model=list[StepRecord], tags=["simulation"])
def get_trajectory(episode_id: int) -> list[StepRecord]:
    """Retrieve the trajectory of a previously run episode."""
    episodes: dict[int, list[dict]] = app.state.episodes
    if episode_id not in episodes:
        raise HTTPException(status_code=404, detail=f"Episode {episode_id} not found")
    return [StepRecord(**s) for s in episodes[episode_id]]
