from pydantic import BaseModel


class SimConfig(BaseModel):
    dt: float = 0.02
    gravity: float = -9.81
    seed: int | None = None
    brain_timeout_ms: float = 50.0
    noise_std: float = 0.01
    safe_stop_viability: float = 0.2
