"""JSONL episode logger. Per-record flush() is NOT called; file is flushed and
closed only by close()/exit(). For the validation experiment, losing unflushed
data on abnormal termination is acceptable."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


class EpisodeLogger:
    """Writes one JSONL line per simulation step to a log file.

    Per-record flush() is NOT called; file is flushed and closed only by
    close()/exit(). For the validation experiment, losing unflushed data on
    abnormal termination is acceptable.
    """

    def __init__(self, path: str | Path) -> None:
        """Open the log file for writing (overwrites on each run)."""
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", encoding="utf-8")

    def log(
        self,
        *,
        episode_id: int,
        t: int,
        dt: float,
        obs: Any,
        action: Any,
        reward: float,
        homeostasis: Any,
        latency_ms: float,
        flags: dict[str, Any],
    ) -> None:
        """Append one JSONL record. The flags dict must include nested keys clamped, safe_stop, watchdog_triggered."""
        def _serialize(v: Any) -> Any:
            if hasattr(v, "model_dump"):
                return v.model_dump()
            if hasattr(v, "__dict__"):
                return v.__dict__
            return v

        record = {
            "episode_id": episode_id,
            "t": t,
            "dt": dt,
            "obs": _serialize(obs),
            "action": _serialize(action),
            "reward": reward,
            "homeostasis": _serialize(homeostasis),
            "latency_ms": latency_ms,
            "flags": flags,
        }
        self._file.write(json.dumps(record) + "\n")

    def close(self) -> None:
        """Flush and close the log file."""
        self._file.flush()
        self._file.close()

    def __enter__(self) -> "EpisodeLogger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
