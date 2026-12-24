"""Per-phase loop profiler for the simulation loop."""
from __future__ import annotations
import time
from collections import defaultdict
import statistics

PHASES = ("perceive", "decide", "step", "learn", "log")


class LoopProfiler:
    """Tracks wall-clock duration of named phases within a simulation step."""

    def __init__(self) -> None:
        self._start_times: dict[str, float] = {}
        self._durations: dict[str, list[float]] = defaultdict(list)

    def start(self, phase: str) -> None:
        """Mark the start of a phase."""
        if phase not in PHASES:
            raise ValueError(f"Unknown phase {phase!r}. Must be one of {PHASES}.")
        self._start_times[phase] = time.perf_counter()

    def end(self, phase: str) -> None:
        """Mark the end of a phase and record its duration in milliseconds."""
        if phase not in PHASES:
            raise ValueError(f"Unknown phase {phase!r}. Must be one of {PHASES}.")
        elapsed_ms = (time.perf_counter() - self._start_times[phase]) * 1000.0
        self._durations[phase].append(elapsed_ms)

    def last_total_ms(self) -> float:
        """Sum the last recorded duration of each phase."""
        total = 0.0
        for phase in PHASES:
            durations = self._durations.get(phase, [])
            if durations:
                total += durations[-1]
        return total

    def summary(self) -> dict[str, dict[str, float]]:
        """Return {phase: {mean: float, std: float}} for all phases with data."""
        result: dict[str, dict[str, float]] = {}
        for phase in PHASES:
            durations = self._durations.get(phase, [])
            if durations:
                mean = statistics.mean(durations)
                std = statistics.stdev(durations) if len(durations) > 1 else 0.0
                result[phase] = {"mean": mean, "std": std}
            else:
                result[phase] = {"mean": 0.0, "std": 0.0}
        return result

    def reset(self) -> None:
        """Clear all recorded durations and start times."""
        self._start_times.clear()
        self._durations.clear()
