"""Trajectory telemetry: monitor, embedders, and TraceScore."""
from contd.telemetry.trajectory_monitor import (  # noqa: F401
    Embedder,
    TraceScore,
    DEFAULT_QUALITY_WEIGHTS,
    ReasoningTrajectoryMonitor,
    _embed_step,
    _cosine_sparse,
)
