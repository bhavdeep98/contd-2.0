"""
contd.telemetry.trajectory_monitor
===================================
Re-exports the trajectory monitor and all related types from the root module.

This is the intended stable import path as the codebase migrates to the
contd package layout.  The root trajectory_monitor.py remains the source
of truth for now; imports here simply surface it under the contd namespace.

Usage:
    from contd.telemetry.trajectory_monitor import (
        ReasoningTrajectoryMonitor,
        TraceScore,
        Embedder,
        DEFAULT_QUALITY_WEIGHTS,
    )
"""

# Re-export everything the rest of the contd package needs.
# Since the project is run from the repo root, trajectory_monitor resolves
# to the root-level trajectory_monitor.py via sys.path.
from trajectory_monitor import (  # noqa: F401
    Embedder,
    TraceScore,
    DEFAULT_QUALITY_WEIGHTS,
    ReasoningTrajectoryMonitor,
    _embed_step,
    _cosine_sparse,
    _subtract_sparse,
    _norm_sparse,
    _cosine_vectors,
    _tokenize,
)
