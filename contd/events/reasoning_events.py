"""
Typed journal event schemas for the reasoning trajectory control loop.

Every event produced by TrajectoryGuard or BranchExecutor is one of these
dataclasses.  They are:
  - serializable (via dataclasses.asdict)
  - replayable (each carries enough context to reconstruct the decision)
  - aggregatable (event_type field enables log-level analytics)

Persist these in contd's existing event journal so that:
  - postmortems work "for free" from stored events
  - dashboards can answer "which workflows stall most?"
  - offline tuning of thresholds uses real data
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Step-level scoring
# ---------------------------------------------------------------------------

@dataclass
class TraceScored:
    """
    Emitted after every reasoning step with the current trajectory quality.

    Persisting this for every step gives a full picture of trajectory
    dynamics without requiring the raw embedding vectors.
    """
    step_id: int
    stall_score: float        # rolling-window similarity to recent past
    laminarity: float         # LAM: fraction of consecutive pairs above threshold
    determinism: float        # DET: mean pairwise similarity (loop indicator)
    net_change: float         # ||h_N - h_1|| / sqrt(2): directed displacement
    cumulative_change: float  # avg per-step displacement (wandering proxy)
    aligned_change: float     # avg cos(Δh_i, direction): directional consistency
    quality: float            # weighted combination for branch comparison
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="TraceScored", init=False)


# ---------------------------------------------------------------------------
# Stall detection
# ---------------------------------------------------------------------------

@dataclass
class StallDetected:
    """
    Emitted when TrajectoryGuard determines the chain is in a laminar regime.

    This event triggers the stall-handling policy (rewind + fork).
    The score_snapshot field contains all TraceScore fields so the event
    is self-contained for replay.
    """
    step_id: int
    stall_score: float
    laminarity: float
    determinism: float
    rewind_index: Optional[int]        # suggested step to roll back to
    score_snapshot: Dict[str, Any]     # full TraceScore as a dict
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="StallDetected", init=False)


@dataclass
class RewindRequested:
    """
    Emitted when a workflow decides to restore a prior checkpoint.

    reason: human-readable string explaining the trigger
            (e.g. "stall", "user_intervention", "policy_override")
    """
    rewind_to: int              # 1-indexed step to restore
    reason: str
    score_snapshot: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="RewindRequested", init=False)


# ---------------------------------------------------------------------------
# Branch lifecycle
# ---------------------------------------------------------------------------

@dataclass
class BranchCreated:
    """
    Emitted when BranchExecutor forks a new reasoning branch.

    Logging prompt_patch + sampling_patch here ensures deterministic
    replay: given the same checkpoint text you can reconstruct exactly
    what each branch was asked to do.
    """
    branch_id: str
    spec_name: str
    prompt_patch: str
    sampling_patch: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="BranchCreated", init=False)


@dataclass
class BranchProbed:
    """
    Emitted after each branch is run for its probe budget.

    Contains the TraceScore fields computed over the probe window.
    The quality field is the primary basis for branch selection.
    """
    branch_id: str
    probe_budget: int          # number of reasoning steps generated
    laminarity: float
    determinism: float
    net_change: float
    cumulative_change: float
    aligned_change: float
    quality: float
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="BranchProbed", init=False)


@dataclass
class BranchSelected:
    """
    Emitted when BranchExecutor picks the winning branch for continuation.

    quality: the TraceScore.quality of the selected branch at probe time.
    """
    branch_id: str
    quality: float
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="BranchSelected", init=False)


@dataclass
class BranchKilled:
    """
    Emitted for each branch that is terminated after losing the probe comparison.

    reason: short description (e.g. "lower quality after probe", "hard kill: looping")
    quality: its TraceScore.quality at the time of killing.
    """
    branch_id: str
    reason: str
    quality: float
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="BranchKilled", init=False)


@dataclass
class BranchCompleted:
    """
    Emitted when the selected branch finishes to a final answer.

    final_answer_hash: first 12 chars of SHA-256 of the answer text,
    allowing deduplication and aggregation without storing raw answers.
    total_tokens: approximate token count (word count proxy if exact
    token count is unavailable).
    """
    branch_id: str
    final_answer_hash: str
    quality: float
    total_tokens: int
    timestamp: float = field(default_factory=time.time)
    event_type: str = field(default="BranchCompleted", init=False)
