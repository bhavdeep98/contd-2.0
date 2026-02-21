"""
TrajectoryGuard: per-step middleware for the contd runtime.

Attach one instance to a workflow runner.  After each reasoning step is
produced, call guard.after_step(ctx, step_text).  The guard:

  1. Updates the trajectory monitor with the new step text
  2. Computes a TraceScore (LAM/DET + LT signals)
  3. Emits a TraceScored event to the journal
  4. If the combined stall condition fires, emits StallDetected + invokes
     the on_stall callback (typically BranchExecutor.handle_stall)
  5. Otherwise returns COMMIT_AND_CONTINUE

Return values:
  COMMIT_AND_CONTINUE — caller should commit the step and proceed normally
  STALL_HANDLED       — stall callback ran; caller should use its result
                        (e.g., a BranchResult) to decide how to continue

The guard is intentionally model-agnostic and has no direct dependency on
any LLM client.  Wire it to whatever inference loop contd uses.

Minimal WorkflowContext contract:
  ctx.step_id          — current 1-indexed step number (int)
  ctx.last_checkpoint_id — most recent durable checkpoint step (int)
  ctx.restore_checkpoint(step_id) — roll back workflow state

You can use a plain SimpleNamespace or dict-like object for unit tests
(see tests/test_branch_executor.py for examples).
"""

import logging
from dataclasses import asdict
from typing import Any, Callable, List, Optional

from contd.events.reasoning_events import StallDetected, TraceScored
from contd.telemetry.trajectory_monitor import ReasoningTrajectoryMonitor, TraceScore

logger = logging.getLogger(__name__)

COMMIT_AND_CONTINUE = "COMMIT_AND_CONTINUE"
STALL_HANDLED = "STALL_HANDLED"


class TrajectoryGuard:
    """
    Middleware that drives stall detection → branching at each step boundary.

    Args:
        lam_threshold:   laminarity above which a stall is flagged.
                         Raise to reduce false positives on exploratory chains.
        slope_threshold: minimum stall_slope (rate of worsening) required to
                         fire alongside lam_threshold.  Set to 0.0 to fire
                         on any sustained laminar regime regardless of slope.
        stall_monitor:   pre-built ReasoningTrajectoryMonitor to use.
                         If None, a fresh one is created with defaults.
        on_stall:        callback invoked when a stall is detected.
                         Signature: (ctx, score: TraceScore, journal) -> str
                         Should return STALL_HANDLED or COMMIT_AND_CONTINUE.
                         If None, the guard logs the stall and continues.
    """

    def __init__(
        self,
        lam_threshold: float = 0.6,
        slope_threshold: float = 0.0,
        stall_monitor: Optional[ReasoningTrajectoryMonitor] = None,
        on_stall: Optional[Callable] = None,
        journal: Optional[List[Any]] = None,
    ):
        self.lam_threshold = lam_threshold
        self.slope_threshold = slope_threshold
        self.monitor = stall_monitor if stall_monitor is not None else ReasoningTrajectoryMonitor()
        self._on_stall = on_stall
        # Allow sharing a journal list with BranchExecutor so both sources of
        # events are visible in one place (dashboards, postmortems, tuning).
        self.journal: List[Any] = journal if journal is not None else []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def after_step(self, ctx: Any, step_text: str) -> str:
        """
        Process one reasoning step.  Call this after each model output.

        Args:
            ctx:       workflow context object with .step_id and
                       .last_checkpoint_id attributes.
            step_text: the text of the reasoning step just produced.

        Returns:
            COMMIT_AND_CONTINUE or STALL_HANDLED.
        """
        metrics = self.monitor.add_step(step_text)
        score = self.monitor.score()

        scored_event = TraceScored(
            step_id=ctx.step_id,
            stall_score=metrics["stall_score"],
            laminarity=score.laminarity,
            determinism=score.determinism,
            net_change=score.net_change,
            cumulative_change=score.cumulative_change,
            aligned_change=score.aligned_change,
            quality=score.quality,
        )
        self.journal.append(scored_event)

        is_stalling = (
            score.laminarity > self.lam_threshold
            and score.stall_slope >= self.slope_threshold
        )

        if is_stalling:
            stall_event = StallDetected(
                step_id=ctx.step_id,
                stall_score=metrics["stall_score"],
                laminarity=score.laminarity,
                determinism=score.determinism,
                rewind_index=score.rewind_index,
                score_snapshot=asdict(score),
            )
            self.journal.append(stall_event)

            logger.warning(
                "Stall at step %d: LAM=%.3f slope=%.3f DET=%.3f quality=%.3f rewind→%s",
                ctx.step_id,
                score.laminarity,
                score.stall_slope,
                score.determinism,
                score.quality,
                score.rewind_index,
            )

            if self._on_stall is not None:
                return self._on_stall(ctx, score, self.journal)

        return COMMIT_AND_CONTINUE

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def stall_events(self) -> List[StallDetected]:
        """Return all StallDetected events from the journal."""
        return [e for e in self.journal if isinstance(e, StallDetected)]

    def latest_score(self) -> Optional[TraceScore]:
        """Return the most recently computed TraceScore, or None."""
        return self.monitor.score() if self.monitor._step_texts else None
