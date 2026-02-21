"""
BranchExecutor: fork → probe → select → kill → continue.

This implements the "durable search" control loop described in the PR-2
blueprint.  When TrajectoryGuard fires a stall, the caller passes control
to BranchExecutor.handle_stall(), which:

  1. Forks N branches (from BranchingPolicy)
  2. Probes each branch for probe_steps reasoning steps
  3. Scores each probe with a fresh ReasoningTrajectoryMonitor
  4. Selects the branch with the highest quality
  5. Kills (journals) all losing branches
  6. Returns the winning BranchResult for the caller to continue

After selection, call complete_branch() to run the winner to a final answer.

The executor is model-agnostic: it receives a `model_runner` callable
    model_runner(prompt: str, sampling_kwargs: dict) -> str
that returns a single reasoning step or response.  Wire this to whatever
LLM client contd uses (OpenAI, Anthropic, local model, mock for tests).

All decisions are logged to self.journal as typed event dataclasses so
they can be persisted, replayed, and aggregated.
"""

import hashlib
import logging
import uuid
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from contd.events.reasoning_events import (
    BranchCompleted,
    BranchCreated,
    BranchKilled,
    BranchProbed,
    BranchSelected,
)
from contd.policies.branching import BranchResult, BranchSpec, BranchingPolicy
from contd.telemetry.trajectory_monitor import (
    DEFAULT_QUALITY_WEIGHTS,
    ReasoningTrajectoryMonitor,
    TraceScore,
)

logger = logging.getLogger(__name__)

# ModelRunner type alias (kept as a comment to avoid runtime overhead)
# ModelRunner = Callable[[str, Dict[str, Any]], str]


class BranchExecutor:
    """
    Orchestrates the fork → probe → select → kill → continue loop.

    Args:
        model_runner:    callable(prompt, sampling_kwargs) -> step_text.
                         Called once per reasoning step during probing and
                         during complete_branch().
        policy:          BranchingPolicy that returns a list of BranchSpecs.
                         Defaults to the three-branch DEFAULT_BRANCH_MENU.
        probe_steps:     number of reasoning steps to generate per branch
                         during early probing before scoring.
        quality_weights: dict overriding DEFAULT_QUALITY_WEIGHTS for the
                         TraceScore.quality formula.
        journal:         shared list to append events to.  If None, a new
                         list is created (useful for isolated tests).
    """

    def __init__(
        self,
        model_runner: Callable,
        policy: Optional[BranchingPolicy] = None,
        probe_steps: int = 3,
        quality_weights: Optional[Dict[str, float]] = None,
        journal: Optional[List[Any]] = None,
    ):
        self.model_runner = model_runner
        self.policy = policy if policy is not None else BranchingPolicy()
        self.probe_steps = probe_steps
        self.quality_weights = quality_weights if quality_weights is not None else DEFAULT_QUALITY_WEIGHTS
        self.journal: List[Any] = journal if journal is not None else []

    # ------------------------------------------------------------------
    # Primary control-loop entry point
    # ------------------------------------------------------------------

    def handle_stall(
        self,
        base_prompt: str,
        checkpoint_text: str,
        stall_score: TraceScore,
    ) -> BranchResult:
        """
        Entry point called by TrajectoryGuard when a stall is detected.

        1. Ask the policy for branch specs
        2. Fork + probe each branch
        3. Select the winner by quality
        4. Kill the rest
        5. Return the winning BranchResult (status=SELECTED)

        The caller is responsible for calling complete_branch() on the winner
        and then committing its candidate_answer.

        Args:
            base_prompt:      the original problem / task prompt
            checkpoint_text:  reasoning text accumulated up to the safe rewind
                              point (i.e., up to stall_score.rewind_index)
            stall_score:      TraceScore snapshot at the moment of stall

        Returns:
            The selected BranchResult with status="SELECTED" and its probe
            trajectory already populated in .candidate_answer and .score.
        """
        specs = self.policy.make_branches({"stall": _safe_asdict(stall_score)})
        branch_results: List[BranchResult] = []

        for spec in specs:
            branch_id = _new_branch_id()
            result = BranchResult(branch_id=branch_id, spec=spec)
            branch_results.append(result)
            self.journal.append(BranchCreated(
                branch_id=branch_id,
                spec_name=spec.name,
                prompt_patch=spec.prompt_patch,
                sampling_patch=spec.sampling_patch,
            ))
            logger.debug("Branch %s forked: %s", branch_id, spec.name)

        # Probe all branches
        probe_results: List[Tuple[BranchResult, TraceScore]] = []
        for result in branch_results:
            score = self._probe_branch(base_prompt, checkpoint_text, result)
            probe_results.append((result, score))

        # Select winner
        best_result, best_score = max(probe_results, key=lambda x: x[1].quality)
        best_result.status = "SELECTED"
        best_result.score = best_score

        self.journal.append(BranchSelected(
            branch_id=best_result.branch_id,
            quality=best_score.quality,
        ))
        logger.info(
            "Branch %s selected (quality=%.3f LAM=%.3f aligned=%.3f)",
            best_result.branch_id, best_score.quality,
            best_score.laminarity, best_score.aligned_change,
        )

        # Kill the rest
        for result, score in probe_results:
            if result.branch_id != best_result.branch_id:
                result.status = "KILLED"
                self.journal.append(BranchKilled(
                    branch_id=result.branch_id,
                    reason="lower quality after probe",
                    quality=score.quality,
                ))
                logger.debug("Branch %s killed (quality=%.3f)", result.branch_id, score.quality)

        return best_result

    # ------------------------------------------------------------------
    # Continuation: run selected branch to completion
    # ------------------------------------------------------------------

    def complete_branch(
        self,
        base_prompt: str,
        checkpoint_text: str,
        branch_result: BranchResult,
        max_steps: int = 20,
    ) -> BranchResult:
        """
        Run the selected branch to a final answer.

        Call this after handle_stall() returns SELECTED.
        Appends a BranchCompleted event to the journal.

        Args:
            base_prompt:     the original problem prompt
            checkpoint_text: reasoning text up to the rewind point
            branch_result:   the BranchResult returned by handle_stall()
            max_steps:       step cap to prevent infinite continuation

        Returns:
            The same BranchResult with status="FINISHED" and
            candidate_answer set to the accumulated reasoning + answer text.
        """
        spec = branch_result.spec
        probe_text = branch_result.candidate_answer or ""
        accumulated = probe_text

        for _ in range(max_steps):
            prompt = _compose_prompt(base_prompt, checkpoint_text, spec, accumulated)
            step_text = self.model_runner(prompt, spec.sampling_patch)
            accumulated = (accumulated + "\n" + step_text).strip()
            branch_result.partial_tokens += len(step_text.split())

            if _looks_like_final_answer(step_text):
                break

        branch_result.candidate_answer = accumulated
        branch_result.status = "FINISHED"

        # Score the completed trajectory
        monitor = ReasoningTrajectoryMonitor()
        for para in accumulated.split("\n\n"):
            para = para.strip()
            if para:
                monitor.add_step(para)
        final_score = monitor.score(self.quality_weights) if monitor._step_texts else None

        answer_hash = hashlib.sha256(
            accumulated.encode()
        ).hexdigest()[:12]

        self.journal.append(BranchCompleted(
            branch_id=branch_result.branch_id,
            final_answer_hash=answer_hash,
            quality=final_score.quality if final_score is not None else 0.0,
            total_tokens=branch_result.partial_tokens,
        ))

        return branch_result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _probe_branch(
        self,
        base_prompt: str,
        checkpoint_text: str,
        result: BranchResult,
    ) -> TraceScore:
        """
        Run one branch for probe_steps steps and return its TraceScore.

        Builds a fresh monitor for this branch so scores are independent
        of any shared state.
        """
        spec = result.spec
        monitor = ReasoningTrajectoryMonitor()
        accumulated = ""

        for _ in range(self.probe_steps):
            prompt = _compose_prompt(base_prompt, checkpoint_text, spec, accumulated)
            step_text = self.model_runner(prompt, spec.sampling_patch)
            monitor.add_step(step_text)
            accumulated = (accumulated + "\n" + step_text).strip()
            result.partial_tokens += len(step_text.split())

        score = monitor.score(self.quality_weights)
        result.score = score
        result.candidate_answer = accumulated

        self.journal.append(BranchProbed(
            branch_id=result.branch_id,
            probe_budget=self.probe_steps,
            laminarity=score.laminarity,
            determinism=score.determinism,
            net_change=score.net_change,
            cumulative_change=score.cumulative_change,
            aligned_change=score.aligned_change,
            quality=score.quality,
        ))

        return score


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _compose_prompt(
    base_prompt: str,
    checkpoint_text: str,
    spec: BranchSpec,
    accumulated: str = "",
) -> str:
    """Build the full prompt for a branch from its parts."""
    parts = [base_prompt.strip()]
    if checkpoint_text:
        parts.append(f"\nReasoning so far:\n{checkpoint_text.strip()}")
    if spec.prompt_patch:
        parts.append(f"\n{spec.prompt_patch.strip()}")
    if accumulated:
        parts.append(f"\n{accumulated.strip()}")
    return "\n".join(parts)


def _looks_like_final_answer(text: str) -> bool:
    """
    Heuristic: does this step text look like a conclusion?

    Checks for common natural-language and mathematical closing markers.
    Replace or extend this for domain-specific workflows.
    """
    markers = [
        "final answer", "the answer is", "therefore",
        "∎", "q.e.d.", "in conclusion", "to summarize",
        "the result is", "we conclude",
    ]
    lower = text.lower()
    return any(m in lower for m in markers)


def _new_branch_id() -> str:
    """Short random identifier for a branch."""
    return str(uuid.uuid4())[:8]


def _safe_asdict(obj: Any) -> Dict[str, Any]:
    """Convert a dataclass to dict, falling back to vars() or {}."""
    try:
        return asdict(obj)
    except TypeError:
        return vars(obj) if hasattr(obj, "__dict__") else {}
