"""
Branching policy: specifies how contd forks reasoning when a stall is detected.

BranchSpec   — what to say and how to sample for a single candidate branch
BranchResult — live state of a branch as it runs through the executor
BranchingPolicy — produces a list of BranchSpecs for a given stall context

The DEFAULT_BRANCH_MENU contains three meaningfully different strategies that
map to the DET vs LAM distinction from the architectural blueprint:

  structured_replan        → constrained, low-temperature replay of known facts
                             (good for high-LAM/moderate-DET: locally stuck)
  alternative_decomposition → diverse reframe of the problem
                             (good for high-DET: globally looping)
  tool_first               → extract formal variables, use code to verify
                             (good for underspecified/ambiguous problems)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BranchSpec:
    """
    Specification for a single reasoning branch.

    name:           human-readable identifier (used in journal events)
    prompt_patch:   instruction appended to the base prompt + checkpoint text
    sampling_patch: model sampling overrides (temperature, top_p, etc.)
    tool_patch:     optional per-branch tool enable/disable flags
    """
    name: str
    prompt_patch: str
    sampling_patch: Dict[str, Any]
    tool_patch: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BranchResult:
    """
    Live state of a branch during and after execution by BranchExecutor.

    status transitions:
        RUNNING → SELECTED → FINISHED   (the winning branch)
        RUNNING → KILLED               (losing branches after probe)
    """
    branch_id: str
    spec: BranchSpec
    partial_tokens: int = 0
    score: Optional[Any] = None         # TraceScore after probing
    candidate_answer: Optional[str] = None
    status: str = "RUNNING"


# ---------------------------------------------------------------------------
# Default branch menu
# ---------------------------------------------------------------------------

DEFAULT_BRANCH_MENU: List[BranchSpec] = [
    BranchSpec(
        name="structured_replan",
        prompt_patch=(
            "Rewrite your plan as a numbered list of explicit constraints, "
            "then solve each constraint in order. Be concrete at each step."
        ),
        sampling_patch={"temperature": 0.6},
    ),
    BranchSpec(
        name="alternative_decomposition",
        prompt_patch=(
            "Try a completely different approach: derive invariants first, "
            "use reverse reasoning, or consider counterexamples before "
            "committing to a solution path."
        ),
        sampling_patch={"temperature": 0.9},
    ),
    BranchSpec(
        name="tool_first",
        prompt_patch=(
            "Stop and extract all formal variables and constraints. "
            "Write Python code to verify or compute the intermediate result, "
            "then interpret the output before continuing."
        ),
        sampling_patch={"temperature": 0.5},
    ),
]


# ---------------------------------------------------------------------------
# Policy class
# ---------------------------------------------------------------------------

class BranchingPolicy:
    """
    Decides which branches to create when a stall is detected.

    Override make_branches() for adaptive policies (e.g., pick branches
    based on which failure mode the stall_score suggests, or based on
    workflow history).

    Args:
        branch_menu: list of BranchSpecs to use.  Defaults to DEFAULT_BRANCH_MENU.
    """

    def __init__(self, branch_menu: Optional[List[BranchSpec]] = None):
        self.branch_menu = branch_menu if branch_menu is not None else DEFAULT_BRANCH_MENU

    def make_branches(self, ctx: Dict[str, Any]) -> List[BranchSpec]:
        """
        Return branches to fork given the current stall context.

        ctx: dict passed from the executor, currently contains:
             {"stall": <TraceScore-as-dict>}
             Future versions may include workflow history, step budget, etc.

        Returns a copy of the menu so callers can mutate without side effects.
        """
        return list(self.branch_menu)
