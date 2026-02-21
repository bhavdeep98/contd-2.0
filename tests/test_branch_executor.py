"""
Unit tests for BranchExecutor and TrajectoryGuard.

Uses mock model_runners so no LLM API is required:
  - progressing_runner: returns unique content per call (diverse vocabulary)
  - stalling_runner:    returns the same paraphrase each call
  - concluding_runner:  returns a "final answer" marker immediately

Run with:  python tests/test_branch_executor.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace
from contd.events.reasoning_events import (
    BranchCompleted,
    BranchCreated,
    BranchKilled,
    BranchProbed,
    BranchSelected,
    StallDetected,
    TraceScored,
)
from contd.policies.branching import BranchSpec, BranchingPolicy
from contd.runtime.branch_executor import BranchExecutor, _compose_prompt, _looks_like_final_answer
from contd.runtime.trajectory_guard import (
    COMMIT_AND_CONTINUE,
    STALL_HANDLED,
    TrajectoryGuard,
)
from trajectory_monitor import ReasoningTrajectoryMonitor, TraceScore


# ---------------------------------------------------------------------------
# Mock model runners
# ---------------------------------------------------------------------------

_call_counter = {}

def progressing_runner(prompt, sampling_kwargs):
    """Returns unique content each call — simulates genuine exploration."""
    key = id(progressing_runner)
    _call_counter[key] = _call_counter.get(key, 0) + 1
    unique_words = [
        "alpha", "beta", "gamma", "delta", "epsilon",
        "zeta", "eta", "theta", "iota", "kappa",
        "lambda", "mu", "nu", "xi", "omicron",
        "pi", "rho", "sigma", "tau", "upsilon",
    ]
    idx = _call_counter[key] - 1
    word = unique_words[idx % len(unique_words)]
    return (
        f"Step {_call_counter[key]}: applying {word} principle to derive "
        f"a new constraint from the {unique_words[(idx+3) % len(unique_words)]} theorem."
    )


def stalling_runner(prompt, sampling_kwargs):
    """Returns the same paraphrase every call — simulates stalling."""
    return "The discriminant b squared minus 4ac must be non-negative for real roots to exist."


def concluding_runner(prompt, sampling_kwargs):
    """Returns a final-answer marker immediately."""
    return "Therefore, the final answer is 42."


def make_policy_with_runners(runner_map):
    """
    Build a BranchingPolicy and an executor where each branch name maps
    to a specific runner.  The model_runner dispatches based on prompt content.
    """
    def dispatching_runner(prompt, sampling_kwargs):
        # Identify branch by prompt_patch substring presence
        for patch_fragment, runner in runner_map.items():
            if patch_fragment in prompt:
                return runner(prompt, sampling_kwargs)
        return progressing_runner(prompt, sampling_kwargs)

    return dispatching_runner


# ---------------------------------------------------------------------------
# _compose_prompt and _looks_like_final_answer
# ---------------------------------------------------------------------------

def test_compose_prompt_includes_all_parts():
    spec = BranchSpec(
        name="test", prompt_patch="Try a new approach.", sampling_patch={}
    )
    result = _compose_prompt("base prompt", "checkpoint text", spec, "accumulated text")
    assert "base prompt" in result
    assert "checkpoint text" in result
    assert "Try a new approach." in result
    assert "accumulated text" in result


def test_compose_prompt_empty_checkpoint():
    spec = BranchSpec(name="test", prompt_patch="Patch.", sampling_patch={})
    result = _compose_prompt("base", "", spec)
    assert "base" in result
    assert "Patch." in result
    assert "checkpoint" not in result.lower()


def test_looks_like_final_answer_true():
    assert _looks_like_final_answer("Therefore, the final answer is 42.")
    assert _looks_like_final_answer("In conclusion, we have shown that X=5.")
    assert _looks_like_final_answer("The answer is 7. QED.")


def test_looks_like_final_answer_false():
    assert not _looks_like_final_answer("Let me check the discriminant again.")
    assert not _looks_like_final_answer("Setting x equals zero gives a quadratic.")


# ---------------------------------------------------------------------------
# BranchExecutor: journal event structure
# ---------------------------------------------------------------------------

def test_handle_stall_emits_branch_created_events():
    """handle_stall should emit one BranchCreated per spec in the policy."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    stall_score = _dummy_stall_score()
    executor.handle_stall("base prompt", "checkpoint", stall_score)

    created = [e for e in executor.journal if isinstance(e, BranchCreated)]
    assert len(created) == len(executor.policy.branch_menu), (
        f"Expected {len(executor.policy.branch_menu)} BranchCreated events, got {len(created)}"
    )


def test_handle_stall_emits_branch_probed_events():
    """handle_stall should emit one BranchProbed per branch."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    executor.handle_stall("base", "checkpoint", _dummy_stall_score())

    probed = [e for e in executor.journal if isinstance(e, BranchProbed)]
    n_specs = len(executor.policy.branch_menu)
    assert len(probed) == n_specs, f"Expected {n_specs} BranchProbed, got {len(probed)}"


def test_handle_stall_selects_exactly_one_branch():
    """Exactly one BranchSelected event should be emitted."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    executor.handle_stall("base", "checkpoint", _dummy_stall_score())

    selected = [e for e in executor.journal if isinstance(e, BranchSelected)]
    assert len(selected) == 1, f"Expected 1 BranchSelected, got {len(selected)}"


def test_handle_stall_kills_all_but_winner():
    """All branches except the selected one should be killed."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    executor.handle_stall("base", "checkpoint", _dummy_stall_score())

    n_specs = len(executor.policy.branch_menu)
    killed = [e for e in executor.journal if isinstance(e, BranchKilled)]
    assert len(killed) == n_specs - 1, (
        f"Expected {n_specs - 1} BranchKilled, got {len(killed)}"
    )


def test_handle_stall_no_branch_id_overlap_in_journal():
    """Selected branch_id must not appear in killed events."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    executor.handle_stall("base", "checkpoint", _dummy_stall_score())

    selected_ids = {e.branch_id for e in executor.journal if isinstance(e, BranchSelected)}
    killed_ids = {e.branch_id for e in executor.journal if isinstance(e, BranchKilled)}
    assert selected_ids.isdisjoint(killed_ids), (
        f"Selected branch(es) {selected_ids} appear in killed set {killed_ids}"
    )


def test_handle_stall_winner_has_selected_status():
    """The returned BranchResult should have status='SELECTED'."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    winner = executor.handle_stall("base", "checkpoint", _dummy_stall_score())
    assert winner.status == "SELECTED", f"Expected SELECTED, got {winner.status}"


def test_handle_stall_winner_has_highest_quality():
    """
    When one branch (identified by prompt patch) uses a progressing runner
    and the others use a stalling runner, the progressing branch wins.
    """
    # Build a policy with two specs: one progressing, one stalling
    specs = [
        BranchSpec(
            name="progressing_branch",
            prompt_patch="UNIQUE_PROGRESS_MARKER apply new approach",
            sampling_patch={"temperature": 0.7},
        ),
        BranchSpec(
            name="stalling_branch",
            prompt_patch="UNIQUE_STALL_MARKER repeat constraint check",
            sampling_patch={"temperature": 0.9},
        ),
    ]
    policy = BranchingPolicy(branch_menu=specs)

    runner = make_policy_with_runners({
        "UNIQUE_PROGRESS_MARKER": progressing_runner,
        "UNIQUE_STALL_MARKER": stalling_runner,
    })

    executor = BranchExecutor(model_runner=runner, policy=policy, probe_steps=3)
    winner = executor.handle_stall("base prompt", "checkpoint", _dummy_stall_score())

    # The progressing branch should have higher quality; confirm it's selected
    probed_events = {
        e.branch_id: e for e in executor.journal if isinstance(e, BranchProbed)
    }
    winner_probe = probed_events[winner.branch_id]
    for branch_id, probe in probed_events.items():
        if branch_id != winner.branch_id:
            assert winner_probe.quality >= probe.quality, (
                f"Winner quality ({winner_probe.quality:.3f}) should be >= "
                f"loser quality ({probe.quality:.3f})"
            )


# ---------------------------------------------------------------------------
# complete_branch
# ---------------------------------------------------------------------------

def test_complete_branch_returns_finished_status():
    """complete_branch() should set status='FINISHED'."""
    executor = BranchExecutor(model_runner=concluding_runner, probe_steps=2)
    winner = executor.handle_stall("base", "checkpoint", _dummy_stall_score())
    winner = executor.complete_branch("base", "checkpoint", winner, max_steps=5)
    assert winner.status == "FINISHED", f"Expected FINISHED, got {winner.status}"


def test_complete_branch_emits_branch_completed():
    """complete_branch() should append a BranchCompleted event."""
    executor = BranchExecutor(model_runner=concluding_runner, probe_steps=2)
    winner = executor.handle_stall("base", "checkpoint", _dummy_stall_score())
    executor.complete_branch("base", "checkpoint", winner, max_steps=5)

    completed = [e for e in executor.journal if isinstance(e, BranchCompleted)]
    assert len(completed) == 1, f"Expected 1 BranchCompleted, got {len(completed)}"


def test_complete_branch_has_candidate_answer():
    """The finished BranchResult should have non-empty candidate_answer."""
    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=2)
    winner = executor.handle_stall("base", "checkpoint", _dummy_stall_score())
    winner = executor.complete_branch("base", "checkpoint", winner, max_steps=3)
    assert winner.candidate_answer, "Expected non-empty candidate_answer after completion"


# ---------------------------------------------------------------------------
# TrajectoryGuard
# ---------------------------------------------------------------------------

def test_guard_emits_trace_scored_per_step():
    """TrajectoryGuard should emit one TraceScored event per after_step() call."""
    guard = TrajectoryGuard(lam_threshold=0.99)  # high threshold: never stalls
    ctx = SimpleNamespace(step_id=1, last_checkpoint_id=0)

    texts = [
        "step one about prime numbers",
        "step two about quadratic equations",
        "step three about polynomial roots",
    ]
    for i, text in enumerate(texts, 1):
        ctx.step_id = i
        guard.after_step(ctx, text)

    scored = [e for e in guard.journal if isinstance(e, TraceScored)]
    assert len(scored) == len(texts), (
        f"Expected {len(texts)} TraceScored events, got {len(scored)}"
    )


def test_guard_returns_commit_when_not_stalling():
    """Guard should return COMMIT_AND_CONTINUE on a non-stalling trajectory."""
    guard = TrajectoryGuard(lam_threshold=0.99)
    ctx = SimpleNamespace(step_id=1, last_checkpoint_id=0)
    result = guard.after_step(ctx, "a unique new reasoning step about topology")
    assert result == COMMIT_AND_CONTINUE


def test_guard_calls_on_stall_callback():
    """on_stall callback should be invoked when a stall is detected."""
    callback_calls = []

    def my_on_stall(ctx, score, journal):
        callback_calls.append((ctx.step_id, score))
        return STALL_HANDLED

    # Very low LAM threshold so we can trigger stall easily
    guard = TrajectoryGuard(lam_threshold=0.0, slope_threshold=-999.0, on_stall=my_on_stall)

    ctx = SimpleNamespace(step_id=1, last_checkpoint_id=0)
    identical = "the discriminant b squared minus 4ac must be non-negative for real roots"
    for i in range(8):
        ctx.step_id = i + 1
        guard.after_step(ctx, identical)

    # At some point the callback should have fired
    assert callback_calls, "on_stall callback was never called despite repeated identical steps"


def test_guard_no_stall_events_when_progressing():
    """No StallDetected events when trajectory is clearly progressing."""
    guard = TrajectoryGuard(lam_threshold=0.8)  # reasonably high threshold
    ctx = SimpleNamespace(step_id=1, last_checkpoint_id=0)
    steps = [
        "analysing the prime factorisation of the integer",
        "applying the chinese remainder theorem to decompose",
        "computing the modular inverse using extended euclidean",
        "verifying the solution satisfies the congruence conditions",
        "deriving the closed form using generating functions",
    ]
    for i, s in enumerate(steps, 1):
        ctx.step_id = i
        guard.after_step(ctx, s)

    stall_events = guard.stall_events()
    assert len(stall_events) == 0, f"Expected no stalls, got {len(stall_events)}"


def test_guard_journal_shares_with_executor():
    """Sharing a journal list between guard and executor merges their events."""
    shared_journal = []

    executor = BranchExecutor(model_runner=progressing_runner, probe_steps=1, journal=shared_journal)
    guard = TrajectoryGuard(
        lam_threshold=0.99,   # won't stall in this test
        journal=shared_journal,
    )

    ctx = SimpleNamespace(step_id=1, last_checkpoint_id=0)
    guard.after_step(ctx, "some reasoning text")
    executor.handle_stall("base", "checkpoint", _dummy_stall_score())

    # Journal should contain both TraceScored (from guard) and BranchCreated (from executor)
    event_types = {type(e).__name__ for e in shared_journal}
    assert "TraceScored" in event_types, "Expected TraceScored in shared journal"
    assert "BranchCreated" in event_types, "Expected BranchCreated in shared journal"


# ---------------------------------------------------------------------------
# Pluggable policy
# ---------------------------------------------------------------------------

def test_custom_policy_branch_count():
    """A single-spec policy should produce exactly one branch."""
    single_spec_policy = BranchingPolicy(branch_menu=[
        BranchSpec(
            name="only_branch",
            prompt_patch="Use only this strategy.",
            sampling_patch={"temperature": 0.7},
        )
    ])
    executor = BranchExecutor(
        model_runner=progressing_runner,
        policy=single_spec_policy,
        probe_steps=2,
    )
    winner = executor.handle_stall("base", "checkpoint", _dummy_stall_score())

    created = [e for e in executor.journal if isinstance(e, BranchCreated)]
    killed = [e for e in executor.journal if isinstance(e, BranchKilled)]
    assert len(created) == 1
    assert len(killed) == 0, "Single-branch policy should kill no branches"
    assert winner.status == "SELECTED"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dummy_stall_score() -> TraceScore:
    """Minimal TraceScore sufficient to pass to handle_stall."""
    return TraceScore(
        laminarity=0.7,
        determinism=0.6,
        stall_slope=0.05,
        rewind_index=3,
        net_change=0.1,
        cumulative_change=0.4,
        aligned_change=0.15,
        quality=-0.5,
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_compose_prompt_includes_all_parts,
        test_compose_prompt_empty_checkpoint,
        test_looks_like_final_answer_true,
        test_looks_like_final_answer_false,
        test_handle_stall_emits_branch_created_events,
        test_handle_stall_emits_branch_probed_events,
        test_handle_stall_selects_exactly_one_branch,
        test_handle_stall_kills_all_but_winner,
        test_handle_stall_no_branch_id_overlap_in_journal,
        test_handle_stall_winner_has_selected_status,
        test_handle_stall_winner_has_highest_quality,
        test_complete_branch_returns_finished_status,
        test_complete_branch_emits_branch_completed,
        test_complete_branch_has_candidate_answer,
        test_guard_emits_trace_scored_per_step,
        test_guard_returns_commit_when_not_stalling,
        test_guard_calls_on_stall_callback,
        test_guard_no_stall_events_when_progressing,
        test_guard_journal_shares_with_executor,
        test_custom_policy_branch_count,
    ]

    passed = failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR {test.__name__}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed}/{passed + failed} tests passed")
    sys.exit(0 if failed == 0 else 1)
