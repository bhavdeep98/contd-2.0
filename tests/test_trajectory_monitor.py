"""
Unit tests for trajectory_monitor.py

Run with:  python tests/test_trajectory_monitor.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trajectory_monitor import (
    ReasoningTrajectoryMonitor,
    _embed_step,
    _cosine_sparse,
    _tokenize,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

STALLING_STEPS = [
    "Let me factor the polynomial. I will use the substitution method.",
    "Setting x equals zero, the polynomial becomes a quadratic in y.",
    # Laminar regime: model re-examines the same constraint repeatedly
    "Now I need to check whether the discriminant is non-negative. The discriminant is b squared minus 4ac.",
    "I should verify the discriminant is non-negative. Discriminant equals b squared minus 4ac.",
    "Let me check the discriminant again. We need b squared minus 4ac to be non-negative.",
    "The discriminant b squared minus 4ac must be non-negative for real roots.",
    "Again checking: discriminant b squared minus 4ac should be non-negative for real solutions.",
    "I keep checking the discriminant b squared minus 4ac. It must be non-negative.",
]

PROGRESSING_STEPS = [
    "We begin by examining divisibility properties of the integer.",
    "Next we factorize using the difference of squares identity.",
    "Applying the factorization we get a plus b times a minus b.",
    "Now count the divisors using the multiplicative property of the divisor function.",
    "The Euler totient gives us phi of n equals n times the product over primes.",
    "Finally we substitute back to get the closed form answer of forty-two.",
]


def _run_monitor(steps, **kwargs):
    m = ReasoningTrajectoryMonitor(**kwargs)
    results = [m.add_step(s) for s in steps]
    return m, results


# ---------------------------------------------------------------------------
# Embedding tests
# ---------------------------------------------------------------------------

def test_embed_step_is_unit_norm():
    """Embedded vector should be L2-normalized (norm ≈ 1)."""
    emb = _embed_step("the discriminant b squared minus 4ac must be non-negative")
    norm_sq = sum(v * v for v in emb.values())
    assert abs(norm_sq - 1.0) < 1e-9, f"Expected unit norm, got {norm_sq}"


def test_cosine_sparse_self_similarity():
    """Cosine similarity of a vector with itself should be 1.0."""
    emb = _embed_step("the quick brown fox jumps over the lazy dog")
    sim = _cosine_sparse(emb, emb)
    assert abs(sim - 1.0) < 1e-9, f"Self-similarity should be 1.0, got {sim}"


def test_cosine_sparse_orthogonal():
    """Texts with no shared tokens should have zero cosine similarity."""
    emb_a = _embed_step("alpha beta gamma delta epsilon")
    emb_b = _embed_step("zeta eta theta iota kappa")
    sim = _cosine_sparse(emb_a, emb_b)
    assert sim == 0.0, f"Disjoint texts should have 0 similarity, got {sim}"


def test_cosine_sparse_partial_overlap():
    """Partially overlapping texts should have intermediate similarity."""
    emb_a = _embed_step("the dog sat on the mat")
    emb_b = _embed_step("the cat sat on the mat")
    sim = _cosine_sparse(emb_a, emb_b)
    assert 0.0 < sim < 1.0, f"Expected partial similarity, got {sim}"


def test_embed_step_stable_across_calls():
    """Embedding a step independently twice should give identical results."""
    text = "the discriminant b squared minus 4ac"
    emb1 = _embed_step(text)
    emb2 = _embed_step(text)
    assert emb1 == emb2, "Embeddings should be deterministic"


def test_embed_step_empty_string():
    """Empty string should produce an empty embedding without crashing."""
    emb = _embed_step("")
    assert emb == {}, f"Empty text should give empty embedding, got {emb}"


# ---------------------------------------------------------------------------
# Monitor behaviour tests
# ---------------------------------------------------------------------------

def test_stalling_detected():
    """Stalling scenario should trigger is_stalling() after repeated steps."""
    m, results = _run_monitor(STALLING_STEPS)
    assert m.is_stalling(), "Expected stalling to be detected after repeated steps"
    last = results[-1]
    assert last["is_stalling"] is True
    assert last["rewind_point"] is not None


def test_progression_not_stalling():
    """Genuinely progressing steps should NOT trigger stall detection."""
    m, _ = _run_monitor(PROGRESSING_STEPS)
    assert not m.is_stalling(), "Expected no stall on genuinely progressing steps"


def test_rewind_point_within_valid_range():
    """Suggested rewind step should be a valid 1-indexed step number."""
    m, _ = _run_monitor(STALLING_STEPS)
    rewind = m.suggest_rewind_point()
    assert rewind is not None
    n = len(STALLING_STEPS)
    assert 1 <= rewind <= n, f"Rewind point {rewind} out of range [1, {n}]"


def test_no_stall_before_min_steps():
    """Stall detection should not fire before min_steps_for_analysis steps."""
    m = ReasoningTrajectoryMonitor(min_steps_for_analysis=6)
    for step in STALLING_STEPS[:5]:
        result = m.add_step(step)
        assert result["is_stalling"] is False, \
            f"Should not stall before min_steps, fired at step {result['step']}"


def test_trajectory_summary_keys_unique():
    """get_trajectory_summary() must have no duplicate keys."""
    m, _ = _run_monitor(STALLING_STEPS)
    summary = m.get_trajectory_summary()
    keys = list(summary.keys())
    assert len(keys) == len(set(keys)), f"Duplicate keys in summary: {keys}"


def test_trajectory_summary_scores_length():
    """stall_scores in summary should match the number of steps added."""
    m, _ = _run_monitor(STALLING_STEPS)
    summary = m.get_trajectory_summary()
    assert summary["total_steps_analyzed"] == len(STALLING_STEPS)
    assert len(summary["stall_scores"]) == len(STALLING_STEPS)
    assert len(summary["consecutive_similarities"]) == len(STALLING_STEPS) - 1


def test_determinism_increases_with_repetition():
    """DET should be higher for a repetitive run than a diverse one."""
    m_stall, _ = _run_monitor(STALLING_STEPS)
    m_prog, _ = _run_monitor(PROGRESSING_STEPS)
    det_stall = m_stall._compute_determinism()
    det_prog = m_prog._compute_determinism()
    assert det_stall > det_prog, (
        f"DET should be higher for stalling ({det_stall:.3f}) "
        f"than progressing ({det_prog:.3f})"
    )


def test_pluggable_embedder():
    """Custom embedder callable should be used in place of the default."""
    calls = []

    def tracking_embedder(text: str):
        calls.append(text)
        return _embed_step(text)  # delegate to default for valid output

    m = ReasoningTrajectoryMonitor(embedder=tracking_embedder)
    steps = PROGRESSING_STEPS[:3]
    for s in steps:
        m.add_step(s)

    assert calls == steps, f"Custom embedder not called correctly: {calls}"


def test_pluggable_embedder_affects_detection():
    """A trivially constant embedder (all steps identical) should force stalling."""

    def constant_embedder(text: str) -> dict:
        # Every step maps to the same point — maximum stalling
        return {"tok": 1.0}

    m = ReasoningTrajectoryMonitor(
        embedder=constant_embedder,
        stall_threshold=0.9,  # high threshold, easy to hit with identical embeddings
        min_steps_for_analysis=4,
    )
    # Need window_size + 2 steps so the initial stall_score=0.0 (step 1 has no
    # prior to compare against) falls off the trailing window before detection fires.
    diverse_steps = [
        "completely different topic one",
        "unrelated subject matter two",
        "something else entirely three",
        "yet another distinct idea four",
        "one more unique concept five",
        "sixth semantically distinct phrase",
        "seventh unique observation here",
        "eighth point unrelated to others",
    ]
    for s in diverse_steps:
        m.add_step(s)

    assert m.is_stalling(), \
        "With a constant embedder, all steps are identical — should stall"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_embed_step_is_unit_norm,
        test_cosine_sparse_self_similarity,
        test_cosine_sparse_orthogonal,
        test_cosine_sparse_partial_overlap,
        test_embed_step_stable_across_calls,
        test_embed_step_empty_string,
        test_stalling_detected,
        test_progression_not_stalling,
        test_rewind_point_within_valid_range,
        test_no_stall_before_min_steps,
        test_trajectory_summary_keys_unique,
        test_trajectory_summary_scores_length,
        test_determinism_increases_with_repetition,
        test_pluggable_embedder,
        test_pluggable_embedder_affects_detection,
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
