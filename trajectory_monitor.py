"""
Reasoning Trajectory Monitor
Detects laminar (stalling) regimes in LLM reasoning using text embeddings
as a proxy for model hidden states.

Inspired by Recurrence Quantification Analysis (RQA):
  - DET (Determinism): stable, recurring trajectory structures
  - LAM (Laminarity): localized semantic stalling without progression

Since API-based models don't expose hidden states, each reasoning step is
embedded as a sparse TF vector and treated as a point in representation space.
Trajectory dynamics are then computed on this sequence of points.

Embedding backend is pluggable via the Embedder callable interface, so users
can swap in sentence-transformers, OpenAI embeddings, or model-native probes
without changing the monitoring logic.
"""

import logging
import math
from typing import Callable, Dict, List, Optional, Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding types and default implementation
# ---------------------------------------------------------------------------

# An Embedder is any callable: text -> L2-normalized sparse vector {term: weight}
Embedder = Callable[[str], Dict[str, float]]


def _tokenize(text: str) -> List[str]:
    """Simple whitespace unigram + bigram tokenizer."""
    words = text.lower().split()
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return words + bigrams


def _embed_step(text: str) -> Dict[str, float]:
    """
    Default TF embedder: L2-normalized unigram+bigram term-frequency sparse vector.

    Deliberately omits IDF weighting so content words shared between
    paraphrase-level repetitions keep their full weight — the IDF penalty
    would otherwise mask semantic stalling as the running corpus grows and
    shared terms become "common".

    Each step is embedded independently (no shared corpus state), so this
    function is O(|tokens|) and embeddings are stable across growing runs.
    """
    tokens = _tokenize(text)
    if not tokens:
        return {}
    total = len(tokens)
    counts: Dict[str, float] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0.0) + 1.0 / total

    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm > 0:
        return {k: v / norm for k, v in counts.items()}
    return counts


def _cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    """
    Cosine similarity between two L2-normalized sparse vectors.

    Since both are already normalized, cosine = dot product over shared keys.
    Iterates the smaller dict for efficiency.
    """
    if len(a) > len(b):
        a, b = b, a
    return sum(b.get(k, 0.0) * v for k, v in a.items())


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------

class ReasoningTrajectoryMonitor:
    """
    Tracks reasoning trajectory dynamics to detect cognitive stalling.

    The core idea (from the paper "Is my model 'mind blurting'?"):
      - Represent each reasoning step as a point in embedding space
      - Track the trajectory T = {h_1, h_2, ..., h_N}
      - High Laminarity (LAM) = model stays in a localized semantic region
        without progression = "semantic stalling"
      - High Determinism (DET) = stable recurring loops in reasoning

    Performance:
      - Each add_step() call is O(n) in the number of steps seen so far
        (computing similarity against all previous steps for DET).
      - No full-corpus re-embedding; each step is embedded once and cached.
      - DET is maintained incrementally via a running sum.

    Pluggable embedding backend:
        monitor = ReasoningTrajectoryMonitor(embedder=my_sentence_embedder)

    Usage:
        monitor = ReasoningTrajectoryMonitor()
        for step_text in reasoning_steps:
            metrics = monitor.add_step(step_text)
            if metrics["is_stalling"]:
                rewind = monitor.suggest_rewind_point()
                # trigger rollback or branching
    """

    def __init__(
        self,
        stall_threshold: float = 0.28,
        window_size: int = 5,
        min_steps_for_analysis: int = 4,
        lam_onset_run_length: int = 3,
        embedder: Optional[Embedder] = None,
    ):
        """
        Args:
            stall_threshold: Window-average stall_score above which a laminar
                             (stalling) regime is declared.  The stall_score for
                             each step is the mean cosine similarity to the recent
                             window of past step embeddings; averaging smooths over
                             phrasing variance in paraphrases.
                             Calibrated for the default TF bag-of-words embedder:
                               ~0.00-0.10 → distinct, progressing steps
                               ~0.10-0.20 → related but still advancing
                               >0.25      → returning to same semantic region
                             Re-calibrate when using a custom embedder with a
                             different similarity range.
            window_size: Number of past steps used for the stall_score window.
            min_steps_for_analysis: Steps required before stall detection fires.
            lam_onset_run_length: Consecutive-pair threshold used for LAM metric
                                  computation (not the primary stalling trigger).
            embedder: Optional callable (str) -> Dict[str, float] returning an
                      L2-normalized sparse embedding.  Defaults to _embed_step
                      (TF unigram+bigram).  Swap in sentence-transformers,
                      OpenAI embeddings, or any other backend here.
        """
        self.stall_threshold = stall_threshold
        self.window_size = window_size
        self.min_steps_for_analysis = min_steps_for_analysis
        self.lam_onset_run_length = lam_onset_run_length
        self._embedder: Embedder = embedder if embedder is not None else _embed_step

        self._step_texts: List[str] = []
        self._embeddings: List[Dict[str, float]] = []  # sparse, per-step
        self._stall_scores: List[float] = []           # rolling window sim per step
        self._consecutive_sims: List[float] = []       # sim(t, t-1)

        # Incremental DET tracking avoids O(n²) recomputation on each add_step.
        # When adding step n we add n-1 new similarities (n vs 1..n-1).
        self._det_sum: float = 0.0
        self._det_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_step(self, step_text: str) -> Dict[str, Any]:
        """
        Register a new reasoning step and compute trajectory metrics.

        Returns a dict with:
          step            - 1-indexed step number
          stall_score     - mean cosine similarity to the recent window
          is_stalling     - True if in a laminar regime right now
          laminarity      - LAM approximation over all steps so far
          determinism     - DET approximation over all steps so far
          rewind_point    - suggested step to rewind to (None if not stalling)
        """
        emb = self._embedder(step_text)
        self._step_texts.append(step_text)

        # Incremental DET: compute similarity of new step vs all prior steps
        for prev_emb in self._embeddings:
            self._det_sum += _cosine_sparse(emb, prev_emb)
            self._det_count += 1

        # Consecutive similarity for LAM computation
        if self._embeddings:
            cons_sim = _cosine_sparse(emb, self._embeddings[-1])
            self._consecutive_sims.append(cons_sim)

        self._embeddings.append(emb)

        # Stall score: mean similarity of this step to recent window
        stall_score = self._compute_stall_score()
        self._stall_scores.append(stall_score)

        metrics = {
            "step": len(self._step_texts),
            "stall_score": round(stall_score, 4),
            "is_stalling": self.is_stalling(),
            "laminarity": round(self._compute_laminarity(), 4),
            "determinism": round(self._compute_determinism(), 4),
            "rewind_point": self.suggest_rewind_point(),
        }

        if metrics["is_stalling"]:
            logger.debug(
                "Laminar regime at step %d: stall_score=%.3f, LAM=%.3f, DET=%.3f, rewind=%s",
                metrics["step"], stall_score,
                metrics["laminarity"], metrics["determinism"],
                metrics["rewind_point"],
            )

        return metrics

    def is_stalling(self) -> bool:
        """
        True if the trajectory is currently in a laminar regime.

        Uses a sliding-window average of stall_scores rather than requiring
        every individual step to exceed the threshold.  This makes detection
        robust to phrasing variance: even when paraphrase-level stalling
        alternates between moderately high and medium similarity steps, the
        window average stays elevated, cleanly separating stalling from
        genuine progression through new regions of representation space.
        """
        if len(self._stall_scores) < self.min_steps_for_analysis:
            return False
        window = self._stall_scores[-self.window_size:]
        avg = sum(window) / len(window)
        return avg >= self.stall_threshold

    def suggest_rewind_point(self) -> Optional[int]:
        """
        Returns the 1-indexed step number just before stalling began.
        Returns None if the trajectory is not currently stalling.
        """
        if not self.is_stalling():
            return None
        onset = self._find_stall_onset()
        if onset is None:
            return 1
        return max(1, onset - 1)

    def get_trajectory_summary(self) -> Dict[str, Any]:
        """Return full trajectory metrics suitable for trace metadata."""
        return {
            "total_steps_analyzed": len(self._step_texts),
            "stall_scores": [round(s, 4) for s in self._stall_scores],
            "consecutive_similarities": [round(s, 4) for s in self._consecutive_sims],
            "laminarity": round(self._compute_laminarity(), 4),
            "determinism": round(self._compute_determinism(), 4),
            "is_stalling_at_end": self.is_stalling(),
            "stall_onset_step": self._find_stall_onset(),
            "suggested_rewind_point": self.suggest_rewind_point(),
            "peak_stall_score": round(max(self._stall_scores), 4) if self._stall_scores else 0.0,
            "avg_stall_score": round(
                sum(self._stall_scores) / len(self._stall_scores), 4
            ) if self._stall_scores else 0.0,
        }

    # ------------------------------------------------------------------
    # Internal metric computation
    # ------------------------------------------------------------------

    def _compute_stall_score(self) -> float:
        """
        Mean cosine similarity between the current step embedding and the
        `window_size` most recent past embeddings.

        High score = model returned to a previously visited region of
        representation space = potential stalling.
        """
        if len(self._embeddings) < 2:
            return 0.0
        current = self._embeddings[-1]
        window = self._embeddings[max(0, len(self._embeddings) - self.window_size - 1):-1]
        sims = [_cosine_sparse(current, past) for past in window]
        return sum(sims) / len(sims) if sims else 0.0

    def _compute_laminarity(self) -> float:
        """
        LAM approximation: fraction of consecutive step-pairs whose cosine
        similarity exceeds the stall threshold.

        In RQA, laminarity counts vertical structures in the recurrence matrix
        (i.e., the system stays near a state for several consecutive steps).
        Our consecutive-pair fraction is a linear-time approximation.
        """
        if not self._consecutive_sims:
            return 0.0
        laminar_count = sum(
            1 for s in self._consecutive_sims if s >= self.stall_threshold
        )
        return laminar_count / len(self._consecutive_sims)

    def _compute_determinism(self) -> float:
        """
        DET approximation: mean pairwise cosine similarity across all non-diagonal
        step pairs, maintained incrementally.

        In RQA, determinism counts diagonal structures in the recurrence matrix
        (stable, repeating trajectory segments).  A high DET combined with rising
        LAM signals a reasoning loop rather than genuine exploration.
        """
        if self._det_count == 0:
            return 0.0
        return self._det_sum / self._det_count

    def _find_stall_onset(self) -> Optional[int]:
        """
        Returns the 1-indexed step where the current laminar run began
        (i.e., where stall_score first started rising in the current run).
        """
        idx = len(self._stall_scores) - 1
        while idx >= 0 and self._stall_scores[idx] >= self.stall_threshold:
            idx -= 1
        onset = idx + 2  # +1 for 0→1 indexing, +1 for the step after drop-off
        if onset > len(self._stall_scores):
            return None
        return onset
