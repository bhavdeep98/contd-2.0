"""
Reasoning Trajectory Monitor
Detects laminar (stalling) regimes in LLM reasoning using text embeddings
as a proxy for model hidden states.

Inspired by Recurrence Quantification Analysis (RQA):
  - DET (Determinism): stable, recurring trajectory structures
  - LAM (Laminarity): localized semantic stalling without progression

Since API-based models don't expose hidden states, each reasoning step is
embedded via TF-IDF and treated as a point in representation space.
Trajectory dynamics are then computed on this sequence of points.
"""

import math
from typing import List, Optional, Dict, Any


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _tf_embed(texts: List[str]) -> List[List[float]]:
    """
    Compute L2-normalized term-frequency (TF) embeddings for a list of texts.

    Uses unigrams + bigrams.  Deliberately omits IDF weighting so that
    content words shared between paraphrase-level repetitions keep their
    full weight — the IDF penalty would otherwise mask semantic stalling
    as the corpus grows and shared terms become "common".

    The vocabulary is built from the union of all texts; each text is
    embedded independently, so embeddings are stable as new steps arrive.
    """
    # Build shared vocabulary
    vocab: Dict[str, int] = {}
    doc_token_lists: List[List[str]] = []

    for text in texts:
        tokens = _tokenize(text)
        doc_token_lists.append(tokens)
        for tok in tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab)

    n_terms = len(vocab)
    if n_terms == 0:
        return [[0.0] for _ in texts]

    embeddings: List[List[float]] = []
    for tokens in doc_token_lists:
        vec = [0.0] * n_terms
        total = len(tokens) or 1
        for tok in tokens:
            vec[vocab[tok]] += 1.0 / total

        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        embeddings.append(vec)

    return embeddings


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + bigram tokenizer."""
    words = text.lower().split()
    unigrams = words
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return unigrams + bigrams


class ReasoningTrajectoryMonitor:
    """
    Tracks reasoning trajectory dynamics to detect cognitive stalling.

    The core idea (from the paper "Is my model 'mind blurting'?"):
      - Represent each reasoning step as a point in embedding space
      - Track the trajectory T = {h_1, h_2, ..., h_N}
      - High Laminarity (LAM) = model stays in a localized semantic region
        without progression = "semantic stalling"
      - High Determinism (DET) = stable recurring loops in reasoning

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
    ):
        """
        Args:
            stall_threshold: Average stall_score above which a laminar (stalling)
                             regime is declared.  The stall_score for each step is
                             the mean cosine similarity to the recent window of past
                             step embeddings; averaging over a window of steps
                             smooths over phrasing variance.
                             Empirically calibrated for TF bag-of-words embeddings:
                               ~0.0-0.10  → distinct, progressing steps
                               ~0.10-0.20 → related but still advancing
                               >0.25      → returning to the same semantic region
            window_size: Number of past steps to compare against when computing
                         the stall score for the current step.
            min_steps_for_analysis: Minimum steps before stall detection fires.
            lam_onset_run_length: Used for LAM computation (consecutive pairs above
                                  threshold). Not used for the primary is_stalling()
                                  check, which uses windowed average instead.
        """
        self.stall_threshold = stall_threshold
        self.window_size = window_size
        self.min_steps_for_analysis = min_steps_for_analysis
        self.lam_onset_run_length = lam_onset_run_length

        self._step_texts: List[str] = []
        self._embeddings: List[List[float]] = []
        self._stall_scores: List[float] = []      # per-step rolling similarity
        self._consecutive_sims: List[float] = []  # sim(t, t-1) for each step>0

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
        self._step_texts.append(step_text)
        self._embeddings = _tf_embed(self._step_texts)

        # Rolling stall score: similarity of current step to recent window
        stall_score = self._compute_stall_score()
        self._stall_scores.append(stall_score)

        # Consecutive step similarity for LAM computation
        if len(self._embeddings) >= 2:
            sim = _cosine_similarity(self._embeddings[-1], self._embeddings[-2])
            self._consecutive_sims.append(sim)

        return {
            "step": len(self._step_texts),
            "stall_score": round(stall_score, 4),
            "is_stalling": self.is_stalling(),
            "laminarity": round(self._compute_laminarity(), 4),
            "determinism": round(self._compute_determinism(), 4),
            "rewind_point": self.suggest_rewind_point(),
        }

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
        # Rewind to one step before stall onset, at minimum step 1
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
        Mean cosine similarity between the current step embedding and
        the `window_size` most recent past embeddings.

        High score = model returned to a previously visited region of
        representation space = potential stalling.
        """
        if len(self._embeddings) < 2:
            return 0.0
        current = self._embeddings[-1]
        window = self._embeddings[max(0, len(self._embeddings) - self.window_size - 1):-1]
        sims = [_cosine_similarity(current, past) for past in window]
        return sum(sims) / len(sims) if sims else 0.0

    def _compute_laminarity(self) -> float:
        """
        LAM approximation: fraction of consecutive step pairs whose cosine
        similarity exceeds the stall threshold.

        In RQA, laminarity counts vertical structures in the recurrence matrix
        (i.e., the system stays near a state for several consecutive steps).
        Our consecutive-pair similarity is a linear-time approximation.
        """
        if not self._consecutive_sims:
            return 0.0
        laminar_count = sum(
            1 for s in self._consecutive_sims if s >= self.stall_threshold
        )
        return laminar_count / len(self._consecutive_sims)

    def _compute_determinism(self) -> float:
        """
        DET approximation: mean pairwise cosine similarity across all
        non-diagonal step pairs.

        In RQA, determinism counts diagonal structures in the recurrence matrix
        (stable, repeating trajectory segments). A high DET with rising LAM
        signals a reasoning loop rather than genuine exploration.
        """
        n = len(self._embeddings)
        if n < 3:
            return 0.0
        total, count = 0.0, 0
        for i in range(n):
            for j in range(i + 1, n):
                sim = _cosine_similarity(self._embeddings[i], self._embeddings[j])
                total += sim
                count += 1
        return total / count if count > 0 else 0.0

    def _find_stall_onset(self) -> Optional[int]:
        """
        Returns the 1-indexed step where stall_score first crossed the threshold
        in the current run leading to a laminar regime.
        """
        # Walk backwards from the end to find where the run started
        idx = len(self._stall_scores) - 1
        while idx >= 0 and self._stall_scores[idx] >= self.stall_threshold:
            idx -= 1
        onset = idx + 2  # +1 for 0-to-1 indexing, +1 for the step after drop-off
        if onset > len(self._stall_scores):
            return None
        return onset
