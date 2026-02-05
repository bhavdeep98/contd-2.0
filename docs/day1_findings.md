# Day 1: Understanding How LLMs Fail on Hard Math Problems

## What We're Trying to Do

Build a "reasoning integrity layer" - a system that helps LLMs solve FrontierMath-level problems predictably. FrontierMath is a benchmark where even GPT-4 and Claude 3.5 solve less than 2% of problems. The goal isn't to make models smarter, but to catch reasoning failures early and guide the model back on track.

Current LLMs fail on hard problems in systematic, predictable ways:
- Making unchecked assumptions
- Contradicting themselves
- Drifting from the original goal
- Ignoring their own uncertainty

If we can detect these failures as they happen, we can potentially intervene - rewind to a clean state, request clarification, or try a different approach.

## What We Tried

### Setup
- Used DeepSeek-Reasoner API (their reasoning-focused model)
- Built a trace capture system that records every step of the model's reasoning
- Created analyzers to detect failure patterns automatically

### Experiments
Ran 5 FrontierMath-level problems through the system:

1. **sqrt(2) is irrational** - Baseline easy problem. Model solved in 1 step, no issues.

2. **Group theory proof** - "Prove that if every proper subgroup of G has order dividing n/p, then G is cyclic." Model took 4 steps, but spent most of its reasoning questioning whether the problem statement itself was correct. Eventually concluded the problem might be "vacuously true" or misstated.

3. **Prime representation** - "Prove p = a² + 3b² iff p ≡ 1 (mod 3)." This was the most revealing. 37 reasoning steps, 10 detected issues including:
   - 2 unverified assumptions
   - 8 instances of goal drift
   - 3 internal contradictions
   
4. **Series convergence** - 5 steps, clean reasoning.

5. **Polynomial functional equation** - 3 steps, some assumptions flagged.

## What We Found

### Key Insight: Meta-Level Reasoning Dominates

On hard problems, the model doesn't follow a clean mathematical derivation. Instead, it spends most of its effort reasoning *about* the problem:

**What we expected:**
```
hypothesis → derivation → verification → conclusion
```

**What actually happens:**
```
interpretation → hypothesis → derivation → observation → 
revision → meta_observation → reinterpretation → conclusion
```

The model on the group theory problem:
- First tried to interpret what the problem was asking
- Realized the statement might be ambiguous
- Tested multiple interpretations
- Found counterexamples to some interpretations
- Eventually concluded the problem itself might be flawed

This is fundamentally different from standard mathematical reasoning. The model is doing *epistemology* - reasoning about what it knows and doesn't know, what the problem means, whether it's even well-posed.

### Gap in Our Framework

Our initial framework assumed problems are well-posed and reasoning follows a linear path. But hard problems require:

| What We Capture | What We're Missing |
|-----------------|-------------------|
| hypothesis | interpretation |
| derivation | observation |
| verification | meta_observation |
| counterexample | reinterpretation |
| revision | conclusion |

The missing pieces are all about *meta-level* reasoning - reasoning about the reasoning itself.

### Two Levels of Integrity Checks Needed

**Object-level checks (what we built):**
- Is this derivation valid?
- Are the premises established?
- Are there contradictions?

**Meta-level checks (what we need):**
- Is the current interpretation consistent?
- Has the model flagged problem ambiguity?
- Are alternative interpretations being tracked?
- When the model says "this problem is flawed" - is that a valid conclusion or is it giving up?

### Failure Patterns Observed

From the prime representation problem (37 steps, 10 issues):

1. **Assumption chains** - Model makes assumption at step 2, builds on it through steps 4, 10, 12, 26, 27, 34. If step 2 is wrong, everything collapses.

2. **Goal drift** - By step 13, the reasoning had minimal connection to the original problem. Detected again at steps 16, 21, 23, 24, 29, 32, 33.

3. **Internal contradictions** - Steps 12 and 26 contradict each other. Steps 14 and 26 contradict. Steps 24 and 26 contradict. The model didn't notice.

4. **Uncertainty ignored** - Model expressed uncertainty 10 times but kept going anyway.

## What We Have to Do Next

### Immediate (Day 2-3)
1. **Redesign the reasoning structure** to capture meta-level reasoning:
   - Add interpretation tracking
   - Add meta_observation type
   - Track which interpretation is "active"
   - Flag when model questions problem validity

2. **Implement interpretation consistency checking**:
   - When model switches interpretations, flag it
   - Track assumptions tied to each interpretation
   - Invalidate derivations when interpretation changes

### Short-term (Week 1-2)
3. **Build rewind mechanism**:
   - When contradiction detected, identify clean rewind point
   - Preserve valid reasoning, discard contaminated steps
   - Re-prompt model from clean state

4. **Collect more traces** (target: 20-50):
   - Need statistical significance
   - Diverse problem types
   - Both successes and failures

### Medium-term (Week 3-4)
5. **Test intervention strategies**:
   - When goal drift detected, re-anchor to original problem
   - When assumption chain detected, request justification
   - When uncertainty high, request model to acknowledge limits

6. **Measure improvement**:
   - Does intervention increase solve rate?
   - Does it reduce reasoning steps?
   - Does it catch errors before they propagate?

## Current Project Structure

```
├── reasoning_integrity.py      # Core trace capture
├── postmortem_analyzer.py      # Failure pattern detection  
├── aggregate_patterns.py       # Cross-trace analysis
├── annotated_trace_analysis.py # Structure gap analysis (today's finding)
├── structured_reasoning_format.py # Proposed new format
├── run_experiment.py           # Entry point
├── view_trace.py               # Trace viewer
├── config.json                 # API config (DeepSeek key)
├── frontiermath_problems.json  # Problem library
├── traces/                     # Captured traces (5 so far)
└── docs/
    └── day1_findings.md        # This document
```

## Raw Data

All traces are in `traces/` folder as JSON files. Most interesting is `trace_1770288705.json` - the prime representation problem with 37 steps and 10 detected issues. This trace shows the full complexity of how the model struggles with a hard problem.
