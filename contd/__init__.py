"""
contd — durable search for LLM reasoning.

Package layout:
  contd.events           — typed journal event dataclasses
  contd.telemetry        — trajectory monitoring (re-exports from root module)
  contd.policies         — branching strategies for stall intervention
  contd.runtime          — TrajectoryGuard middleware + BranchExecutor
"""
