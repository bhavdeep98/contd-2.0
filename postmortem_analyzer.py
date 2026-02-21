"""
Post-Mortem Analysis Tool for Reasoning Traces
Identifies failure patterns and suggests rewind points.
"""

import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class FailurePattern:
    """Represents a detected failure pattern in reasoning."""
    category: str
    first_occurrence_step: int
    description: str
    affected_steps: List[int]
    suggested_rewind_point: int
    detection_confidence: float


class PostMortemAnalyzer:
    """Analyzes reasoning traces to identify systematic failure patterns."""
    
    def __init__(self, trace_file: str):
        with open(trace_file, 'r') as f:
            self.trace_data = json.load(f)
        self.turns = self.trace_data["turns"]
        self.patterns: List[FailurePattern] = []
    
    def analyze(self) -> Dict[str, Any]:
        """Performs comprehensive post-mortem analysis."""
        return {
            "summary": self._generate_summary(),
            "failure_patterns": self._detect_failure_patterns(),
            "epistemic_analysis": self._analyze_epistemic_status(),
            "consistency_check": self._check_consistency(),
            "goal_tracking": self._track_goal_adherence(),
            "trajectory_dynamics": self._analyze_trajectory_dynamics(),
            "recommendations": self._generate_recommendations()
        }
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generates high-level summary of the trace."""
        total_issues = sum(len(t.get("detected_issues", [])) for t in self.turns)
        
        return {
            "problem": self.trace_data["problem"][:100] + "...",
            "total_steps": len(self.turns),
            "success": self.trace_data["success"],
            "final_answer": self.trace_data.get("final_answer"),
            "total_issues_detected": total_issues,
            "code_executions": sum(1 for t in self.turns if t.get("extracted_action"))
        }
    
    def _detect_failure_patterns(self) -> List[Dict[str, Any]]:
        """Identifies specific failure patterns in the reasoning trace."""
        patterns = []
        
        # Pattern 1: Unverified Assumption Chain
        assumption_steps = [
            t["step_id"] for t in self.turns 
            if "assumption" in t.get("epistemic_tags", [])
        ]
        if len(assumption_steps) >= 2:
            patterns.append({
                "type": "assumption_chain",
                "severity": "high",
                "steps": assumption_steps,
                "description": f"Multiple assumptions made at steps {assumption_steps}",
                "rewind_point": assumption_steps[0],
                "detection_strategy": "Track epistemic tags for assumption markers"
            })
        
        # Pattern 2: Error Propagation
        error_steps = []
        for i, turn in enumerate(self.turns):
            if turn.get("tool_output") and isinstance(turn["tool_output"], str):
                if "error" in turn["tool_output"].lower():
                    error_steps.append(turn["step_id"])
                    # Check if subsequent steps use this error
                    if i + 1 < len(self.turns):
                        patterns.append({
                            "type": "error_propagation",
                            "severity": "critical",
                            "steps": [turn["step_id"], self.turns[i+1]["step_id"]],
                            "description": f"Error at step {turn['step_id']} may propagate",
                            "rewind_point": turn["step_id"],
                            "detection_strategy": "Validate tool outputs immediately"
                        })
        
        # Pattern 3: Goal Drift
        goal_keywords = set(self.trace_data["problem"].lower().split())
        for i, turn in enumerate(self.turns[3:], start=3):  # Check after step 3
            thought_keywords = set(turn["extracted_thought"].lower().split())
            overlap = len(goal_keywords & thought_keywords) / max(len(goal_keywords), 1)
            
            if overlap < 0.05:  # Very low overlap
                patterns.append({
                    "type": "goal_drift",
                    "severity": "medium",
                    "steps": [turn["step_id"]],
                    "description": f"Reasoning at step {turn['step_id']} shows minimal connection to original goal",
                    "rewind_point": max(1, turn["step_id"] - 2),
                    "detection_strategy": "Maintain goal keyword tracking and periodically re-anchor"
                })
                break  # Only report first drift
        
        # Pattern 4: Contradiction Detection (simplified)
        derived_statements = []
        for turn in self.turns:
            if "derived" in turn.get("epistemic_tags", []):
                derived_statements.append({
                    "step": turn["step_id"],
                    "text": turn["extracted_thought"]
                })
        
        # Check for obvious contradictions (e.g., "is prime" vs "is not prime")
        for i, stmt1 in enumerate(derived_statements):
            for stmt2 in derived_statements[i+1:]:
                if self._check_contradiction(stmt1["text"], stmt2["text"]):
                    patterns.append({
                        "type": "internal_contradiction",
                        "severity": "critical",
                        "steps": [stmt1["step"], stmt2["step"]],
                        "description": f"Potential contradiction between steps {stmt1['step']} and {stmt2['step']}",
                        "rewind_point": stmt1["step"],
                        "detection_strategy": "Maintain knowledge graph of derived facts"
                    })
        
        return patterns
    
    def _check_contradiction(self, text1: str, text2: str) -> bool:
        """Simple heuristic to detect contradictions."""
        # Look for negation patterns
        positive_markers = ["is", "must be", "equals", "true"]
        negative_markers = ["is not", "cannot be", "not equal", "false"]
        
        has_positive_1 = any(m in text1.lower() for m in positive_markers)
        has_negative_2 = any(m in text2.lower() for m in negative_markers)
        
        # Very simplified - real implementation would use NLP
        return has_positive_1 and has_negative_2
    
    def _analyze_epistemic_status(self) -> Dict[str, Any]:
        """Analyzes the distribution of epistemic statuses."""
        tag_counts = defaultdict(int)
        tag_by_step = []
        
        for turn in self.turns:
            tags = turn.get("epistemic_tags", [])
            for tag in tags:
                tag_counts[tag] += 1
            tag_by_step.append({
                "step": turn["step_id"],
                "tags": tags
            })
        
        return {
            "tag_distribution": dict(tag_counts),
            "tag_timeline": tag_by_step,
            "analysis": self._interpret_epistemic_distribution(tag_counts)
        }
    
    def _interpret_epistemic_distribution(self, tag_counts: Dict[str, int]) -> str:
        """Provides interpretation of epistemic tag distribution."""
        total = sum(tag_counts.values())
        if total == 0:
            return "No epistemic markers detected - reasoning may lack explicit justification."
        
        assumption_ratio = tag_counts.get("assumption", 0) / total
        derived_ratio = tag_counts.get("derived", 0) / total
        
        if assumption_ratio > 0.5:
            return "High assumption ratio - many claims lack verification."
        elif derived_ratio > 0.6:
            return "Strong derivation chain - reasoning appears well-justified."
        else:
            return "Mixed epistemic status - review individual steps for rigor."
    
    def _check_consistency(self) -> Dict[str, Any]:
        """Checks for internal consistency in the reasoning."""
        issues = []
        
        # Check if tool outputs are used correctly
        for i, turn in enumerate(self.turns):
            if turn.get("tool_output"):
                # Check if next step references this output
                if i + 1 < len(self.turns):
                    next_thought = self.turns[i+1]["extracted_thought"]
                    if "error" in str(turn["tool_output"]).lower():
                        if "error" not in next_thought.lower():
                            issues.append({
                                "type": "ignored_error",
                                "step": turn["step_id"],
                                "description": "Tool error not acknowledged in subsequent reasoning"
                            })
        
        return {
            "consistency_issues": issues,
            "is_consistent": len(issues) == 0
        }
    
    def _track_goal_adherence(self) -> Dict[str, Any]:
        """Tracks how well reasoning stays aligned with the original goal."""
        goal = self.trace_data["problem"]
        goal_keywords = set(goal.lower().split())
        
        adherence_by_step = []
        for turn in self.turns:
            thought_keywords = set(turn["extracted_thought"].lower().split())
            overlap = len(goal_keywords & thought_keywords) / max(len(goal_keywords), 1)
            adherence_by_step.append({
                "step": turn["step_id"],
                "overlap_score": round(overlap, 3)
            })
        
        avg_adherence = sum(s["overlap_score"] for s in adherence_by_step) / len(adherence_by_step)
        
        return {
            "average_goal_adherence": round(avg_adherence, 3),
            "adherence_timeline": adherence_by_step,
            "interpretation": "Strong" if avg_adherence > 0.15 else "Weak" if avg_adherence < 0.08 else "Moderate"
        }
    
    def _analyze_trajectory_dynamics(self) -> Dict[str, Any]:
        """
        Analyzes reasoning trajectory dynamics from RQA-inspired metrics
        stored per turn during execution.

        Interprets:
          - LAM (Laminarity): fraction of consecutive step-pairs that are
            semantically near-identical — high LAM = stalling
          - DET (Determinism): mean pairwise similarity across all steps —
            high DET = reasoning is looping rather than exploring
          - stall_onset_step: where laminar regime first appeared
          - suggested_rewind_point: where to roll back to escape the stall
        """
        # Pull trajectory summary from trace metadata if present
        traj_meta = self.trace_data.get("metadata", {}).get("trajectory", {})

        # Fall back to computing from per-turn metrics if summary is absent
        stall_scores = traj_meta.get("stall_scores") or [
            t.get("trajectory_metrics", {}).get("stall_score", 0.0)
            for t in self.turns
            if t.get("trajectory_metrics")
        ]
        stall_detected_steps = [
            t["step_id"]
            for t in self.turns
            if t.get("stall_detected", False)
        ]

        laminarity = traj_meta.get("laminarity", 0.0)
        determinism = traj_meta.get("determinism", 0.0)
        stall_onset = traj_meta.get("stall_onset_step")
        rewind_point = traj_meta.get("suggested_rewind_point")
        peak_stall = traj_meta.get("peak_stall_score", max(stall_scores) if stall_scores else 0.0)
        avg_stall = traj_meta.get(
            "avg_stall_score",
            sum(stall_scores) / len(stall_scores) if stall_scores else 0.0,
        )

        # Interpret regime
        if laminarity > 0.6:
            regime = "laminar"
            regime_description = (
                "High laminarity: reasoning remained in a localized semantic region "
                "for many consecutive steps — classic stalling behaviour."
            )
        elif laminarity > 0.35:
            regime = "transitional"
            regime_description = (
                "Moderate laminarity: some stalling detected but reasoning still "
                "showed signs of progression."
            )
        else:
            regime = "exploratory"
            regime_description = (
                "Low laminarity: reasoning trajectory moved through diverse "
                "regions of representation space — active exploration."
            )

        det_interpretation = (
            "Reasoning exhibits strong structural loops (DET > 0.6) — "
            "model may be cycling through the same sub-problems."
            if determinism > 0.6
            else "Reasoning structure appears varied."
        )

        return {
            "laminarity": round(laminarity, 4),
            "determinism": round(determinism, 4),
            "peak_stall_score": round(peak_stall, 4),
            "avg_stall_score": round(avg_stall, 4),
            "stall_onset_step": stall_onset,
            "suggested_rewind_point": rewind_point,
            "stall_detected_steps": stall_detected_steps,
            "regime": regime,
            "regime_description": regime_description,
            "det_interpretation": det_interpretation,
        }

    def _generate_recommendations(self) -> List[str]:
        """Generates actionable recommendations based on analysis."""
        recommendations = []
        
        # Based on failure patterns
        patterns = self._detect_failure_patterns()
        if any(p["type"] == "assumption_chain" for p in patterns):
            recommendations.append(
                "Implement assumption verification: Require explicit justification for each assumption."
            )
        
        if any(p["type"] == "error_propagation" for p in patterns):
            recommendations.append(
                "Add tool output validation: Halt reasoning when tool errors occur."
            )
        
        if any(p["type"] == "goal_drift" for p in patterns):
            recommendations.append(
                "Implement goal re-anchoring: Periodically re-inject the original problem statement."
            )
        
        # Based on epistemic analysis
        epistemic = self._analyze_epistemic_status()
        if "lack verification" in epistemic["analysis"]:
            recommendations.append(
                "Increase epistemic rigor: Tag all claims with their justification source."
            )
        
        # Based on trajectory dynamics
        traj = self._analyze_trajectory_dynamics()
        if traj["regime"] == "laminar":
            rewind = traj["suggested_rewind_point"]
            onset = traj["stall_onset_step"]
            recommendations.append(
                f"Laminar regime detected (LAM={traj['laminarity']:.2f}): reasoning stalled "
                f"from step {onset}. Consider rolling back to step {rewind} and branching "
                f"to an alternate reasoning path before committing further state."
            )
        if traj["determinism"] > 0.6:
            recommendations.append(
                f"High determinism (DET={traj['determinism']:.2f}): reasoning structure shows "
                f"repeated loops. Inject a diversity-forcing prompt or increase sampling "
                f"temperature to escape the attractor."
            )

        if not recommendations:
            recommendations.append("No critical issues detected. Continue monitoring for edge cases.")

        return recommendations
    
    def generate_report(self, output_file: str = None) -> str:
        """Generates a comprehensive post-mortem report."""
        analysis = self.analyze()
        
        report = f"""
{'='*70}
REASONING INTEGRITY POST-MORTEM REPORT
{'='*70}

PROBLEM: {analysis['summary']['problem']}

SUMMARY:
  Total Steps: {analysis['summary']['total_steps']}
  Success: {analysis['summary']['success']}
  Issues Detected: {analysis['summary']['total_issues_detected']}
  Code Executions: {analysis['summary']['code_executions']}

{'='*70}
FAILURE PATTERNS DETECTED: {len(analysis['failure_patterns'])}
{'='*70}
"""
        
        for i, pattern in enumerate(analysis['failure_patterns'], 1):
            report += f"""
Pattern {i}: {pattern['type'].upper()}
  Severity: {pattern['severity']}
  Affected Steps: {pattern['steps']}
  Description: {pattern['description']}
  Suggested Rewind Point: Step {pattern['rewind_point']}
  Detection Strategy: {pattern['detection_strategy']}
"""
        
        traj = analysis['trajectory_dynamics']
        report += f"""
{'='*70}
REASONING TRAJECTORY DYNAMICS (RQA-inspired)
{'='*70}
  Regime:              {traj['regime'].upper()}
  Laminarity (LAM):    {traj['laminarity']}   (fraction of consecutive steps that stall)
  Determinism (DET):   {traj['determinism']}   (mean pairwise similarity — loop indicator)
  Peak Stall Score:    {traj['peak_stall_score']}
  Avg Stall Score:     {traj['avg_stall_score']}
  Stall Onset Step:    {traj['stall_onset_step']}
  Suggested Rewind:    Step {traj['suggested_rewind_point']}
  Stall Flagged Steps: {traj['stall_detected_steps']}

  {traj['regime_description']}
  {traj['det_interpretation']}

{'='*70}
EPISTEMIC ANALYSIS
{'='*70}
  Tag Distribution: {analysis['epistemic_analysis']['tag_distribution']}
  Interpretation: {analysis['epistemic_analysis']['analysis']}

{'='*70}
GOAL ADHERENCE
{'='*70}
  Average Adherence Score: {analysis['goal_tracking']['average_goal_adherence']}
  Interpretation: {analysis['goal_tracking']['interpretation']}

{'='*70}
RECOMMENDATIONS
{'='*70}
"""
        
        for i, rec in enumerate(analysis['recommendations'], 1):
            report += f"  {i}. {rec}\n"
        
        report += f"\n{'='*70}\n"
        
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"Report saved to {output_file}")
        
        return report


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python postmortem_analyzer.py <trace_file.json>")
        sys.exit(1)
    
    trace_file = sys.argv[1]
    analyzer = PostMortemAnalyzer(trace_file)
    report = analyzer.generate_report(f"postmortem_{trace_file.replace('.json', '.txt')}")
    print(report)
