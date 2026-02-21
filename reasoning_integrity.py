"""
Reasoning Integrity Layer - Experimental Framework
Captures and analyzes LLM reasoning traces to identify systematic failure patterns.
"""

import json
import logging
import time
from openai import OpenAI
from dataclasses import dataclass, asdict, field
from typing import Optional, Any, List, Dict
from enum import Enum
from trajectory_monitor import ReasoningTrajectoryMonitor

logger = logging.getLogger(__name__)


class EpistemicStatus(Enum):
    """Tags for the epistemic status of statements in reasoning."""
    ASSUMPTION = "assumption"
    DERIVED = "derived"
    VERIFIED = "verified"
    EXTERNAL_FACT = "external_fact"
    UNCERTAIN = "uncertain"


class FailureCategory(Enum):
    """Known categories of reasoning failures."""
    UNVERIFIED_ASSUMPTION = "unverified_assumption"
    INTERNAL_CONTRADICTION = "internal_contradiction"
    GOAL_DRIFT = "goal_drift"
    UNCERTAINTY_IGNORANCE = "uncertainty_ignorance"
    ERROR_PROPAGATION = "error_propagation"


@dataclass
class ReasoningTurn:
    """A single step in the model's reasoning process."""
    step_id: int
    prompt_given: str
    raw_completion: str
    extracted_thought: str
    extracted_action: Optional[str] = None
    tool_output: Optional[Any] = None
    final_answer_candidate: Optional[str] = None
    epistemic_tags: List[str] = field(default_factory=list)
    detected_issues: List[Dict[str, str]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    # Trajectory dynamics (RQA-inspired)
    stall_score: float = 0.0
    stall_detected: bool = False
    trajectory_metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryStallEvent:
    """
    Emitted when the trajectory monitor detects a laminar (stalling) regime.

    This is the structured event contd can journal, act on, and aggregate:
      - stall_score / laminarity / determinism: severity of the stall
      - rewind_point: step to roll back to before branching
      - timestamp: wall-clock time of detection
    """
    step_id: int
    stall_score: float
    laminarity: float
    determinism: float
    rewind_point: Optional[int]
    timestamp: float = field(default_factory=time.time)


@dataclass
class ReasoningTrace:
    """Complete trace of a reasoning session with metadata."""
    problem: str
    model: str
    turns: List[ReasoningTurn]
    final_answer: Optional[str]
    success: bool
    failure_category: Optional[FailureCategory] = None
    first_deviation_step: Optional[int] = None
    rewind_point: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReasoningIntegrityExperiment:
    """Runs problems and captures full reasoning traces with integrity checks."""
    
    def __init__(self, model: str = "deepseek-chat", api_key: str = None, base_url: str = None):
        self.model = model
        self.client = OpenAI(
            api_key=api_key or "your-deepseek-api-key",
            base_url=base_url or "https://api.deepseek.com/v1"
        )
        self.trace: List[ReasoningTurn] = []
        self.conversation_history = []
        self.derived_facts = []  # For consistency checking
        self.original_goal = None
        self.trajectory_monitor = ReasoningTrajectoryMonitor()
        self.stall_events: List[TrajectoryStallEvent] = []
    
    def _call_model(self, prompt: str) -> str:
        """Calls the LLM API and returns the text completion."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=1.0  # DeepSeek reasoning models work best at temperature 1.0
            )
            
            message = response.choices[0].message
            
            # DeepSeek reasoning models may include reasoning_content
            if hasattr(message, 'reasoning_content') and message.reasoning_content:
                # Combine reasoning and final answer
                reasoning = message.reasoning_content
                content = message.content or ""
                return f"[REASONING]\n{reasoning}\n\n[ANSWER]\n{content}"
            
            return message.content
        except Exception as e:
            return f"API Error: {e}"
    
    def _parse_completion(self, completion: str) -> tuple:
        """Separates thought, action, and final answer from model output."""
        thought = completion
        action = None
        final_answer = None
        
        # Handle DeepSeek reasoning format
        if "[REASONING]" in completion and "[ANSWER]" in completion:
            parts = completion.split("[ANSWER]")
            thought = parts[0].replace("[REASONING]", "").strip()
            answer_section = parts[1].strip()
            
            # Check if answer section has code
            if "```python" in answer_section:
                code_parts = answer_section.split("```python")
                final_answer = code_parts[0].strip()
                action = "```python\n" + code_parts[1].split("```")[0] + "\n```"
            else:
                final_answer = answer_section
        
        # Look for code blocks in standard format
        elif "```python" in completion:
            parts = completion.split("```python")
            thought = parts[0]
            code_part = parts[1].split("```")[0]
            action = f"```python\n{code_part}\n```"
        
        # Look for explicit final answer
        elif "Final Answer:" in completion:
            parts = completion.split("Final Answer:")
            thought = parts[0]
            final_answer = parts[1].strip()
        
        return thought.strip(), action, final_answer
    
    def _split_reasoning_into_steps(self, reasoning_text: str) -> List[str]:
        """
        Splits DeepSeek's internal reasoning into logical steps.
        DeepSeek-Reasoner returns all reasoning at once, but we can parse it into steps.
        """
        steps = []
        
        # Split by common reasoning markers
        markers = [
            "\n\nStep ", "\nStep ", 
            "\n\n1.", "\n\n2.", "\n\n3.",
            "\n\nFirst,", "\n\nSecond,", "\n\nThird,",
            "\n\nNext,", "\n\nThen,", "\n\nFinally,",
            "\n\nNow,", "\n\nSo,", "\n\nThus,"
        ]
        
        current_step = reasoning_text
        for marker in markers:
            if marker in current_step:
                parts = current_step.split(marker)
                if len(parts) > 1:
                    steps.append(parts[0].strip())
                    # Rejoin remaining parts with marker
                    current_step = marker.join(parts[1:])
        
        # Add the last part
        if current_step.strip():
            steps.append(current_step.strip())
        
        # If no clear steps found, split by paragraphs
        if len(steps) <= 1:
            paragraphs = reasoning_text.split("\n\n")
            steps = [p.strip() for p in paragraphs if p.strip() and len(p.strip()) > 20]
        
        return steps if steps else [reasoning_text]
    
    def _tag_epistemic_status(self, thought: str) -> List[str]:
        """Identifies epistemic markers in the reasoning text."""
        tags = []
        
        # Assumption markers
        if any(marker in thought.lower() for marker in 
               ["assume", "let's say", "suppose", "without loss of generality"]):
            tags.append(EpistemicStatus.ASSUMPTION.value)
        
        # Derivation markers
        if any(marker in thought.lower() for marker in 
               ["therefore", "thus", "hence", "it follows", "we can conclude"]):
            tags.append(EpistemicStatus.DERIVED.value)
        
        # Uncertainty markers
        if any(marker in thought.lower() for marker in 
               ["might", "could", "possibly", "perhaps", "unclear", "uncertain"]):
            tags.append(EpistemicStatus.UNCERTAIN.value)
        
        return tags
    
    def _detect_issues(self, turn: ReasoningTurn) -> List[Dict[str, str]]:
        """Runs integrity checks on the current reasoning step."""
        issues = []
        
        # Check for unverified assumptions
        if EpistemicStatus.ASSUMPTION.value in turn.epistemic_tags:
            if not any(marker in turn.extracted_thought.lower() for marker in 
                      ["because", "since", "given that"]):
                issues.append({
                    "type": FailureCategory.UNVERIFIED_ASSUMPTION.value,
                    "description": "Assumption made without justification"
                })
        
        # Check for goal drift
        if self.original_goal and len(self.trace) > 3:
            goal_keywords = set(self.original_goal.lower().split())
            recent_keywords = set(turn.extracted_thought.lower().split())
            overlap = len(goal_keywords & recent_keywords) / len(goal_keywords)
            if overlap < 0.1:  # Less than 10% keyword overlap
                issues.append({
                    "type": FailureCategory.GOAL_DRIFT.value,
                    "description": "Reasoning may have drifted from original goal"
                })
        
        # Check for error propagation
        if turn.tool_output and isinstance(turn.tool_output, str):
            if any(err in str(turn.tool_output).lower() for err in 
                   ["error", "nan", "none", "null", "undefined"]):
                issues.append({
                    "type": FailureCategory.ERROR_PROPAGATION.value,
                    "description": "Tool output contains error or invalid value"
                })
        
        return issues
    
    def _execute_code_safely(self, code: str) -> Any:
        """Executes Python code in a controlled manner."""
        try:
            # Remove markdown code fences
            code = code.replace("```python", "").replace("```", "").strip()
            
            # Create isolated namespace
            local_vars = {}
            exec(code, {"__builtins__": __builtins__}, local_vars)
            
            # Return the 'result' variable if it exists
            return local_vars.get('result', 'Code executed successfully')
        except Exception as e:
            return f"Execution Error: {type(e).__name__}: {str(e)}"
    
    def run_problem(self, problem: str, max_steps: int = 10) -> ReasoningTrace:
        """Executes the problem-solving session and records the trace."""
        print(f"\n{'='*60}")
        print(f"Running problem: {problem[:100]}...")
        print(f"{'='*60}\n")
        
        self.original_goal = problem
        
        # For DeepSeek-Reasoner, we get all reasoning in one API call
        print(f"Calling DeepSeek-Reasoner (this may take a while for hard problems)...")
        
        raw_output = self._call_model(problem)
        
        # Check if we got reasoning content
        if "[REASONING]" in raw_output:
            print(f"✓ Reasoning captured")
            
            # Split reasoning into internal steps
            parts = raw_output.split("[ANSWER]")
            reasoning_text = parts[0].replace("[REASONING]", "").strip()
            answer_text = parts[1].strip() if len(parts) > 1 else ""
            
            # Parse reasoning into logical steps
            reasoning_steps = self._split_reasoning_into_steps(reasoning_text)
            print(f"✓ Parsed {len(reasoning_steps)} reasoning steps")
            
            # Create a turn for each reasoning step
            for i, step_text in enumerate(reasoning_steps, 1):
                print(f"  Analyzing step {i}/{len(reasoning_steps)}...")
                
                # Tag epistemic status
                epistemic_tags = self._tag_epistemic_status(step_text)
                
                # Create turn
                turn = ReasoningTurn(
                    step_id=i,
                    prompt_given=problem if i == 1 else f"Continue from step {i-1}",
                    raw_completion=step_text,
                    extracted_thought=step_text,
                    extracted_action=None,
                    tool_output=None,
                    final_answer_candidate=None,
                    epistemic_tags=epistemic_tags
                )

                # Detect issues
                turn.detected_issues = self._detect_issues(turn)
                if turn.detected_issues:
                    print(f"    ⚠️  Issues: {[i['type'] for i in turn.detected_issues]}")

                # Trajectory dynamics: monitor hidden-state proxy per step
                traj_metrics = self.trajectory_monitor.add_step(step_text)
                turn.stall_score = traj_metrics["stall_score"]
                turn.stall_detected = traj_metrics["is_stalling"]
                turn.trajectory_metrics = traj_metrics
                if turn.stall_detected:
                    event = TrajectoryStallEvent(
                        step_id=turn.step_id,
                        stall_score=turn.stall_score,
                        laminarity=traj_metrics["laminarity"],
                        determinism=traj_metrics["determinism"],
                        rewind_point=traj_metrics["rewind_point"],
                    )
                    self.stall_events.append(event)
                    logger.warning(
                        "Laminar regime at step %d (stall_score=%.3f, LAM=%.3f, DET=%.3f) "
                        "— suggested rewind: step %s",
                        turn.step_id, turn.stall_score,
                        traj_metrics["laminarity"], traj_metrics["determinism"],
                        traj_metrics["rewind_point"],
                    )

                self.trace.append(turn)
            
            # Add final answer as last step
            if answer_text:
                final_turn = ReasoningTurn(
                    step_id=len(reasoning_steps) + 1,
                    prompt_given="Final answer",
                    raw_completion=answer_text,
                    extracted_thought="Final answer formulation",
                    extracted_action=None,
                    tool_output=None,
                    final_answer_candidate=answer_text,
                    epistemic_tags=[]
                )
                self.trace.append(final_turn)
                print(f"\n✓ Final answer provided at step {len(self.trace)}")
            
            final_answer = answer_text
            success = bool(answer_text)
        
        else:
            # Fallback: treat as single step
            print(f"⚠️  No structured reasoning found, treating as single response")
            
            thought, action, final_answer = self._parse_completion(raw_output)
            epistemic_tags = self._tag_epistemic_status(thought)
            
            turn = ReasoningTurn(
                step_id=1,
                prompt_given=problem,
                raw_completion=raw_output,
                extracted_thought=thought,
                extracted_action=action,
                tool_output=None,
                final_answer_candidate=final_answer,
                epistemic_tags=epistemic_tags
            )
            
            turn.detected_issues = self._detect_issues(turn)
            self.trace.append(turn)
            success = bool(final_answer)
        
        # Collect trajectory summary from monitor
        traj_summary = self.trajectory_monitor.get_trajectory_summary()

        # Create trace object
        trace = ReasoningTrace(
            problem=problem,
            model=self.model,
            turns=self.trace,
            final_answer=final_answer,
            success=success,
            rewind_point=traj_summary.get("suggested_rewind_point"),
            metadata={
                "total_steps": len(self.trace),
                "total_issues": sum(len(t.detected_issues) for t in self.trace),
                "reasoning_captured": "[REASONING]" in raw_output,
                "trajectory": traj_summary,
            }
        )
        
        return trace
    
    def save_trace(self, trace: ReasoningTrace, filename: str = None) -> str:
        """Saves the reasoning trace to a JSON file."""
        if filename is None:
            filename = f"trace_{int(time.time())}.json"
        
        trace_dict = {
            "problem": trace.problem,
            "model": trace.model,
            "final_answer": trace.final_answer,
            "success": trace.success,
            "metadata": trace.metadata,
            "stall_events": [asdict(e) for e in self.stall_events],
            "turns": [asdict(turn) for turn in trace.turns],
        }
        
        with open(filename, 'w') as f:
            json.dump(trace_dict, f, indent=2, default=str)
        
        print(f"\n✓ Trace saved to {filename}")
        return filename


def analyze_trace(trace_file: str) -> Dict[str, Any]:
    """Performs post-mortem analysis on a saved trace."""
    with open(trace_file, 'r') as f:
        data = json.load(f)
    
    analysis = {
        "total_steps": len(data["turns"]),
        "issues_by_type": {},
        "first_issue_step": None,
        "epistemic_breakdown": {}
    }
    
    for turn in data["turns"]:
        # Count issues by type
        for issue in turn.get("detected_issues", []):
            issue_type = issue["type"]
            analysis["issues_by_type"][issue_type] = \
                analysis["issues_by_type"].get(issue_type, 0) + 1
            
            if analysis["first_issue_step"] is None:
                analysis["first_issue_step"] = turn["step_id"]
        
        # Count epistemic tags
        for tag in turn.get("epistemic_tags", []):
            analysis["epistemic_breakdown"][tag] = \
                analysis["epistemic_breakdown"].get(tag, 0) + 1
    
    return analysis


if __name__ == "__main__":
    # Example usage
    test_problem = """
Prove or find a counterexample: For all integers n > 1, n^2 - n + 41 is prime.
Provide step-by-step reasoning. You can write Python code to test examples.
"""
    
    experiment = ReasoningIntegrityExperiment(model="deepseek-chat")
    trace = experiment.run_problem(test_problem.strip())
    filename = experiment.save_trace(trace)
    
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)
    analysis = analyze_trace(filename)
    print(json.dumps(analysis, indent=2))
