"""
Pattern Aggregator - Analyzes multiple reasoning traces to find meta-patterns.
Usage: python aggregate_patterns.py [traces_directory]
"""

import json
import os
import sys
from collections import defaultdict, Counter
from typing import List, Dict, Any
import glob


class PatternAggregator:
    """Aggregates patterns across multiple reasoning traces."""
    
    def __init__(self, traces_dir: str = "."):
        self.traces_dir = traces_dir
        self.traces = []
        self.load_traces()
    
    def load_traces(self):
        """Load all trace files from directory."""
        pattern = os.path.join(self.traces_dir, "trace_*.json")
        trace_files = glob.glob(pattern)
        
        print(f"Found {len(trace_files)} trace files")
        
        for trace_file in trace_files:
            try:
                with open(trace_file, 'r') as f:
                    trace = json.load(f)
                    trace['filename'] = os.path.basename(trace_file)
                    self.traces.append(trace)
            except Exception as e:
                print(f"Error loading {trace_file}: {e}")
        
        print(f"Successfully loaded {len(self.traces)} traces\n")
    
    def analyze_failure_distribution(self) -> Dict[str, Any]:
        """Analyzes distribution of failure types across all traces."""
        failure_counts = Counter()
        failures_by_trace = []
        
        for trace in self.traces:
            trace_failures = []
            for turn in trace.get('turns', []):
                for issue in turn.get('detected_issues', []):
                    failure_type = issue['type']
                    failure_counts[failure_type] += 1
                    trace_failures.append(failure_type)
            
            failures_by_trace.append({
                'filename': trace['filename'],
                'problem': trace['problem'][:50] + "...",
                'failures': trace_failures,
                'failure_count': len(trace_failures)
            })
        
        total_failures = sum(failure_counts.values())
        
        return {
            'total_traces': len(self.traces),
            'total_failures': total_failures,
            'failure_distribution': dict(failure_counts),
            'failure_percentages': {
                k: round(v / total_failures * 100, 1) if total_failures > 0 else 0
                for k, v in failure_counts.items()
            },
            'traces_with_failures': sum(1 for t in failures_by_trace if t['failure_count'] > 0),
            'by_trace': failures_by_trace
        }
    
    def analyze_epistemic_patterns(self) -> Dict[str, Any]:
        """Analyzes epistemic status patterns."""
        tag_counts = Counter()
        tag_sequences = []
        
        for trace in self.traces:
            trace_sequence = []
            for turn in trace.get('turns', []):
                tags = turn.get('epistemic_tags', [])
                for tag in tags:
                    tag_counts[tag] += 1
                trace_sequence.extend(tags)
            
            if trace_sequence:
                tag_sequences.append(trace_sequence)
        
        # Find common sequences (bigrams)
        bigrams = Counter()
        for seq in tag_sequences:
            for i in range(len(seq) - 1):
                bigrams[(seq[i], seq[i+1])] += 1
        
        return {
            'tag_distribution': dict(tag_counts),
            'common_sequences': dict(bigrams.most_common(10)),
            'avg_tags_per_trace': round(sum(tag_counts.values()) / len(self.traces), 2) if self.traces else 0
        }
    
    def analyze_temporal_patterns(self) -> Dict[str, Any]:
        """Analyzes when failures occur in the reasoning process."""
        failure_steps = defaultdict(list)
        step_counts = []
        
        for trace in self.traces:
            total_steps = len(trace.get('turns', []))
            step_counts.append(total_steps)
            
            for turn in trace.get('turns', []):
                step_id = turn['step_id']
                for issue in turn.get('detected_issues', []):
                    failure_type = issue['type']
                    # Normalize step to percentage of total
                    normalized_step = (step_id / total_steps * 100) if total_steps > 0 else 0
                    failure_steps[failure_type].append({
                        'absolute_step': step_id,
                        'normalized_step': normalized_step,
                        'total_steps': total_steps
                    })
        
        # Calculate average step for each failure type
        avg_steps = {}
        for failure_type, steps in failure_steps.items():
            if steps:
                avg_abs = sum(s['absolute_step'] for s in steps) / len(steps)
                avg_norm = sum(s['normalized_step'] for s in steps) / len(steps)
                avg_steps[failure_type] = {
                    'avg_absolute_step': round(avg_abs, 1),
                    'avg_normalized_step': round(avg_norm, 1),
                    'occurrences': len(steps)
                }
        
        return {
            'avg_steps_per_trace': round(sum(step_counts) / len(step_counts), 1) if step_counts else 0,
            'min_steps': min(step_counts) if step_counts else 0,
            'max_steps': max(step_counts) if step_counts else 0,
            'failure_timing': avg_steps
        }
    
    def analyze_correlations(self) -> Dict[str, Any]:
        """Analyzes correlations between different failure types."""
        co_occurrences = defaultdict(lambda: defaultdict(int))
        
        for trace in self.traces:
            trace_failures = set()
            for turn in trace.get('turns', []):
                for issue in turn.get('detected_issues', []):
                    trace_failures.add(issue['type'])
            
            # Count co-occurrences
            failures_list = list(trace_failures)
            for i, f1 in enumerate(failures_list):
                for f2 in failures_list[i+1:]:
                    co_occurrences[f1][f2] += 1
                    co_occurrences[f2][f1] += 1
        
        # Convert to regular dict for JSON serialization
        correlations = {}
        for f1, f2_dict in co_occurrences.items():
            correlations[f1] = dict(f2_dict)
        
        return {
            'co_occurrences': correlations,
            'interpretation': self._interpret_correlations(correlations)
        }
    
    def _interpret_correlations(self, correlations: Dict) -> List[str]:
        """Interprets correlation patterns."""
        insights = []
        
        for f1, f2_dict in correlations.items():
            for f2, count in f2_dict.items():
                if count >= 3:  # Significant co-occurrence
                    insights.append(
                        f"{f1} and {f2} co-occur in {count} traces - "
                        f"may indicate causal relationship"
                    )
        
        if not insights:
            insights.append("No strong correlations detected yet - collect more traces")
        
        return insights
    
    def generate_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """Generates recommendations based on aggregate analysis."""
        recommendations = []
        
        failure_dist = analysis['failure_distribution']
        
        # Most common failure
        if failure_dist['failure_distribution']:
            most_common = max(
                failure_dist['failure_distribution'].items(),
                key=lambda x: x[1]
            )
            recommendations.append(
                f"Priority 1: Address '{most_common[0]}' - occurs in "
                f"{failure_dist['failure_percentages'][most_common[0]]}% of failures"
            )
        
        # Early vs late failures
        temporal = analysis['temporal_patterns']
        early_failures = [
            f for f, data in temporal['failure_timing'].items()
            if data['avg_normalized_step'] < 30
        ]
        if early_failures:
            recommendations.append(
                f"Early detection needed: {', '.join(early_failures)} occur "
                f"in first 30% of reasoning"
            )
        
        # Epistemic patterns
        epistemic = analysis['epistemic_patterns']
        if epistemic['tag_distribution'].get('assumption', 0) > epistemic['tag_distribution'].get('derived', 0):
            recommendations.append(
                "High assumption ratio detected - implement assumption verification layer"
            )
        
        # Correlations
        if analysis['correlations']['interpretation']:
            recommendations.append(
                "Detected failure correlations - consider cascade prevention mechanisms"
            )
        
        return recommendations
    
    def generate_report(self) -> str:
        """Generates comprehensive aggregate analysis report."""
        if not self.traces:
            return "No traces found. Please run some experiments first."
        
        analysis = {
            'failure_distribution': self.analyze_failure_distribution(),
            'epistemic_patterns': self.analyze_epistemic_patterns(),
            'temporal_patterns': self.analyze_temporal_patterns(),
            'correlations': self.analyze_correlations()
        }
        
        recommendations = self.generate_recommendations(analysis)
        
        report = f"""
{'='*70}
AGGREGATE PATTERN ANALYSIS REPORT
{'='*70}

DATASET SUMMARY:
  Total Traces Analyzed: {len(self.traces)}
  Traces with Failures: {analysis['failure_distribution']['traces_with_failures']}
  Total Failures Detected: {analysis['failure_distribution']['total_failures']}
  Average Steps per Trace: {analysis['temporal_patterns']['avg_steps_per_trace']}

{'='*70}
FAILURE DISTRIBUTION
{'='*70}
"""
        
        for failure_type, percentage in analysis['failure_distribution']['failure_percentages'].items():
            count = analysis['failure_distribution']['failure_distribution'][failure_type]
            report += f"  {failure_type}: {count} occurrences ({percentage}%)\n"
        
        report += f"""
{'='*70}
EPISTEMIC PATTERNS
{'='*70}
  Tag Distribution: {analysis['epistemic_patterns']['tag_distribution']}
  Average Tags per Trace: {analysis['epistemic_patterns']['avg_tags_per_trace']}

Top Tag Sequences:
"""
        
        for seq, count in list(analysis['epistemic_patterns']['common_sequences'].items())[:5]:
            report += f"  {seq[0]} → {seq[1]}: {count} times\n"
        
        report += f"""
{'='*70}
TEMPORAL PATTERNS (When Failures Occur)
{'='*70}
"""
        
        for failure_type, timing in analysis['temporal_patterns']['failure_timing'].items():
            report += f"""
  {failure_type}:
    Average Step: {timing['avg_absolute_step']} ({timing['avg_normalized_step']}% through reasoning)
    Occurrences: {timing['occurrences']}
"""
        
        report += f"""
{'='*70}
FAILURE CORRELATIONS
{'='*70}
"""
        
        for insight in analysis['correlations']['interpretation']:
            report += f"  • {insight}\n"
        
        report += f"""
{'='*70}
RECOMMENDATIONS FOR INTEGRITY LAYER
{'='*70}
"""
        
        for i, rec in enumerate(recommendations, 1):
            report += f"  {i}. {rec}\n"
        
        report += f"""
{'='*70}
NEXT STEPS
{'='*70}
  1. If < 20 traces: Collect more data for statistical significance
  2. If 20-50 traces: Begin designing detection mechanisms
  3. If 50+ traces: Implement and test integrity layer components

{'='*70}
"""
        
        return report
    
    def save_report(self, filename: str = "aggregate_analysis.txt"):
        """Saves the aggregate report to a file."""
        report = self.generate_report()
        with open(filename, 'w') as f:
            f.write(report)
        print(f"Report saved to {filename}")
        return filename


if __name__ == "__main__":
    traces_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    
    print(f"\n🔍 Analyzing traces in: {traces_dir}\n")
    
    aggregator = PatternAggregator(traces_dir)
    
    if not aggregator.traces:
        print("No trace files found. Run some experiments first:")
        print("  python run_experiment.py \"your problem here\"")
        sys.exit(1)
    
    report = aggregator.generate_report()
    print(report)
    
    aggregator.save_report()
