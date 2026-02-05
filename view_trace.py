"""
Simple trace viewer - Shows what the model thought and did
Usage: python view_trace.py trace_1770286319.json
"""

import json
import sys
from pathlib import Path


def view_trace(trace_file):
    """Display trace in human-readable format."""
    
    with open(trace_file, 'r', encoding='utf-8') as f:
        trace = json.load(f)
    
    print("\n" + "="*70)
    print("🔍 REASONING TRACE VIEWER")
    print("="*70)
    
    print(f"\n📝 PROBLEM:")
    print(f"  {trace['problem']}\n")
    
    print(f"🤖 MODEL: {trace['model']}")
    print(f"✅ SUCCESS: {trace['success']}")
    print(f"📊 METADATA: {trace['metadata']}\n")
    
    print("="*70)
    print("🧠 REASONING STEPS")
    print("="*70)
    
    for turn in trace['turns']:
        print(f"\n{'─'*70}")
        print(f"STEP {turn['step_id']}")
        print(f"{'─'*70}")
        
        # Show what the model thought
        print(f"\n💭 THOUGHT:")
        thought = turn['extracted_thought']
        if len(thought) > 500:
            print(f"  {thought[:500]}...")
            print(f"  [... {len(thought) - 500} more characters]")
        else:
            print(f"  {thought}")
        
        # Show epistemic tags
        if turn.get('epistemic_tags'):
            print(f"\n🏷️  EPISTEMIC TAGS: {', '.join(turn['epistemic_tags'])}")
        
        # Show detected issues
        if turn.get('detected_issues'):
            print(f"\n⚠️  ISSUES DETECTED:")
            for issue in turn['detected_issues']:
                print(f"    • {issue['type']}: {issue['description']}")
        
        # Show actions (code execution)
        if turn.get('extracted_action'):
            print(f"\n⚡ ACTION (Code):")
            print(f"  {turn['extracted_action'][:200]}...")
        
        # Show tool output
        if turn.get('tool_output'):
            print(f"\n🔧 TOOL OUTPUT:")
            print(f"  {turn['tool_output']}")
        
        # Show final answer candidate
        if turn.get('final_answer_candidate'):
            print(f"\n✓ FINAL ANSWER:")
            answer = turn['final_answer_candidate']
            if len(answer) > 300:
                print(f"  {answer[:300]}...")
                print(f"  [... {len(answer) - 300} more characters]")
            else:
                print(f"  {answer}")
    
    print("\n" + "="*70)
    print("📋 SUMMARY")
    print("="*70)
    
    if trace.get('final_answer'):
        print(f"\n✅ FINAL ANSWER PROVIDED:")
        answer = trace['final_answer']
        if len(answer) > 400:
            print(f"  {answer[:400]}...")
            print(f"\n  [Full answer is {len(answer)} characters]")
        else:
            print(f"  {answer}")
    else:
        print(f"\n❌ NO FINAL ANSWER PROVIDED")
    
    print(f"\n📊 STATISTICS:")
    print(f"  Total Steps: {trace['metadata']['total_steps']}")
    print(f"  Total Issues: {trace['metadata']['total_issues']}")
    
    # Count issue types
    issue_counts = {}
    for turn in trace['turns']:
        for issue in turn.get('detected_issues', []):
            issue_type = issue['type']
            issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1
    
    if issue_counts:
        print(f"\n  Issue Breakdown:")
        for issue_type, count in issue_counts.items():
            print(f"    • {issue_type}: {count}")
    
    print("\n" + "="*70 + "\n")


def list_traces():
    """List all available trace files."""
    # Check both current dir and traces/ folder
    traces = sorted(Path('.').glob('trace_*.json')) + sorted(Path('traces').glob('trace_*.json'))
    
    if not traces:
        print("\n❌ No trace files found")
        print("Run an experiment first: python run_experiment.py \"problem\"\n")
        return
    
    print("\n" + "="*70)
    print("📁 AVAILABLE TRACES")
    print("="*70 + "\n")
    
    for i, trace_file in enumerate(traces, 1):
        # Load trace to get problem
        with open(trace_file, 'r', encoding='utf-8') as f:
            trace = json.load(f)
        
        problem = trace['problem'][:60] + "..." if len(trace['problem']) > 60 else trace['problem']
        success = "✅" if trace['success'] else "❌"
        steps = trace['metadata']['total_steps']
        
        print(f"{i}. {trace_file}")
        print(f"   {success} Problem: {problem}")
        print(f"   Steps: {steps}, Issues: {trace['metadata']['total_issues']}\n")
    
    print("="*70)
    print(f"\nTo view: python view_trace.py {traces[0]}")
    print("="*70 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\n📋 Usage:")
        print("  python view_trace.py <trace_file.json>  - View specific trace")
        print("  python view_trace.py --list             - List all traces\n")
        
        # Auto-list traces
        list_traces()
    elif sys.argv[1] == '--list':
        list_traces()
    else:
        trace_file = sys.argv[1]
        if Path(trace_file).exists():
            view_trace(trace_file)
        else:
            print(f"\n❌ File not found: {trace_file}\n")
            list_traces()
