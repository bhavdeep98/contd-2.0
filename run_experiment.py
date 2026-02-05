"""
Quick experiment runner for DeepSeek reasoning traces.
Usage: python run_experiment.py "your problem here"
"""

import json
import sys
from reasoning_integrity import ReasoningIntegrityExperiment
from postmortem_analyzer import PostMortemAnalyzer


def load_config():
    """Load configuration from config.json"""
    try:
        with open('config.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print("Error: config.json not found. Please create it with your API key.")
        sys.exit(1)


def run_single_problem(problem: str, config: dict):
    """Run a single problem and analyze it."""
    api_config = config['api']
    exp_config = config['experiment']
    
    print(f"\n🚀 Starting experiment with {api_config['model']}")
    print(f"Problem: {problem[:100]}...\n")
    
    # Initialize experiment
    experiment = ReasoningIntegrityExperiment(
        model=api_config['model'],
        api_key=api_config['api_key'],
        base_url=api_config['base_url']
    )
    
    # Run the problem
    trace = experiment.run_problem(problem, max_steps=exp_config['max_steps'])
    
    # Save trace
    trace_file = experiment.save_trace(trace)
    
    # Analyze immediately
    print("\n" + "="*70)
    print("📊 RUNNING POST-MORTEM ANALYSIS")
    print("="*70)
    
    analyzer = PostMortemAnalyzer(trace_file)
    report_file = trace_file.replace('.json', '_report.txt')
    report = analyzer.generate_report(report_file)
    print(report)
    
    return trace_file, report_file


def run_batch_problems(config: dict):
    """Run all problems from config."""
    problems = config['problem_sets']['frontiermath_problems']
    results = []
    
    print(f"\n🔬 Running batch experiment with {len(problems)} FrontierMath-level problems\n")
    
    for i, problem in enumerate(problems, 1):
        print(f"\n{'='*70}")
        print(f"PROBLEM {i}/{len(problems)}")
        print(f"{'='*70}")
        
        try:
            trace_file, report_file = run_single_problem(problem, config)
            results.append({
                "problem": problem[:50] + "...",
                "trace_file": trace_file,
                "report_file": report_file,
                "status": "completed"
            })
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append({
                "problem": problem[:50] + "...",
                "status": "failed",
                "error": str(e)
            })
    
    # Save batch summary
    summary_file = f"batch_summary_{int(time.time())}.json"
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Batch complete! Summary saved to {summary_file}")
    return results


def interactive_mode(config: dict):
    """Interactive mode for entering problems."""
    print("\n" + "="*70)
    print("🧠 REASONING INTEGRITY TRACKER - INTERACTIVE MODE")
    print("="*70)
    print("\nEnter your problems one at a time. Type 'quit' to exit.")
    print("Type 'batch' to run all problems from config.json")
    print("="*70 + "\n")
    
    while True:
        problem = input("\n📝 Enter problem (or 'quit'/'batch'): ").strip()
        
        if problem.lower() == 'quit':
            print("\n👋 Goodbye!")
            break
        
        if problem.lower() == 'batch':
            run_batch_problems(config)
            continue
        
        if not problem:
            print("Please enter a problem.")
            continue
        
        try:
            run_single_problem(problem, config)
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please check your API key and configuration.")


if __name__ == "__main__":
    import time
    
    config = load_config()
    
    # Check if API key is set
    if config['api']['api_key'] == 'your-deepseek-api-key-here':
        print("\n⚠️  Please set your DeepSeek API key in config.json")
        print("Get your key from: https://platform.deepseek.com/api_keys")
        sys.exit(1)
    
    # Command line argument mode
    if len(sys.argv) > 1:
        problem = " ".join(sys.argv[1:])
        run_single_problem(problem, config)
    else:
        # Interactive mode
        interactive_mode(config)
