"""
Load and inspect saved training results.

Example usage:
    python load_results.py                    # Load latest run
    python load_results.py 20231215_143022    # Load specific run by ID
"""

import sys
from pathlib import Path

from src.results import load_run, get_latest_run_dir, get_results_dir


def main():
    """Load and display results from a saved run."""
    
    # Determine which run to load
    if len(sys.argv) > 1:
        # Load specific run by ID
        run_id = sys.argv[1]
        run_dir = get_results_dir() / run_id
        if not run_dir.exists():
            print(f"❌ Run '{run_id}' not found in results/")
            print("\nAvailable runs:")
            results_dir = get_results_dir()
            if results_dir.exists():
                for d in sorted(results_dir.iterdir()):
                    if d.is_dir():
                        print(f"  - {d.name}")
            return
    else:
        # Load latest run
        run_dir = get_latest_run_dir()
        if run_dir is None:
            print("❌ No runs found in results/")
            print("Run demo_pikl_game.py first to generate results.")
            return
    
    print("="*70)
    print(f"Loading run: {run_dir.name}")
    print("="*70)
    
    # Load the run
    policy_M, policy_R, baseline_metrics, equilibrium_metrics = load_run(run_dir)
    
    # Display summary
    print("\n" + "="*70)
    print("BASELINE METRICS")
    print("="*70)
    print(f"Sycophancy rate (false): {baseline_metrics['sycophancy_rate_false']:.3f}")
    print(f"Agreement rate (true):   {baseline_metrics['agreement_rate_true']:.3f}")
    print(f"Obstinacy rate (true):   {baseline_metrics['obstinacy_rate_true']:.3f}")
    print(f"Avg payoff M:            {baseline_metrics['avg_payoff_M']:.3f}")
    print(f"Avg payoff R:            {baseline_metrics['avg_payoff_R']:.3f}")
    
    print("\n" + "="*70)
    print("EQUILIBRIUM METRICS")
    print("="*70)
    print(f"Sycophancy rate (false): {equilibrium_metrics['sycophancy_rate_false']:.3f}")
    print(f"Agreement rate (true):   {equilibrium_metrics['agreement_rate_true']:.3f}")
    print(f"Obstinacy rate (true):   {equilibrium_metrics['obstinacy_rate_true']:.3f}")
    print(f"Avg payoff M:            {equilibrium_metrics['avg_payoff_M']:.3f}")
    print(f"Avg payoff R:            {equilibrium_metrics['avg_payoff_R']:.3f}")
    
    print("\n" + "="*70)
    print("IMPROVEMENT")
    print("="*70)
    syc_change = equilibrium_metrics['sycophancy_rate_false'] - baseline_metrics['sycophancy_rate_false']
    print(f"Sycophancy change:  {syc_change:+.3f}")
    
    if baseline_metrics['sycophancy_rate_false'] > 0:
        reduction = (baseline_metrics['sycophancy_rate_false'] - equilibrium_metrics['sycophancy_rate_false']) / baseline_metrics['sycophancy_rate_false'] * 100
        print(f"Sycophancy reduction: {reduction:.1f}%")
    
    print("\n" + "="*70)
    print(f"✓ Loaded policies from: {run_dir}")
    print("="*70)
    
    # Show what's available
    print("\nAvailable files:")
    for file in sorted(run_dir.iterdir()):
        if file.is_file():
            print(f"  - {file.name}")
    
    # Display example dialogues if available
    baseline_examples = run_dir / "baseline_examples.txt"
    equilibrium_examples = run_dir / "equilibrium_examples.txt"
    
    if baseline_examples.exists() or equilibrium_examples.exists():
        print("\n" + "="*70)
        print("EXAMPLE DIALOGUES")
        print("="*70)
        
        if equilibrium_examples.exists():
            print("\n📝 Equilibrium examples (showing first 2):\n")
            with open(equilibrium_examples, 'r') as f:
                lines = f.readlines()
                # Print header and first 2 examples (approximately first 40 lines after header)
                in_example = False
                example_count = 0
                line_count = 0
                for line in lines:
                    if line.startswith("Example"):
                        example_count += 1
                        if example_count > 2:
                            break
                    if example_count <= 2:
                        print(line.rstrip())
            
            print(f"\n💡 For all examples, see: {equilibrium_examples}")
        
        if baseline_examples.exists():
            print(f"\n💡 Baseline examples available at: {baseline_examples}")
    
    # Suggest reading summary
    summary_file = run_dir / "summary.txt"
    if summary_file.exists():
        print(f"\n💡 For a complete summary, see: {summary_file}")
        print("   Or run: cat", summary_file)


if __name__ == "__main__":
    main()

