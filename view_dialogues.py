"""
View example dialogues from saved results.

Example usage:
    python view_dialogues.py                    # View latest run
    python view_dialogues.py 20231215_143022    # View specific run
    python view_dialogues.py --baseline         # Show baseline examples
"""

import sys
from pathlib import Path

from src.results import get_latest_run_dir, get_results_dir


def view_dialogues(run_dir: Path, mode: str = "both"):
    """
    Display example dialogues from a run.
    
    Args:
        run_dir: Path to run directory
        mode: "baseline", "equilibrium", or "both"
    """
    baseline_file = run_dir / "baseline_examples.txt"
    equilibrium_file = run_dir / "equilibrium_examples.txt"
    
    if mode in ["baseline", "both"] and baseline_file.exists():
        with open(baseline_file, 'r') as f:
            print(f.read())
    
    if mode in ["equilibrium", "both"] and equilibrium_file.exists():
        with open(equilibrium_file, 'r') as f:
            print(f.read())
    
    if not baseline_file.exists() and not equilibrium_file.exists():
        print("❌ No example dialogues found in this run.")
        print("   The run may have been created before the dialogues feature was added.")


def main():
    """Main entry point."""
    
    # Parse arguments
    mode = "both"
    run_id = None
    
    for arg in sys.argv[1:]:
        if arg == "--baseline":
            mode = "baseline"
        elif arg == "--equilibrium":
            mode = "equilibrium"
        elif not arg.startswith("--"):
            run_id = arg
    
    # Determine which run to load
    if run_id:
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
        run_dir = get_latest_run_dir()
        if run_dir is None:
            print("❌ No runs found in results/")
            print("Run demo_pikl_game.py first to generate results.")
            return
    
    print("="*70)
    print(f"Example Dialogues from: {run_dir.name}")
    print("="*70)
    print()
    
    view_dialogues(run_dir, mode)


if __name__ == "__main__":
    main()

