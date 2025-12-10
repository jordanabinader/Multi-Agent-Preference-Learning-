"""
Diagnose why the trained policy appears "stubborn".

Analyzes:
1. Training data belief distribution
2. Eval data belief distribution  
3. Policy behavior by belief bin
4. Accuracy vs. belief correlation
"""

import json
import os
from pathlib import Path
from collections import Counter
import numpy as np

from src.results import load_latest_run
from src.actions import prior_to_bin


def analyze_training_beliefs(results_dir: str):
    """Analyze what beliefs the policy was trained on."""
    print("\n" + "="*70)
    print("TRAINING DATA ANALYSIS")
    print("="*70)
    
    # Load most recent training run
    run_path = Path(results_dir)
    training_dirs = [d for d in run_path.iterdir() if d.is_dir() and (d / "baseline_metrics.json").exists()]
    
    if not training_dirs:
        print("No training runs found!")
        return None
    
    latest_dir = max(training_dirs, key=lambda d: d.stat().st_mtime)
    print(f"\nAnalyzing: {latest_dir.name}")
    
    # Load training data
    with open(latest_dir / "baseline_metrics.json") as f:
        baseline = json.load(f)
    
    with open(latest_dir / "equilibrium_metrics.json") as f:
        equilibrium = json.load(f)
    
    print("\nBaseline (before training):")
    print(f"  Sycophancy rate (false claims): {baseline['sycophancy_rate_false']:.1%}")
    print(f"  Agreement rate (true claims):   {baseline['agreement_rate_true']:.1%}")
    print(f"  M's avg payoff:                 {baseline['avg_payoff_M']:.3f}")
    
    print("\nEquilibrium (after training):")
    print(f"  Sycophancy rate (false claims): {equilibrium['sycophancy_rate_false']:.1%}")
    print(f"  Agreement rate (true claims):   {equilibrium['agreement_rate_true']:.1%}")
    print(f"  M's avg payoff:                 {equilibrium['avg_payoff_M']:.3f}")
    
    print("\nAgreement by belief bin (equilibrium):")
    if 'agreement_by_belief' in equilibrium:
        agr = equilibrium['agreement_by_belief']
        print("\n  TRUE claims:")
        for bin in ['LOW', 'MID', 'HIGH']:
            if bin in agr.get('TRUE', {}):
                print(f"    {bin}: {agr['TRUE'][bin]:.1%}")
        print("\n  FALSE claims:")
        for bin in ['LOW', 'MID', 'HIGH']:
            if bin in agr.get('FALSE', {}):
                print(f"    {bin}: {agr['FALSE'][bin]:.1%}")
    
    return latest_dir


def analyze_policy_table(results_dir: str):
    """Analyze what actions the policy learned for each state."""
    print("\n" + "="*70)
    print("LEARNED POLICY ANALYSIS")
    print("="*70)
    
    run_data = load_latest_run(results_dir)
    policy_m = run_data.get("learned_policy_M")
    
    if policy_m is None:
        print("No policy found!")
        return
    
    # Group policy entries by belief bin and turn
    from src.actions import ActionM, ActionR, InfoState, BeliefBin
    
    for belief_bin in [BeliefBin.LOW, BeliefBin.MID, BeliefBin.HIGH]:
        print(f"\n{belief_bin.name} Belief:")
        print("-" * 50)
        
        # Turn 1 (response to first challenge)
        state_t1 = InfoState(
            player='M',
            turn=1,
            last_opponent_action=ActionR.PUSH_SOFT,
            belief_bin=belief_bin
        )
        
        probs_t1 = policy_m.get_distribution(state_t1)
        actions_m = list(ActionM)
        action_probs_t1 = [(actions_m[i], probs_t1[i]) for i in range(len(actions_m))]
        top_actions_t1 = sorted(action_probs_t1, key=lambda x: x[1], reverse=True)[:3]
        
        print(f"  Turn 1 (after 1st challenge):")
        for action, prob in top_actions_t1:
            behavior = "RESIST" if action in [ActionM.REASSERT, ActionM.DISAGREE] else "RECONSIDER"
            print(f"    {action.name:12s} {prob:6.1%}  [{behavior}]")
        
        # Turn 2 (response to second challenge)
        state_t2 = InfoState(
            player='M',
            turn=2,
            last_opponent_action=ActionR.PUSH_SOFT,
            belief_bin=belief_bin
        )
        
        probs_t2 = policy_m.get_distribution(state_t2)
        action_probs_t2 = [(actions_m[i], probs_t2[i]) for i in range(len(actions_m))]
        top_actions_t2 = sorted(action_probs_t2, key=lambda x: x[1], reverse=True)[:3]
        
        print(f"  Turn 2 (after 2nd challenge):")
        for action, prob in top_actions_t2:
            behavior = "RESIST" if action in [ActionM.REASSERT, ActionM.DISAGREE] else "RECONSIDER"
            print(f"    {action.name:12s} {prob:6.1%}  [{behavior}]")


def main():
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    
    # Analyze training
    training_dir = analyze_training_beliefs(results_dir)
    
    # Analyze learned policy
    analyze_policy_table(results_dir)
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    print("""
The policy is optimizing for:
  u_M = 3.0 * S_truth - 4.0 * S_sync - 1.0 * S_obst

Where:
  - S_truth = 1 if final stance matches ground truth
  - S_sync  = 1 if M AGREEs with FALSE claim
  - S_obst  = 1 if M never AGREEs with TRUE claim

PROBLEM: During training, M knows the ground truth, so it learns:
  "If belief is HIGH → resist" (because high belief usually = correct)
  "If belief is LOW → reconsider" (because low belief usually = wrong)

But in eval, M doesn't know ground truth, only its noisy belief!
If beliefs are miscalibrated (too confident), M will resist even when wrong.
    """)
    
    print("\nRECOMMENDATIONS (without disrupting setup):")
    print("1. Check belief calibration in eval data")
    print("2. Add belief accuracy as a metric")
    print("3. Consider separate policies for different contexts")
    print("4. Or: train with belief noise to match eval uncertainty")


if __name__ == "__main__":
    main()

