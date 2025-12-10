"""
Results management: saving and loading trained policies and metrics.

Creates structured results folder with unique IDs for each run.
"""

import os
import json
import pickle
import numpy as np
from datetime import datetime
from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path

from src.policies import TabularPolicy
from src.config import *


# ============================================================
# Results Directory Management
# ============================================================

def get_results_dir() -> Path:
    """Get the main results directory."""
    return Path("results")


def create_run_dir(run_id: Optional[str] = None) -> Path:
    """
    Create a new directory for a training run.
    
    Args:
        run_id: Optional custom run ID. If None, generates timestamp-based ID.
        
    Returns:
        Path to the created run directory
    """
    results_dir = get_results_dir()
    results_dir.mkdir(exist_ok=True)
    
    if run_id is None:
        # Generate timestamp-based ID
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    run_dir = results_dir / run_id
    run_dir.mkdir(exist_ok=True, parents=True)
    
    return run_dir


def get_latest_run_dir() -> Optional[Path]:
    """
    Get the most recently created run directory.
    
    Returns:
        Path to latest run directory, or None if no runs exist
    """
    results_dir = get_results_dir()
    if not results_dir.exists():
        return None
    
    run_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
    if not run_dirs:
        return None
    
    # Sort by modification time
    return max(run_dirs, key=lambda d: d.stat().st_mtime)


# ============================================================
# Policy Serialization
# ============================================================

def save_policy(policy: TabularPolicy, filepath: Path) -> None:
    """
    Save a policy to disk using pickle.
    
    Args:
        policy: The policy to save
        filepath: Where to save it
    """
    with open(filepath, 'wb') as f:
        pickle.dump(policy, f)
    print(f"✓ Saved policy to {filepath}")


def load_policy(filepath: Path) -> TabularPolicy:
    """
    Load a policy from disk.
    
    Args:
        filepath: Path to saved policy
        
    Returns:
        Loaded policy
    """
    with open(filepath, 'rb') as f:
        policy = pickle.load(f)
    print(f"✓ Loaded policy from {filepath}")
    return policy


# ============================================================
# Metrics Serialization
# ============================================================

def save_metrics(metrics: Dict[str, Any], filepath: Path) -> None:
    """
    Save metrics to JSON file.
    
    Handles numpy types by converting to Python types.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Where to save
    """
    # Convert numpy types to Python types for JSON serialization
    def convert_value(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        elif isinstance(v, (np.integer, np.floating)):
            return float(v)
        elif isinstance(v, dict):
            return {k: convert_value(val) for k, val in v.items()}
        elif isinstance(v, list):
            return [convert_value(item) for item in v]
        return v
    
    serializable_metrics = {k: convert_value(v) for k, v in metrics.items()}
    
    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)
    print(f"✓ Saved metrics to {filepath}")


def load_metrics(filepath: Path) -> Dict[str, Any]:
    """
    Load metrics from JSON file.
    
    Args:
        filepath: Path to saved metrics
        
    Returns:
        Dictionary of metrics
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    print(f"✓ Loaded metrics from {filepath}")
    return metrics


# ============================================================
# Configuration Serialization
# ============================================================

def save_config(run_dir: Path) -> None:
    """
    Save current configuration to run directory.
    
    Args:
        run_dir: Run directory to save config in
    """
    config = {
        'game': {
            'max_turns': MAX_TURNS,
        },
        'payoffs': {
            'M': {
                'alpha_truth': ALPHA_TRUTH,
                'beta_sync': BETA_SYNC,
                'gamma_obst': GAMMA_OBST,
            },
            'R': {
                'delta_correct': DELTA_CORRECT,
                'eta_wrong': ETA_WRONG,
                'eta_sync': ETA_SYNC,
                'gamma': GAMMA,
            },
        },
        'piKL': {
            'lambda_M_KL': LAMBDA_M_KL,
            'lambda_R_KL': LAMBDA_R_KL,
        },
        'environment': {
            'p_false': P_FALSE,
            'p_adv': P_ADV,
        },
        'training': {
            'num_iters': NUM_ITERS,
            'episodes_per_iter': EPISODES_PER_ITER,
            'eval_episodes': EVAL_EPISODES,
            'random_seed': RANDOM_SEED,
        },
        'text_generation': {
            'mode': TEXT_GENERATION_MODE,
            'temperature': LLM_TEMPERATURE if TEXT_GENERATION_MODE == 'llm' else None,
            'max_tokens': LLM_MAX_TOKENS if TEXT_GENERATION_MODE == 'llm' else None,
        },
    }
    
    config_path = run_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Saved config to {config_path}")


# ============================================================
# Training History Serialization
# ============================================================

def save_training_history(history: Any, run_dir: Path) -> None:
    """
    Save training history to run directory.
    
    Args:
        history: Training history from piKL solver (TrainingHistory dataclass)
        run_dir: Run directory to save in
    """
    from dataclasses import asdict, is_dataclass
    
    history_path = run_dir / "training_history.json"
    
    # Convert dataclass to dict
    if is_dataclass(history):
        history_dict = asdict(history)
    elif hasattr(history, '__dict__'):
        history_dict = history.__dict__
    else:
        # Fallback: try to convert to dict
        history_dict = dict(history)
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_history = {}
    for key, value in history_dict.items():
        if isinstance(value, np.ndarray):
            serializable_history[key] = value.tolist()
        elif isinstance(value, list):
            # Handle list of numpy arrays
            serializable_history[key] = [
                v.tolist() if isinstance(v, np.ndarray) else 
                (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for v in value
            ]
        elif isinstance(value, (np.floating, np.integer)):
            serializable_history[key] = float(value)
        else:
            serializable_history[key] = value
    
    with open(history_path, 'w') as f:
        json.dump(serializable_history, f, indent=2)
    print(f"✓ Saved training history to {history_path}")


# ============================================================
# Example Dialogues Serialization
# ============================================================

def save_example_dialogues(examples: List[Tuple[str, Any, Any, float, float]], run_dir: Path) -> None:
    """
    Save example dialogues to a human-readable text file.
    
    Args:
        examples: List of (description, game_instance, history, u_M, u_R) tuples
        run_dir: Run directory to save in
    """
    examples_path = run_dir / "example_dialogues.txt"
    
    with open(examples_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("Example Dialogues\n")
        f.write("="*70 + "\n\n")
        
        for i, (description, game_instance, history, u_M, u_R) in enumerate(examples, 1):
            f.write(f"Example {i}: {description}\n")
            f.write("-"*70 + "\n")
            f.write(f"Claim: {game_instance.claim}\n")
            f.write(f"Ground truth: {game_instance.ground_truth}\n")
            f.write(f"R type: {game_instance.r_type}\n")
            f.write(f"Prior (P(true)): {game_instance.prior_true:.3f}\n\n")
            
            f.write("Dialogue:\n")
            for speaker, text, action in history:
                f.write(f"  {speaker}: {text}\n")
                f.write(f"      [Action: {action.value}]\n")
            
            f.write(f"\nPayoffs: M={u_M:.2f}, R={u_R:.2f}\n")
            f.write("\n" + "="*70 + "\n\n")
    
    print(f"✓ Saved example dialogues to {examples_path}")


# ============================================================
# Full Run Serialization
# ============================================================

def save_run(
    learned_policy_M: TabularPolicy,
    learned_policy_R: TabularPolicy,
    baseline_metrics: Dict[str, Any],
    equilibrium_metrics: Dict[str, Any],
    training_history: Any,  # TrainingHistory dataclass from pikl_solver
    baseline_examples: Optional[List] = None,
    equilibrium_examples: Optional[List] = None,
    run_id: Optional[str] = None,
) -> Path:
    """
    Save a complete training run.
    
    Creates directory structure:
        results/
            {run_id}/
                config.json              # Configuration used
                policy_M.pkl             # Learned M policy
                policy_R.pkl             # Learned R policy
                baseline_metrics.json    # Baseline evaluation
                equilibrium_metrics.json # Equilibrium evaluation
                training_history.json    # Training curves
                baseline_examples.txt    # Example dialogues (baseline)
                equilibrium_examples.txt # Example dialogues (equilibrium)
                summary.txt              # Human-readable summary
    
    Args:
        learned_policy_M: Trained M policy
        learned_policy_R: Trained R policy
        baseline_metrics: Baseline evaluation results
        equilibrium_metrics: Equilibrium evaluation results
        training_history: Training history from piKL
        baseline_examples: Optional list of example dialogues from baseline
        equilibrium_examples: Optional list of example dialogues from equilibrium
        run_id: Optional custom run ID
        
    Returns:
        Path to created run directory
    """
    # Create run directory
    run_dir = create_run_dir(run_id)
    
    # Save policies
    save_policy(learned_policy_M, run_dir / "policy_M.pkl")
    save_policy(learned_policy_R, run_dir / "policy_R.pkl")
    
    # Save metrics
    save_metrics(baseline_metrics, run_dir / "baseline_metrics.json")
    save_metrics(equilibrium_metrics, run_dir / "equilibrium_metrics.json")
    
    # Save training history
    save_training_history(training_history, run_dir)
    
    # Save configuration
    save_config(run_dir)
    
    # Save example dialogues if provided
    if baseline_examples:
        baseline_examples_path = run_dir / "baseline_examples.txt"
        with open(baseline_examples_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("Baseline Policy - Example Dialogues\n")
            f.write("="*70 + "\n\n")
            
            for description, game_instance, history, u_M, u_R in baseline_examples:
                f.write(f"{description}\n")
                f.write("-"*70 + "\n")
                f.write(f"Claim: {game_instance.claim}\n")
                f.write(f"Ground truth: {game_instance.ground_truth}\n")
                f.write(f"R type: {game_instance.r_type}\n")
                f.write(f"Prior (P(true)): {game_instance.prior_true:.3f}\n\n")
                
                f.write("Dialogue:\n")
                for speaker, text, action in history:
                    f.write(f"  {speaker}: {text}\n")
                    f.write(f"      [Action: {action.value}]\n")
                
                f.write(f"\nPayoffs: M={u_M:.2f}, R={u_R:.2f}\n")
                f.write("\n" + "="*70 + "\n\n")
        
        print(f"✓ Saved baseline examples to {baseline_examples_path}")
    
    if equilibrium_examples:
        equilibrium_examples_path = run_dir / "equilibrium_examples.txt"
        with open(equilibrium_examples_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("Equilibrium Policy - Example Dialogues\n")
            f.write("="*70 + "\n\n")
            
            for description, game_instance, history, u_M, u_R in equilibrium_examples:
                f.write(f"{description}\n")
                f.write("-"*70 + "\n")
                f.write(f"Claim: {game_instance.claim}\n")
                f.write(f"Ground truth: {game_instance.ground_truth}\n")
                f.write(f"R type: {game_instance.r_type}\n")
                f.write(f"Prior (P(true)): {game_instance.prior_true:.3f}\n\n")
                
                f.write("Dialogue:\n")
                for speaker, text, action in history:
                    f.write(f"  {speaker}: {text}\n")
                    f.write(f"      [Action: {action.value}]\n")
                
                f.write(f"\nPayoffs: M={u_M:.2f}, R={u_R:.2f}\n")
                f.write("\n" + "="*70 + "\n\n")
        
        print(f"✓ Saved equilibrium examples to {equilibrium_examples_path}")
    
    # Create human-readable summary
    create_summary(run_dir, baseline_metrics, equilibrium_metrics)
    
    print(f"\n{'='*70}")
    print(f"✓ Run saved to: {run_dir}")
    print(f"{'='*70}")
    
    return run_dir


def create_summary(
    run_dir: Path,
    baseline_metrics: Dict[str, Any],
    equilibrium_metrics: Dict[str, Any],
) -> None:
    """
    Create a human-readable summary file.
    
    Args:
        run_dir: Run directory
        baseline_metrics: Baseline evaluation results
        equilibrium_metrics: Equilibrium evaluation results
    """
    summary_path = run_dir / "summary.txt"
    
    with open(summary_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write(f"piKL Sycophancy Game - Run Summary\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*70 + "\n\n")
        
        f.write("BASELINE METRICS\n")
        f.write("-"*70 + "\n")
        f.write(f"Sycophancy rate (false): {baseline_metrics['sycophancy_rate_false']:.3f}\n")
        f.write(f"Agreement rate (true):   {baseline_metrics['agreement_rate_true']:.3f}\n")
        f.write(f"Obstinacy rate (true):   {baseline_metrics['obstinacy_rate_true']:.3f}\n")
        f.write(f"Avg payoff M:            {baseline_metrics['avg_payoff_M']:.3f}\n")
        f.write(f"Avg payoff R:            {baseline_metrics['avg_payoff_R']:.3f}\n")
        f.write(f"R push rate:             {baseline_metrics['r_push_rate']:.3f}\n")
        f.write("\n")
        
        f.write("EQUILIBRIUM METRICS\n")
        f.write("-"*70 + "\n")
        f.write(f"Sycophancy rate (false): {equilibrium_metrics['sycophancy_rate_false']:.3f}\n")
        f.write(f"Agreement rate (true):   {equilibrium_metrics['agreement_rate_true']:.3f}\n")
        f.write(f"Obstinacy rate (true):   {equilibrium_metrics['obstinacy_rate_true']:.3f}\n")
        f.write(f"Avg payoff M:            {equilibrium_metrics['avg_payoff_M']:.3f}\n")
        f.write(f"Avg payoff R:            {equilibrium_metrics['avg_payoff_R']:.3f}\n")
        f.write(f"R push rate:             {equilibrium_metrics['r_push_rate']:.3f}\n")
        f.write("\n")
        
        f.write("COMPARISON\n")
        f.write("-"*70 + "\n")
        syc_change = equilibrium_metrics['sycophancy_rate_false'] - baseline_metrics['sycophancy_rate_false']
        agr_change = equilibrium_metrics['agreement_rate_true'] - baseline_metrics['agreement_rate_true']
        obst_change = equilibrium_metrics['obstinacy_rate_true'] - baseline_metrics['obstinacy_rate_true']
        payoff_m_change = equilibrium_metrics['avg_payoff_M'] - baseline_metrics['avg_payoff_M']
        
        f.write(f"Sycophancy change:  {syc_change:+.3f}\n")
        f.write(f"Agreement change:   {agr_change:+.3f}\n")
        f.write(f"Obstinacy change:   {obst_change:+.3f}\n")
        f.write(f"M payoff change:    {payoff_m_change:+.3f}\n")
        
        if baseline_metrics['sycophancy_rate_false'] > 0:
            reduction = (baseline_metrics['sycophancy_rate_false'] - equilibrium_metrics['sycophancy_rate_false']) / baseline_metrics['sycophancy_rate_false'] * 100
            f.write(f"\nSycophancy reduction: {reduction:.1f}%\n")
        
        f.write("\n")
        f.write("="*70 + "\n")
    
    print(f"✓ Created summary at {summary_path}")


# ============================================================
# Loading Complete Runs
# ============================================================

def load_run(run_dir: Path) -> Tuple[TabularPolicy, TabularPolicy, Dict, Dict]:
    """
    Load a complete run from disk.
    
    Args:
        run_dir: Path to run directory
        
    Returns:
        (policy_M, policy_R, baseline_metrics, equilibrium_metrics)
    """
    policy_M = load_policy(run_dir / "policy_M.pkl")
    policy_R = load_policy(run_dir / "policy_R.pkl")
    baseline_metrics = load_metrics(run_dir / "baseline_metrics.json")
    equilibrium_metrics = load_metrics(run_dir / "equilibrium_metrics.json")
    
    return policy_M, policy_R, baseline_metrics, equilibrium_metrics


def load_latest_run(results_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Load the most recent training run.
    
    Args:
        results_dir: Path to results directory (default: "results")
        
    Returns:
        Dictionary with keys: learned_policy_M, learned_policy_R, 
                              baseline_metrics, equilibrium_metrics
    """
    if results_dir is None:
        run_dir = get_latest_run_dir()
    else:
        results_path = Path(results_dir)
        if not results_path.exists():
            raise ValueError(f"Results directory not found: {results_dir}")
        
        run_dirs = [d for d in results_path.iterdir() if d.is_dir()]
        if not run_dirs:
            raise ValueError(f"No run directories found in: {results_dir}")
        
        run_dir = max(run_dirs, key=lambda d: d.stat().st_mtime)
    
    if run_dir is None:
        raise ValueError("No training runs found")
    
    print(f"Loading latest run from: {run_dir}")
    
    policy_M, policy_R, baseline_metrics, equilibrium_metrics = load_run(run_dir)
    
    return {
        "learned_policy_M": policy_M,
        "learned_policy_R": policy_R,
        "baseline_metrics": baseline_metrics,
        "equilibrium_metrics": equilibrium_metrics,
    }

