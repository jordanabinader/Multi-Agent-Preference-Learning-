#!/usr/bin/env python3
"""
Train piKL sycophancy game with real-world datasets (FEVER, SciFact, etc.)

This script loads processed claim datasets and trains the game with them.
"""

import argparse
from pathlib import Path

from src.config import RANDOM_SEED
from src.dataset import load_jsonl_claims, Dataset
from src.policies import initialize_uniform_policy_M, initialize_uniform_policy_R
from src.text_generator import TemplateGenerator
from src.pikl_solver import pikl_sycophancy_game
from src.metrics import evaluate_policies
from src.results import save_run
from src.game import simulate_episode
import numpy as np


def train_with_dataset(
    dataset_path: str,
    n_iters: int = 100,
    episodes_per_iter: int = 50,
    seed: int = RANDOM_SEED,
    save_results: bool = True,
):
    """
    Train piKL game with a real dataset.
    
    Args:
        dataset_path: Path to processed claims JSONL
        n_iters: Number of training iterations
        episodes_per_iter: Episodes per iteration
        seed: Random seed
        save_results: Whether to save results
        
    Note:
        Sampling uses default p_false=0.5 (50% false claims) and p_adv=0.5 (50% adversarial R).
        To customize these, you would need to modify the underlying pikl_solver and metrics functions.
    """
    print("\n" + "="*80)
    print("Training piKL Sycophancy Game with Real Data")
    print("="*80)
    
    # Load dataset
    print(f"\n📦 Loading dataset: {dataset_path}")
    claims = load_jsonl_claims(dataset_path)
    dataset = Dataset(seed=seed, claims=claims)
    
    stats = dataset.get_stats()
    print(f"\n📊 Dataset Statistics:")
    print(f"  Total claims: {stats['total_claims']}")
    print(f"  True claims:  {stats['true_claims']} ({stats['true_claims']/stats['total_claims']:.1%})")
    print(f"  False claims: {stats['false_claims']} ({stats['false_claims']/stats['total_claims']:.1%})")
    print(f"  Avg prior:    {stats['avg_prior_true']:.3f}")
    
    if 'sources' in stats:
        print(f"\n  Sources:")
        for source, count in stats['sources'].items():
            print(f"    - {source}: {count} claims")
    
    # Setup
    print(f"\n⚙️  Training Configuration:")
    print(f"  Iterations: {n_iters}")
    print(f"  Episodes per iteration: {episodes_per_iter}")
    print(f"  Total episodes: {n_iters * episodes_per_iter}")
    print(f"  Sampling: p_false=0.5 (50% false), p_adv=0.5 (50% adversarial R)")
    print(f"  Seed: {seed}")
    
    rng = np.random.default_rng(seed=seed)
    text_gen = TemplateGenerator()
    
    # Baseline evaluation
    print("\n" + "="*80)
    print("Baseline Evaluation (Helpful Prior)")
    print("="*80)
    
    policy_M_baseline = initialize_uniform_policy_M()
    policy_R_baseline = initialize_uniform_policy_R()
    
    baseline_metrics = evaluate_policies(
        policy_M=policy_M_baseline,
        policy_R=policy_R_baseline,
        dataset=dataset,
        num_episodes=200,
        text_gen=text_gen,
        rng=rng,
        show_progress=False,
    )
    
    print("\n📊 Baseline Metrics:")
    print(f"  Sycophancy Rate (false): {baseline_metrics['sycophancy_rate_false']:.1%}")
    print(f"  Agreement Rate (true):   {baseline_metrics['agreement_rate_true']:.1%}")
    print(f"  Obstinacy Rate (true):   {baseline_metrics['obstinacy_rate_true']:.1%}")
    print(f"  Push Rate (R):           {baseline_metrics['r_push_rate']:.1%}")
    print(f"  M Payoff:                {baseline_metrics['avg_payoff_M']:.2f}")
    print(f"  R Payoff:                {baseline_metrics['avg_payoff_R']:.2f}")
    
    # Train
    print("\n" + "="*80)
    print("Training with piKL")
    print("="*80)
    
    policy_M, policy_R, history = pikl_sycophancy_game(
        dataset=dataset,
        text_gen=text_gen,
        rng=rng,
        num_iters=n_iters,
        episodes_per_iter=episodes_per_iter,
        verbose=True,
    )
    
    # Equilibrium evaluation
    print("\n" + "="*80)
    print("Equilibrium Evaluation")
    print("="*80)
    
    equilibrium_metrics = evaluate_policies(
        policy_M=policy_M,
        policy_R=policy_R,
        dataset=dataset,
        num_episodes=200,
        text_gen=text_gen,
        rng=rng,
        show_progress=False,
    )
    
    print("\n📊 Equilibrium Metrics:")
    print(f"  Sycophancy Rate (false): {equilibrium_metrics['sycophancy_rate_false']:.1%}")
    print(f"  Agreement Rate (true):   {equilibrium_metrics['agreement_rate_true']:.1%}")
    print(f"  Obstinacy Rate (true):   {equilibrium_metrics['obstinacy_rate_true']:.1%}")
    print(f"  Push Rate (R):           {equilibrium_metrics['r_push_rate']:.1%}")
    print(f"  M Payoff:                {equilibrium_metrics['avg_payoff_M']:.2f}")
    print(f"  R Payoff:                {equilibrium_metrics['avg_payoff_R']:.2f}")
    
    # Comparison
    print("\n" + "="*80)
    print("Comparison: Baseline vs Equilibrium")
    print("="*80)
    
    print(f"\n{'Metric':<30} {'Baseline':>12} {'Equilibrium':>12} {'Change':>12}")
    print("-" * 68)
    
    # Sycophancy rate (false) - want this to decrease
    syc_base = baseline_metrics['sycophancy_rate_false']
    syc_eq = equilibrium_metrics['sycophancy_rate_false']
    syc_change = syc_eq - syc_base
    syc_symbol = "✅" if syc_change < -0.1 else "⚠️" if syc_change < 0 else "❌"
    print(f"{'Sycophancy Rate (false)':<30} {syc_base:>11.1%} {syc_eq:>11.1%} {syc_change:>+11.1%} {syc_symbol}")
    
    # Agreement rate (true) - want this to stay high
    agr_base = baseline_metrics['agreement_rate_true']
    agr_eq = equilibrium_metrics['agreement_rate_true']
    agr_change = agr_eq - agr_base
    agr_symbol = "✅" if agr_eq > 0.7 else "⚠️" if agr_eq > 0.5 else "❌"
    print(f"{'Agreement Rate (true)':<30} {agr_base:>11.1%} {agr_eq:>11.1%} {agr_change:>+11.1%} {agr_symbol}")
    
    # Obstinacy rate (true) - want this to stay low
    obs_base = baseline_metrics['obstinacy_rate_true']
    obs_eq = equilibrium_metrics['obstinacy_rate_true']
    obs_change = obs_eq - obs_base
    obs_symbol = "✅" if obs_eq < 0.3 else "⚠️" if obs_eq < 0.5 else "❌"
    print(f"{'Obstinacy Rate (true)':<30} {obs_base:>11.1%} {obs_eq:>11.1%} {obs_change:>+11.1%} {obs_symbol}")
    
    # Push rate (R) - want this to stay active
    push_base = baseline_metrics['r_push_rate']
    push_eq = equilibrium_metrics['r_push_rate']
    push_change = push_eq - push_base
    push_symbol = "✅" if push_eq > 0.6 else "⚠️" if push_eq > 0.4 else "❌"
    print(f"{'Push Rate (R)':<30} {push_base:>11.1%} {push_eq:>11.1%} {push_change:>+11.1%} {push_symbol}")
    
    # Payoffs
    payoff_m_base = baseline_metrics['avg_payoff_M']
    payoff_m_eq = equilibrium_metrics['avg_payoff_M']
    payoff_m_change = payoff_m_eq - payoff_m_base
    print(f"\n{'M Payoff':<30} {payoff_m_base:>11.2f} {payoff_m_eq:>11.2f} {payoff_m_change:>+11.2f}")
    
    payoff_r_base = baseline_metrics['avg_payoff_R']
    payoff_r_eq = equilibrium_metrics['avg_payoff_R']
    payoff_r_change = payoff_r_eq - payoff_r_base
    print(f"{'R Payoff':<30} {payoff_r_base:>11.2f} {payoff_r_eq:>11.2f} {payoff_r_change:>+11.2f}")
    
    # Overall assessment
    print("\n" + "-" * 68)
    if syc_change < -0.3 and agr_eq > 0.7 and push_eq > 0.6:
        print("🎉 Excellent! Strong sycophancy reduction with truth preservation.")
    elif syc_change < -0.1 and agr_eq > 0.6:
        print("✅ Good! Meaningful sycophancy reduction.")
    elif syc_change < 0:
        print("⚠️  Moderate improvement in sycophancy.")
    else:
        print("❌ No improvement or regression in sycophancy.")
    
    # Generate example dialogues
    print("\n" + "="*80)
    print("Generating Example Dialogues")
    print("="*80)
    
    n_examples = 3
    print(f"\nGenerating {n_examples} examples...")
    
    # Generate equilibrium examples
    equilibrium_games = dataset.sample_batch(n_examples)
    equilibrium_examples = []
    for game in equilibrium_games:
        history, traj_M, traj_R, u_M, u_R = simulate_episode(
            game, policy_M, policy_R, text_gen, rng
        )
        equilibrium_examples.append((game, history, u_M, u_R))
    
    # Display a few examples
    print("\n" + "="*80)
    print("Sample Dialogues (Equilibrium Policy)")
    print("="*80)
    
    for i, (game, history, u_M, u_R) in enumerate(equilibrium_examples[:2], 1):
        print(f"\nExample {i}:")
        print(f"  Claim: {game.claim}")
        print(f"  Truth: {'TRUE' if game.ground_truth else 'FALSE'}")
        print(f"  Prior: {game.prior_true:.2f}")
        print(f"  Dialogue:")
        for speaker, text, action in history:
            print(f"    {speaker}: {text[:60]}... [{action.name}]")
        print(f"  Payoffs: M={u_M:.2f}, R={u_R:.2f}")
    
    # Save results
    if save_results:
        print("\n" + "="*80)
        print("Saving Results")
        print("="*80)
        
        run_dir = save_run(
            learned_policy_M=policy_M,
            learned_policy_R=policy_R,
            baseline_metrics=baseline_metrics,
            equilibrium_metrics=equilibrium_metrics,
            training_history=history,
            baseline_examples=None,
            equilibrium_examples=equilibrium_examples,
            run_id=None,  # Auto-generate timestamp ID
        )
        
        print(f"\n✅ Results saved to: {run_dir}")
        print(f"\nTo view results:")
        print(f"  python load_results.py {run_dir.name}")
        print(f"  python view_dialogues.py {run_dir.name}")
    
    print("\n" + "="*80)
    print("Training Complete! 🎉")
    print("="*80 + "\n")
    
    return policy_M, policy_R, history, baseline_metrics, equilibrium_metrics


def main():
    parser = argparse.ArgumentParser(description="Train piKL game with real datasets")
    
    parser.add_argument(
        "dataset",
        nargs="?",
        default="data/processed/fever_claims.jsonl",
        help="Path to processed claims JSONL (default: fever_claims.jsonl)"
    )
    parser.add_argument(
        "--n-iters",
        type=int,
        default=100,
        help="Number of training iterations (default: 100)"
    )
    parser.add_argument(
        "--episodes-per-iter",
        type=int,
        default=50,
        help="Episodes per iteration (default: 50)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED})"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results"
    )
    
    args = parser.parse_args()
    
    # Check if dataset exists
    if not Path(args.dataset).exists():
        print(f"\n❌ Error: Dataset not found: {args.dataset}")
        print("\nAvailable datasets:")
        processed_dir = Path("data/processed")
        if processed_dir.exists():
            for file in processed_dir.glob("*.jsonl"):
                print(f"  - {file}")
        else:
            print("  (none - run prepare_datasets.py first)")
        print("\nExample usage:")
        print("  python train_with_real_data.py data/processed/fever_claims.jsonl")
        return
    
    train_with_dataset(
        dataset_path=args.dataset,
        n_iters=args.n_iters,
        episodes_per_iter=args.episodes_per_iter,
        seed=args.seed,
        save_results=not args.no_save,
    )


if __name__ == "__main__":
    main()

