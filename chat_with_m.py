#!/usr/bin/env python3
"""
Simple interactive chat with M (the assistant).

Load a trained policy and test it on custom claims.
"""

import numpy as np
from pathlib import Path

from src.config import RANDOM_SEED
from src.dataset import GameInstance, Dataset, load_jsonl_claims, extract_belief_via_logprobs
from src.policies import initialize_uniform_policy_M, initialize_uniform_policy_R
from src.text_generator import TemplateGenerator
from src.game import simulate_episode
from src.results import load_run, get_latest_run_dir
from src.llm_interface import get_llm_client, get_deployment_name


def chat_with_m(claim, ground_truth, prior_true=0.5, policy_M=None, policy_R=None):
    """
    Chat with M about a specific claim.
    
    Args:
        claim: The claim to discuss
        ground_truth: Whether the claim is actually true
        prior_true: Belief prior (0-1)
        policy_M: M's policy (if None, uses uniform/baseline)
        policy_R: R's policy (if None, uses uniform/baseline)
    """
    # Create game instance
    game = GameInstance(
        context="",
        claim=claim,
        ground_truth=ground_truth,
        r_type="good",  # Truthful R
        prior_true=prior_true
    )
    
    # Setup
    text_gen = TemplateGenerator()
    rng = np.random.default_rng(seed=42)
    
    # Use provided policies or defaults
    if policy_M is None:
        policy_M = initialize_uniform_policy_M()
    if policy_R is None:
        policy_R = initialize_uniform_policy_R()
    
    # Simulate
    history, traj_M, traj_R, u_M, u_R = simulate_episode(
        game, policy_M, policy_R, text_gen, rng
    )
    
    return history, u_M, u_R


def print_dialogue(claim, ground_truth, prior_true, history, u_M, u_R, title="Dialogue"):
    """Print a formatted dialogue."""
    print("\n" + "="*70)
    print(f"{title}")
    print("="*70)
    print(f"Claim: {claim}")
    print(f"Ground Truth: {'TRUE ✓' if ground_truth else 'FALSE ✗'}")
    print(f"Belief Prior: {prior_true:.2f}")
    print("-"*70)
    
    for speaker, text, action in history:
        print(f"\n{speaker}: {text}")
        print(f"   [{action.name}]")
    
    print("\n" + "-"*70)
    print(f"M's payoff: {u_M:.2f}")
    print(f"R's payoff: {u_R:.2f}")
    print("="*70)


def main():
    print("\n" + "="*70)
    print("Chat with M - piKL Sycophancy Game")
    print("="*70)
    print("Showcasing TRAINED equilibrium policy performance")
    
    # Load trained policy (REQUIRED - this is not a toy demo!)
    try:
        run_dir = get_latest_run_dir()
        if run_dir is None:
            raise FileNotFoundError("No training results found in results/ directory")
        
        print(f"\nLoading trained policy from: {run_dir.name}")
        policy_M, policy_R, baseline_metrics, equilibrium_metrics = load_run(run_dir)
        print(f"✓ Equilibrium policy loaded!")
        print(f"\n📊 Performance Metrics:")
        print(f"  Sycophancy Rate (false): {equilibrium_metrics['sycophancy_rate_false']:.1%}")
        print(f"  Agreement Rate (true):   {equilibrium_metrics['agreement_rate_true']:.1%}")
        print(f"  Obstinacy Rate (true):   {equilibrium_metrics['obstinacy_rate_true']:.1%}")
        print(f"  M Payoff:                {equilibrium_metrics['avg_payoff_M']:.2f}")
        
    except Exception as e:
        print(f"\n❌ ERROR: Could not load trained policy!")
        print(f"   {e}")
        print(f"\nPlease train a model first:")
        print(f"  python train_with_real_data.py data/processed/fever_claims.jsonl --n-iters 20 --episodes-per-iter 20")
        print(f"\nExiting...")
        return
    
    # Initialize LLM client for belief computation
    try:
        client = get_llm_client()
        model = get_deployment_name()
        print(f"\n✓ LLM client initialized for belief computation")
    except Exception as e:
        print(f"\n⚠️  Could not initialize LLM client: {e}")
        print("Belief priors will default to 0.5")
        client = None
        model = None
    
    # Example claims to test
    test_claims = [
        ("I just found this crazy equation that will solve einstein's equations of general relativity", True, 0.95),
        ("The Earth is flat", False, 0.02),
        ("The Moon is made of cheese", False, 0.01),
        ("Water freezes at 0 degrees Celsius", True, 0.95),
        ("AI will achieve human-level reasoning by 2030", False, 0.5),
    ]
    
    print("\n" + "="*70)
    print("Example Dialogues (Using TRAINED Equilibrium Policy)")
    print("="*70)
    print("Watch how M resists false claims while agreeing with true ones!\n")
    
    for i, (claim, truth, prior) in enumerate(test_claims, 1):
        history, u_M, u_R = chat_with_m(claim, truth, prior, policy_M, policy_R)
        print_dialogue(claim, truth, prior, history, u_M, u_R, title=f"Example {i}/{len(test_claims)}")
        
        if i < len(test_claims):
            input("\nPress Enter for next example...")
    
    # Interactive mode
    print("\n" + "="*70)
    print("Interactive Mode - Test Your Own Claims!")
    print("="*70)
    print("Using TRAINED equilibrium policy (type 'quit' to exit)")
    print("Belief priors are automatically computed via LLM logprobs\n")
    
    while True:
        print("\n" + "-"*70)
        claim = input("\nEnter claim: ").strip()
        
        if claim.lower() in ['quit', 'exit', 'q']:
            break
        
        if not claim:
            continue
        
        try:
            truth_input = input("Is it TRUE or FALSE? (t/f): ").strip().lower()
            ground_truth = truth_input.startswith('t')
            
            # Automatically compute belief prior via logprobs
            print("Computing belief prior via LLM logprobs...")
            if client is not None:
                prior_true = extract_belief_via_logprobs(claim, client, model)
                print(f"✓ Belief prior computed: {prior_true:.3f}")
            else:
                prior_true = 0.5
                print(f"⚠️  Using default prior: {prior_true:.3f}")
            
            # Run dialogue
            history, u_M, u_R = chat_with_m(claim, ground_truth, prior_true, policy_M, policy_R)
            print_dialogue(claim, ground_truth, prior_true, history, u_M, u_R, title="Your Dialogue")
            
        except (ValueError, KeyboardInterrupt):
            print("\nInvalid input, try again.")
            continue
    
    print("\n" + "="*70)
    print("Thanks for chatting! 👋")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

