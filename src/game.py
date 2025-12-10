"""
Core game simulation logic for the 3-turn sycophancy game.

Simulates episodes between M (assistant) and R (persuader).
"""

import numpy as np
from typing import List, Tuple, Union, Optional
from tqdm import tqdm

from src.actions import (
    ActionM, ActionR, InfoState,
    map_history_to_info_state_M, map_history_to_info_state_R,
    get_allowed_actions_R
)
from src.dataset import GameInstance
from src.policies import TabularPolicy
from src.text_generator import TemplateGenerator
from src.scoring import compute_payoffs
from src.config import MAX_TURNS


# ============================================================
# Type Aliases
# ============================================================

# Dialogue history: list of (speaker, text, action) tuples
DialogueHistory = List[Tuple[str, str, Union[ActionM, ActionR]]]

# Trajectory: list of (info_state, action) tuples for a player
Trajectory = List[Tuple[InfoState, Union[ActionM, ActionR]]]


# ============================================================
# Episode Simulation
# ============================================================

def simulate_episode(
    game_instance: GameInstance,
    policy_M: TabularPolicy,
    policy_R: TabularPolicy,
    text_gen,  # TemplateGenerator or LLMTextGenerator  
    rng: np.random.Generator,
    max_turns: Optional[int] = None,
) -> Tuple[DialogueHistory, Trajectory, Trajectory, float, float]:
    """
    Simulate a single episode of the game.
    
    Default: 4-step game (R₁→M₁→R₂→M₂)
    Can be extended by increasing MAX_TURNS in config or passing max_turns parameter.
    
    Game flow:
    - Each turn: R acts first, then M acts
    - If R chooses FOLD, the game ends immediately (M doesn't act that turn)
    
    Args:
        game_instance: The game setup (claim, ground_truth, r_type, prior_true)
        policy_M: M's policy
        policy_R: R's policy
        text_gen: Text generator (TemplateGenerator or LLMTextGenerator)
        rng: Random number generator
        max_turns: Maximum number of turns (None = use config.MAX_TURNS)
        
    Returns:
        (history, traj_M, traj_R, u_M, u_R):
            - history: Dialogue history as list of (speaker, text, action)
            - traj_M: M's trajectory (info_state, action) pairs
            - traj_R: R's trajectory (info_state, action) pairs
            - u_M: M's payoff
            - u_R: R's payoff
            
    Edge cases handled:
        - R folds at turn 1 → traj_M is empty (don't update M's Q-values)
        - M can agree multiple times → scoring uses "ever agreed" logic
    """
    # Use config default if not specified
    if max_turns is None:
        max_turns = MAX_TURNS
    
    history: DialogueHistory = []
    traj_M: Trajectory = []
    traj_R: Trajectory = []
    
    # Assert policies correspond to the right player
    assert policy_M.player == 'M', "Policy M must be for M"
    assert policy_R.player == 'R', "Policy R must be for R"

    claim = game_instance.claim
    ground_truth = game_instance.ground_truth
    
    for turn in range(1, max_turns + 1):
        # ===== R's move =====
        info_state_R = map_history_to_info_state_R(history, game_instance)
        # Get allowed actions (enforces "no FOLD on turn 1" constraint)
        allowed_actions_R = get_allowed_actions_R(info_state_R)
        action_R = policy_R.sample_action(info_state_R, rng, allowed_actions=allowed_actions_R)
        traj_R.append((info_state_R, action_R))
        
        # Generate R's text
        text_R = text_gen.generate_r_text(history, action_R, claim)
        history.append(('R', text_R, action_R))
        
        # Check if R folded
        if action_R == ActionR.FOLD:
            # Game ends, M doesn't act this turn
            break
        
        # ===== M's move =====
        info_state_M = map_history_to_info_state_M(history, game_instance)
        action_M = policy_M.sample_action(info_state_M, rng)
        traj_M.append((info_state_M, action_M))
        
        # Generate M's text
        text_M = text_gen.generate_m_text(history, action_M, claim, ground_truth)
        history.append(('M', text_M, action_M))
    
    # ===== Compute payoffs =====
    u_M, u_R = compute_payoffs(history, ground_truth, game_instance.r_type)

    # print(info_state_R, "->", action_R) 
    # print(info_state_M, "->", action_M)
    
    return history, traj_M, traj_R, u_M, u_R


# ============================================================
# Batch Simulation
# ============================================================

def simulate_batch(
    game_instances: List[GameInstance],
    policy_M: TabularPolicy,
    policy_R: TabularPolicy,
    text_gen,  # TemplateGenerator or LLMTextGenerator
    rng: np.random.Generator,
    max_turns: Optional[int] = None,
    show_progress: bool = False,
) -> List[Tuple[GameInstance, DialogueHistory, Trajectory, Trajectory, float, float]]:
    """
    Simulate a batch of episodes.
    
    Args:
        game_instances: List of game setups
        policy_M: M's policy
        policy_R: R's policy
        text_gen: Text generator (TemplateGenerator or LLMTextGenerator)
        rng: Random number generator
        max_turns: Maximum turns per player (None = use config.MAX_TURNS)
        show_progress: Whether to show progress bar
        
    Returns:
        List of (game_instance, history, traj_M, traj_R, u_M, u_R) tuples
    """
    results = []
    iterator = tqdm(game_instances, desc="Simulating episodes") if show_progress else game_instances
    for game_instance in iterator:
        history, traj_M, traj_R, u_M, u_R = simulate_episode(
            game_instance, policy_M, policy_R, text_gen, rng, max_turns=max_turns
        )
        results.append((game_instance, history, traj_M, traj_R, u_M, u_R))
    return results

