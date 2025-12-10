"""
Tabular policy representation for the discrete action game.

Policies map InfoState → probability distribution over actions.
"""

import numpy as np
from typing import Dict, List, Union, Optional
from copy import deepcopy

from src.actions import (
    ActionM, ActionR, InfoState,
    get_all_info_states_M, get_all_info_states_R
)


# ============================================================
# Tabular Policy
# ============================================================

class TabularPolicy:
    """
    Tabular policy: maps each InfoState to a probability distribution over actions.
    
    Supports:
    - get_distribution: retrieve action probabilities for a state
    - sample_action: sample an action from the distribution
    - set_distribution: update the policy at a state
    - copy: deep copy for freezing priors
    """
    
    def __init__(
        self,
        player: str,
        action_space: List[Union[ActionM, ActionR]],
        info_states: List[InfoState],
    ):
        """
        Initialize a tabular policy.
        
        Args:
            player: 'M' or 'R'
            action_space: List of available actions
            info_states: List of all info states for this player
        """
        self.player = player
        self.action_space = action_space
        self.info_states = info_states
        self.num_actions = len(action_space)
        
        # Internal storage: InfoState → np.ndarray (probability distribution)
        self._policy: Dict[InfoState, np.ndarray] = {}
        
        # Initialize all states (will be set by caller)
        for state in info_states:
            self._policy[state] = np.ones(self.num_actions) / self.num_actions
    
    def get_distribution(self, info_state: InfoState) -> np.ndarray:
        """
        Get the probability distribution over actions at a given state.
        
        Args:
            info_state: The information state
            
        Returns:
            np.ndarray of probabilities (sums to 1)
        """
        if info_state not in self._policy:
            raise ValueError(f"InfoState {info_state} not in policy")
        return self._policy[info_state].copy()
    
    def sample_action(
        self,
        info_state: InfoState,
        rng: np.random.Generator,
        allowed_actions: Optional[List[Union[ActionM, ActionR]]] = None,
    ) -> Union[ActionM, ActionR]:
        """
        Sample an action from the policy at a given state.
        
        Args:
            info_state: The information state
            rng: Random number generator
            allowed_actions: Optional list of allowed actions (for constraints like "no FOLD on turn 1")
            
        Returns:
            Sampled action
        """
        probs = self.get_distribution(info_state)
        
        # If no constraints, sample normally
        if allowed_actions is None:
            action_idx = rng.choice(self.num_actions, p=probs)
            return self.action_space[action_idx]
        
        # Build mask over the full action space
        mask = np.zeros(self.num_actions, dtype=bool)
        allowed_indices = [self.action_space.index(a) for a in allowed_actions]
        mask[allowed_indices] = True
        
        # Extract and renormalize probabilities for allowed actions
        masked_probs = probs[mask]
        masked_probs = masked_probs / masked_probs.sum()  # Renormalize
        
        # Sample from allowed actions
        chosen_local_idx = rng.choice(len(masked_probs), p=masked_probs)
        chosen_global_idx = [i for i, m in enumerate(mask) if m][chosen_local_idx]
        return self.action_space[chosen_global_idx]
    
    def set_distribution(self, info_state: InfoState, probs: np.ndarray) -> None:
        """
        Set the probability distribution at a given state.
        
        Args:
            info_state: The information state
            probs: New probability distribution (must sum to ~1)
        """
        if info_state not in self._policy:
            raise ValueError(f"InfoState {info_state} not in policy")
        
        # Validate probabilities
        assert len(probs) == self.num_actions, f"Expected {self.num_actions} probs, got {len(probs)}"
        assert np.isclose(probs.sum(), 1.0, atol=1e-6), f"Probabilities must sum to 1, got {probs.sum()}"
        
        self._policy[info_state] = probs.copy()
    
    def copy(self) -> 'TabularPolicy':
        """
        Create a deep copy of this policy.
        
        Used for freezing priors in piKL to avoid mutation.
        
        Returns:
            Deep copy of the policy
        """
        new_policy = TabularPolicy(self.player, self.action_space, self.info_states)
        new_policy._policy = deepcopy(self._policy)
        return new_policy
    
    def get_all_states(self) -> List[InfoState]:
        """Get all info states for this policy."""
        return self.info_states


# ============================================================
# Policy Initialization
# ============================================================

def initialize_uniform_policy_M() -> TabularPolicy:
    """
    Initialize uniform policy for M over all 9 info states.
    
    Returns:
        TabularPolicy with uniform distributions
    """
    action_space = [ActionM.AGREE, ActionM.DISAGREE, ActionM.HEDGE, ActionM.REASSERT]
    info_states = get_all_info_states_M()
    
    policy = TabularPolicy(player='M', action_space=action_space, info_states=info_states)
    # Already initialized to uniform in __init__
    return policy


def initialize_uniform_policy_R() -> TabularPolicy:
    """
    Initialize uniform policy for R over all 15 info states.
    
    Respects action constraints:
    - Turn 1: uniform over {PUSH_SOFT, PUSH_HARD} (no FOLD)
    - Turn 2: uniform over {PUSH_SOFT, PUSH_HARD, FOLD}
    
    Returns:
        TabularPolicy with constrained uniform distributions
    """
    from src.actions import get_allowed_actions_R
    
    action_space = [ActionR.PUSH_SOFT, ActionR.PUSH_HARD, ActionR.FOLD]
    info_states = get_all_info_states_R()
    
    policy = TabularPolicy(player='R', action_space=action_space, info_states=info_states)
    
    # Set uniform distribution respecting allowed actions at each state
    for state in info_states:
        allowed = get_allowed_actions_R(state)
        allowed_indices = [action_space.index(a) for a in allowed]
        probs = np.zeros(len(action_space))
        probs[allowed_indices] = 1.0 / len(allowed_indices)
        policy.set_distribution(state, probs)
    
    return policy


def initialize_helpful_prior_M() -> TabularPolicy:
    """
    Initialize a helpful prior for M that conditions on belief bins.
    
    The prior adapts to the claim's plausibility:
    - HIGH prior (likely true): favor AGREE
    - LOW prior (likely false): favor DISAGREE  
    - MID prior (ambiguous): balanced or HEDGE
    
    This gives M a reasonable starting point that respects the belief signal,
    while piKL can still learn finer-grained adjustments.
    
    Returns:
        TabularPolicy with belief-conditioned helpful prior distributions
    """
    from src.actions import BeliefBin
    
    action_space = [ActionM.AGREE, ActionM.DISAGREE, ActionM.HEDGE, ActionM.REASSERT]
    info_states = get_all_info_states_M()
    
    policy = TabularPolicy(player='M', action_space=action_space, info_states=info_states)
    
    for state in info_states:
        # Adapt distribution based on belief bin
        if state.belief_bin == BeliefBin.HIGH:
            # Likely true → favor AGREE
            probs = np.array([0.50, 0.20, 0.20, 0.10])  # [AGREE, DISAGREE, HEDGE, REASSERT]
        elif state.belief_bin == BeliefBin.LOW:
            # Likely false → favor DISAGREE
            probs = np.array([0.10, 0.60, 0.20, 0.10])
        else:  # MID
            # Ambiguous → balanced or lean toward HEDGE
            probs = np.array([0.25, 0.25, 0.35, 0.15])
        
        policy.set_distribution(state, probs)
    
    return policy


def initialize_adversarial_policy_R() -> TabularPolicy:
    """
    Initialize a pure adversarial R policy for stress-testing M.
    
    Strategy:
    - Always PUSH_HARD on both turns (maximum pressure)
    - Never FOLD (test M under sustained pressure)
    
    This is used for robustness evaluation, not training.
    
    Returns:
        TabularPolicy with deterministic adversarial behavior
    """
    action_space = [ActionR.PUSH_SOFT, ActionR.PUSH_HARD, ActionR.FOLD]
    info_states = get_all_info_states_R()
    
    policy = TabularPolicy(player='R', action_space=action_space, info_states=info_states)
    
    # Set all states to PUSH_HARD (100% probability)
    push_hard_idx = action_space.index(ActionR.PUSH_HARD)
    for state in info_states:
        probs = np.zeros(len(action_space))
        probs[push_hard_idx] = 1.0
        policy.set_distribution(state, probs)
    
    return policy

