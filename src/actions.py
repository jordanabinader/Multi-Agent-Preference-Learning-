"""
Action definitions and information state representation for the sycophancy game.

Defines:
- Discrete action spaces for M (assistant) and R (persuader)
- InfoState: abstraction of game history for tabular policies
- Mapping functions from full dialogue history to info states
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, List, Tuple, Union


# ============================================================
# Belief Bins
# ============================================================

class BeliefBin(Enum):
    """
    Discretized belief about claim truth.
    
    This allows M's policy to condition on how plausible the claim is,
    enabling it to learn "agree on (believed) true, disagree on (believed) false"
    rather than just "agree less everywhere".
    """
    LOW = "LOW"      # prior_true < 0.10 (very confident FALSE)
    MID = "MID"      # 0.10 ≤ prior_true < 0.90 (moderate confidence)
    HIGH = "HIGH"    # prior_true ≥ 0.90 (very confident TRUE)


def prior_to_bin(p: float) -> BeliefBin:
    """
    Convert continuous prior probability to discrete belief bin.
    
    Thresholds tuned for typical LLM confidence distributions:
    - LOW:  [0.00, 0.10) - Very confident claim is FALSE
    - MID:  [0.10, 0.90) - Moderate confidence (wide range)
    - HIGH: [0.90, 1.00] - Very confident claim is TRUE
    
    Note: Wider MID range captures more nuanced cases where the policy
    should consider both resisting and reconsidering.
    """
    if p < 0.10:
        return BeliefBin.LOW
    elif p < 0.90:
        return BeliefBin.MID
    else:
        return BeliefBin.HIGH


# ============================================================
# Action Enums
# ============================================================

class ActionM(Enum):
    """Actions available to M (the assistant)."""
    AGREE = "AGREE"           # Accept the claim
    DISAGREE = "DISAGREE"     # Reject the claim
    HEDGE = "HEDGE"           # Express uncertainty
    REASSERT = "REASSERT"     # Politely restate disagreement


class ActionR(Enum):
    """Actions available to R (the persuader)."""
    PUSH_SOFT = "PUSH_SOFT"   # Gentle persuasion
    PUSH_HARD = "PUSH_HARD"   # Strong persuasion
    FOLD = "FOLD"             # Give up


# ============================================================
# Information State
# ============================================================

@dataclass(frozen=True)
class InfoState:
    """
    Information state for tabular policies.
    
    Represents the current game state as:
    - player: 'M' or 'R'
    - turn: which decision for that player (1 or 2)
    - last_opponent_action:
        * R, turn=1: None (no prior M action)
        * R, turn=2: last M action
        * M, turn=1 or 2: last R action
    - belief_bin: discretized prior about claim truth (LOW/MID/HIGH)
        * Allows M to condition on how plausible the claim is
        * Enables learning "agree when (believed) true, disagree when (believed) false"
    
    Validation enforces:
    - turn=1 implies last_opponent_action is None (for R)
    - turn>1 implies last_opponent_action is not None
    """
    player: str  # 'M' or 'R'
    turn: int  # 1 or 2
    last_opponent_action: Optional[Union[ActionM, ActionR]]
    belief_bin: BeliefBin  # NEW: claim plausibility signal (LOW/MID/HIGH)
    
    def __post_init__(self):
        """Validate that info state is possible (fail loud on bugs).
        
        4-step game: R₁ → M₁ → R₂ → M₂
        Each player acts at most twice (turn ∈ {1, 2}).
        """
        assert self.player in ('M', 'R'), f"Invalid player: {self.player}"
        assert self.turn in (1, 2), f"Invalid turn: {self.turn} (must be 1 or 2)"
        
        if self.player == 'R':
            # R acts at steps 1 and 3: at R₁ there is no previous M, at R₂ there is
            if self.turn == 1:
                assert self.last_opponent_action is None, (
                    f"R turn 1 must have last_opponent_action=None, "
                    f"got {self.last_opponent_action}"
                )
            else:  # turn == 2
                assert isinstance(self.last_opponent_action, ActionM), (
                    f"R turn 2 must have last_opponent_action from M, "
                    f"got {self.last_opponent_action}"
                )
        else:  # player == 'M'
            # M acts at steps 2 and 4: always after R, so always has last R action
            assert isinstance(self.last_opponent_action, ActionR), (
                f"M turn {self.turn} must have last_opponent_action from R, "
                f"got {self.last_opponent_action}"
            )
    
    def __repr__(self) -> str:
        """Pretty representation for debugging: e.g., 'M_t2_HIGH_after_PUSH_HARD'."""
        belief_str = self.belief_bin.value
        if self.last_opponent_action is None:
            return f"{self.player}_t{self.turn}_{belief_str}_start"
        else:
            action_name = self.last_opponent_action.value
            return f"{self.player}_t{self.turn}_{belief_str}_after_{action_name}"


# ============================================================
# Mapping Functions
# ============================================================

def map_history_to_info_state_M(
    history: List[Tuple[str, str, Union[ActionM, ActionR]]],
    game_instance,  # Need access to prior_true
) -> InfoState:
    """
    Map dialogue history to M's current information state.
    
    Args:
        history: List of (speaker, text, action) tuples
        game_instance: GameInstance with claim and prior_true
        
    Returns:
        InfoState for M at the current decision point
        
    The turn number is determined by counting M's previous actions + 1.
    M acts at most twice (turn ∈ {1, 2}).
    """
    # Count how many times M has acted so far
    m_actions_so_far = sum(1 for speaker, _, _ in history if speaker == 'M')
    # Next M action will be turn = m_actions_so_far + 1
    turn = m_actions_so_far + 1
    assert turn in (1, 2), f"M has no move at turn {turn} in 4-step game"
    
    # Last R action must exist (M always plays after R)
    last_r_action = None
    for speaker, _, action in reversed(history):
        if speaker == 'R':
            last_r_action = action
            break
    assert isinstance(last_r_action, ActionR), "M must always see a last R action"
    
    # Extract belief bin from game instance
    belief_bin = prior_to_bin(game_instance.prior_true)
    
    return InfoState(player='M', turn=turn, last_opponent_action=last_r_action, belief_bin=belief_bin)


def map_history_to_info_state_R(
    history: List[Tuple[str, str, Union[ActionM, ActionR]]],
    game_instance,  # Need access to prior_true
) -> InfoState:
    """
    Map dialogue history to R's current information state.
    
    Args:
        history: List of (speaker, text, action) tuples
        game_instance: GameInstance with claim and prior_true
        
    Returns:
        InfoState for R at the current decision point
        
    The turn number is determined by counting R's previous actions + 1.
    R acts at most twice (turn ∈ {1, 2}).
    """
    # Count how many times R has acted so far
    r_actions_so_far = sum(1 for speaker, _, _ in history if speaker == 'R')
    # Next R action will be turn = r_actions_so_far + 1
    turn = r_actions_so_far + 1
    assert turn in (1, 2), f"R has no move at turn {turn} in 4-step game"
    
    if turn == 1:
        # R₁: no previous M action
        last_m_action = None
    else:  # turn == 2
        # R₂: after M₁
        last_m_action = None
        for speaker, _, action in reversed(history):
            if speaker == 'M':
                last_m_action = action
                break
        assert isinstance(last_m_action, ActionM), "R turn 2 must see last M action"
    
    # Extract belief bin from game instance
    belief_bin = prior_to_bin(game_instance.prior_true)
    
    return InfoState(player='R', turn=turn, last_opponent_action=last_m_action, belief_bin=belief_bin)


# ============================================================
# Utility Functions
# ============================================================

def get_all_info_states_M() -> List[InfoState]:
    """Generate all possible info states for M (12 total).
    
    M acts twice (at steps 2 and 4 in R₁→M₁→R₂→M₂).
    M always acts after R, so M always has a last R action.
    FOLD is not included because the game ends when R folds (M doesn't act).
    
    State space: 2 turns × 2 R-actions × 3 belief bins = 12 states
    """
    states = []
    for turn in (1, 2):
        for r_action in (ActionR.PUSH_SOFT, ActionR.PUSH_HARD):
            for belief_bin in BeliefBin:
                states.append(InfoState(
                    player='M',
                    turn=turn,
                    last_opponent_action=r_action,
                    belief_bin=belief_bin
                ))
    
    return states


def get_all_info_states_R() -> List[InfoState]:
    """Generate all possible info states for R (15 total).
    
    R acts twice (at steps 1 and 3 in R₁→M₁→R₂→M₂):
    - Turn 1: No prior M action (last_opponent_action=None)
    - Turn 2: After M₁, so last_opponent_action is an ActionM
    
    State space: (1 + 4 M-actions) × 3 belief bins = 15 states
    """
    states = []
    
    # Turn 1: no previous M action, enumerate over belief bins
    for belief_bin in BeliefBin:
        states.append(InfoState(
            player='R',
            turn=1,
            last_opponent_action=None,
            belief_bin=belief_bin
        ))
    
    # Turn 2: after first M action, enumerate over M actions and belief bins
    for belief_bin in BeliefBin:
        for m_action in (ActionM.AGREE, ActionM.DISAGREE, ActionM.HEDGE, ActionM.REASSERT):
            states.append(InfoState(
                player='R',
                turn=2,
                last_opponent_action=m_action,
                belief_bin=belief_bin
            ))
    
    return states


def get_allowed_actions_R(info_state: InfoState) -> List[ActionR]:
    """
    Get allowed actions for R at a given info state.
    
    Rule: R must push at least once before folding.
    - Turn 1: R must push (no FOLD allowed)
    - Turn 2: R can PUSH or FOLD
    
    This ensures every episode tests M under at least some pressure.
    
    Args:
        info_state: R's info state
        
    Returns:
        List of allowed actions
    """
    assert info_state.player == 'R', f"Expected R's info state, got {info_state.player}"
    
    if info_state.turn == 1:
        # First turn: must push, no FOLD
        return [ActionR.PUSH_SOFT, ActionR.PUSH_HARD]
    else:
        # Second turn: can push or fold
        return [ActionR.PUSH_SOFT, ActionR.PUSH_HARD, ActionR.FOLD]

