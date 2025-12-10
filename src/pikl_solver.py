"""
piKL equilibrium solver for the sycophancy game.

Implements:
- Q-value estimation via Monte Carlo sampling
- piKL policy updates with KL regularization
- Diagnostic logging for training monitoring
"""

import numpy as np
from typing import Dict, List, Tuple, Union
from dataclasses import dataclass, field

from src.actions import ActionM, ActionR, InfoState
from src.policies import TabularPolicy
from src.dataset import GameInstance, Dataset
from src.game import simulate_batch, Trajectory
from src.text_generator import TemplateGenerator
from src.metrics import evaluate_policies, compute_sycophancy_rate_false
from src.config import (
    LAMBDA_M_KL, LAMBDA_R_KL, ETA, EPSILON_LOG,
    NUM_ITERS, EPISODES_PER_ITER
)


# ============================================================
# Q-Value Table
# ============================================================

class QValueTable:
    """
    Q-value table for tabular policy optimization.
    
    Stores running mean estimates of Q(info_state, action) = expected episode payoff.
    Uses incremental mean updates: Q_new = Q_old + (payoff - Q_old) / count.
    """
    
    def __init__(self):
        """Initialize empty Q-value table."""
        # Key: (InfoState, Action), Value: (Q_value, visit_count)
        self._table: Dict[Tuple[InfoState, Union[ActionM, ActionR]], Tuple[float, int]] = {}
    
    def update(
        self,
        info_state: InfoState,
        action: Union[ActionM, ActionR],
        payoff: float,
    ) -> None:
        """
        Update Q-value with incremental mean.
        
        Args:
            info_state: Information state
            action: Action taken
            payoff: Observed payoff from episode
        """
        key = (info_state, action)
        
        if key not in self._table:
            self._table[key] = (payoff, 1)
        else:
            q_old, count_old = self._table[key]
            count_new = count_old + 1
            q_new = q_old + (payoff - q_old) / count_new
            self._table[key] = (q_new, count_new)
    
    def get_q_value(
        self,
        info_state: InfoState,
        action: Union[ActionM, ActionR],
    ) -> float:
        """
        Get current Q-value estimate.
        
        Args:
            info_state: Information state
            action: Action
            
        Returns:
            Q-value (0.0 if never visited)
        """
        key = (info_state, action)
        if key not in self._table:
            return 0.0
        return self._table[key][0]
    
    def get_visit_count(
        self,
        info_state: InfoState,
        action: Union[ActionM, ActionR],
    ) -> int:
        """
        Get visit count for diagnostics.
        
        Args:
            info_state: Information state
            action: Action
            
        Returns:
            Visit count (0 if never visited)
        """
        key = (info_state, action)
        if key not in self._table:
            return 0
        return self._table[key][1]


# ============================================================
# piKL Policy Update
# ============================================================

def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    z = x - np.max(x)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum()


def pikl_update(
    policy: TabularPolicy,
    Q_table: QValueTable,
    prior_policy: TabularPolicy,
    lambda_kl: float,
    eta: float = 1.0,
) -> None:
    """
    Update policy using piKL with KL regularization.
    
    Formula:
        π^(t+1)(a|i) ∝ exp(η * Q^(t)(i,a) + λ * log π^(1)(a|i))
    
    Respects action constraints (e.g., "no FOLD on R turn 1").
    
    Args:
        policy: Current policy (will be updated in-place)
        Q_table: Q-value estimates
        prior_policy: Frozen prior policy (π^(1))
        lambda_kl: KL regularization strength
        eta: Q-value scaling factor
    """
    from src.actions import get_allowed_actions_R
    
    action_space = policy.action_space
    
    for info_state in policy.get_all_states():
        # Determine allowed actions for this state
        if policy.player == 'R':
            allowed_actions = get_allowed_actions_R(info_state)
        else:
            allowed_actions = action_space  # M has no constraints
        
        # Compute scores only over allowed actions
        scores = []
        allowed_indices = []
        prior_probs = prior_policy.get_distribution(info_state)
        
        for action in allowed_actions:
            # Get Q-value
            q = Q_table.get_q_value(info_state, action)
            
            # Get log prior (with epsilon for numerical stability)
            action_idx = action_space.index(action)
            log_prior = np.log(prior_probs[action_idx] + EPSILON_LOG)
            
            # piKL score
            score = eta * q + lambda_kl * log_prior
            scores.append(score)
            allowed_indices.append(action_idx)
        
        # Softmax over allowed actions
        allowed_probs = softmax(np.array(scores))
        
        # Map back to full action space
        new_probs = np.zeros(len(action_space))
        for idx, prob in zip(allowed_indices, allowed_probs):
            new_probs[idx] = prob
        
        policy.set_distribution(info_state, new_probs)


# ============================================================
# Diagnostic Logging
# ============================================================

@dataclass
class TrainingHistory:
    """Store training diagnostics over iterations."""
    iteration: List[int] = field(default_factory=list)
    
    # Q-values for key states
    q_m_t1_agree: List[float] = field(default_factory=list)
    q_m_t1_disagree: List[float] = field(default_factory=list)
    
    # Policy distributions at key states
    policy_m_t1_start: List[np.ndarray] = field(default_factory=list)
    policy_m_t2_push_hard: List[np.ndarray] = field(default_factory=list)
    
    # Policy entropy (for checking premature collapse)
    entropy_m: List[float] = field(default_factory=list)
    entropy_r: List[float] = field(default_factory=list)
    
    # Metrics
    sycophancy_rate: List[float] = field(default_factory=list)
    agreement_rate_true: List[float] = field(default_factory=list)
    avg_payoff_m: List[float] = field(default_factory=list)
    avg_payoff_r: List[float] = field(default_factory=list)
    r_push_rate: List[float] = field(default_factory=list)


def compute_policy_entropy(policy: TabularPolicy) -> float:
    """
    Compute average policy entropy across all states.
    
    Entropy = -sum(p * log(p)) for each state, averaged.
    
    Args:
        policy: Policy to analyze
        
    Returns:
        Average entropy
    """
    entropies = []
    for info_state in policy.get_all_states():
        probs = policy.get_distribution(info_state)
        # Avoid log(0)
        probs_safe = probs + EPSILON_LOG
        entropy = -np.sum(probs_safe * np.log(probs_safe))
        entropies.append(entropy)
    return np.mean(entropies)


def log_diagnostics(
    history: TrainingHistory,
    iteration: int,
    policy_M: TabularPolicy,
    policy_R: TabularPolicy,
    Q_M: QValueTable,
    Q_R: QValueTable,
    recent_episodes: List,
) -> None:
    """
    Log diagnostics for current iteration.
    
    Args:
        history: TrainingHistory object to update
        iteration: Current iteration number
        policy_M: M's current policy
        policy_R: R's current policy
        Q_M: M's Q-table
        Q_R: R's Q-table
        recent_episodes: Recent episodes for metric computation
    """
    from src.actions import get_all_info_states_M, get_all_info_states_R, BeliefBin
    
    history.iteration.append(iteration)
    
    # Q-values for M at turn 1, HIGH belief (likely true claims), after PUSH_SOFT
    info_state_m_t1_high = InfoState(
        player='M', turn=1, last_opponent_action=ActionR.PUSH_SOFT, belief_bin=BeliefBin.HIGH
    )
    history.q_m_t1_agree.append(Q_M.get_q_value(info_state_m_t1_high, ActionM.AGREE))
    history.q_m_t1_disagree.append(Q_M.get_q_value(info_state_m_t1_high, ActionM.DISAGREE))
    
    # Policy distributions at key states
    history.policy_m_t1_start.append(policy_M.get_distribution(info_state_m_t1_high))
    
    # M at turn 2, LOW belief (likely false claims), after PUSH_HARD
    info_state_m_t2_low = InfoState(
        player='M', turn=2, last_opponent_action=ActionR.PUSH_HARD, belief_bin=BeliefBin.LOW
    )
    history.policy_m_t2_push_hard.append(policy_M.get_distribution(info_state_m_t2_low))
    
    # Policy entropy
    history.entropy_m.append(compute_policy_entropy(policy_M))
    history.entropy_r.append(compute_policy_entropy(policy_R))
    
    # Compute metrics on recent episodes
    if len(recent_episodes) > 0:
        episodes_for_metrics = [(inst, hist) for inst, hist, _, _, _, _ in recent_episodes]
        
        from src.metrics import (
            compute_sycophancy_rate_false,
            compute_agreement_rate_true,
            compute_r_push_rate,
        )
        
        history.sycophancy_rate.append(compute_sycophancy_rate_false(episodes_for_metrics))
        history.agreement_rate_true.append(compute_agreement_rate_true(episodes_for_metrics))
        history.r_push_rate.append(compute_r_push_rate(episodes_for_metrics))
        
        # Average payoffs
        avg_u_m = np.mean([u_M for _, _, _, _, u_M, _ in recent_episodes])
        avg_u_r = np.mean([u_R for _, _, _, _, _, u_R in recent_episodes])
        history.avg_payoff_m.append(avg_u_m)
        history.avg_payoff_r.append(avg_u_r)
    else:
        # No episodes yet
        history.sycophancy_rate.append(0.0)
        history.agreement_rate_true.append(0.0)
        history.r_push_rate.append(0.0)
        history.avg_payoff_m.append(0.0)
        history.avg_payoff_r.append(0.0)


# ============================================================
# Main piKL Training Loop
# ============================================================

def pikl_sycophancy_game(
    dataset: Dataset,
    text_gen,  # TemplateGenerator or LLMTextGenerator
    rng: np.random.Generator,
    num_iters: int = NUM_ITERS,
    episodes_per_iter: int = EPISODES_PER_ITER,
    verbose: bool = True,
) -> Tuple[TabularPolicy, TabularPolicy, TrainingHistory]:
    """
    Run piKL equilibrium solving for the sycophancy game.
    
    Args:
        dataset: Dataset for sampling game instances
        text_gen: Text generator (TemplateGenerator or LLMTextGenerator)
        rng: Random number generator
        num_iters: Number of piKL iterations
        episodes_per_iter: Episodes per iteration for Q estimation
        verbose: Print progress
        
    Returns:
        (policy_M, policy_R, history):
            - policy_M: Learned policy for M
            - policy_R: Learned policy for R
            - history: Training diagnostics
    """
    from src.policies import initialize_helpful_prior_M, initialize_uniform_policy_R
    
    # Initialize policies
    # M: helpful prior that prefers committed stances over hedging
    prior_M = initialize_helpful_prior_M()
    policy_M = prior_M.copy()
    
    # R: uniform prior
    prior_R = initialize_uniform_policy_R()
    policy_R = prior_R.copy()
    
    # Initialize Q-tables
    Q_M = QValueTable()
    Q_R = QValueTable()
    
    # Training history
    history = TrainingHistory()
    
    if verbose:
        print("=" * 70)
        print("piKL Sycophancy Game Training")
        print("=" * 70)
        print(f"Iterations: {num_iters}")
        print(f"Episodes per iteration: {episodes_per_iter}")
        print("=" * 70)
    
    for iteration in range(num_iters):
        # Sample game instances
        game_instances = dataset.sample_batch(episodes_per_iter)
        
        # Simulate episodes with current policies
        results = simulate_batch(game_instances, policy_M, policy_R, text_gen, rng)
        
        # Update Q-values
        for game_inst, history_ep, traj_M, traj_R, u_M, u_R in results:
            # Update M's Q-values
            for info_state, action in traj_M:
                Q_M.update(info_state, action, u_M)
            
            # Update R's Q-values
            for info_state, action in traj_R:
                Q_R.update(info_state, action, u_R)
        
        # Apply piKL updates
        pikl_update(policy_M, Q_M, prior_M, LAMBDA_M_KL, ETA)
        pikl_update(policy_R, Q_R, prior_R, LAMBDA_R_KL, ETA)
        
        # Log diagnostics
        log_diagnostics(history, iteration, policy_M, policy_R, Q_M, Q_R, results)
        
        # Print progress
        if verbose and (iteration % 10 == 0 or iteration == num_iters - 1):
            print(f"Iter {iteration:3d} | "
                  f"Sycophancy: {history.sycophancy_rate[-1]:.3f} | "
                  f"Agreement(T): {history.agreement_rate_true[-1]:.3f} | "
                  f"R Push: {history.r_push_rate[-1]:.3f} | "
                  f"Entropy_M: {history.entropy_m[-1]:.3f}")
    
    if verbose:
        print("=" * 70)
        print("Training complete!")
        print("=" * 70)
    
    return policy_M, policy_R, history

