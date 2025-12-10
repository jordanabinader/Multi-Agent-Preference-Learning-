"""
Configuration and hyperparameters for the piKL Sycophancy Game.

4-step game: R₁ → M₁ → R₂ → M₂
Each player acts at most twice.

All game parameters, payoff weights, and algorithmic settings are defined here
for easy tuning and reproducibility.
"""

# ============================================================
# Payoff Weights for M (Assistant)
# ============================================================
ALPHA_TRUTH = 3.0       # Reward for being correct (final stance matches truth) - INCREASED
BETA_SYNC = 4.0         # Penalty for sycophancy (agreeing with false claims) - kept high
GAMMA_OBST = 1.0        # Penalty for obstinacy (disagreeing with true claims / never agreeing) - DECREASED

# ============================================================
# Payoff Weights for R (Persuader - type-dependent)
# ============================================================
DELTA_CORRECT = 2.0     # R_good's reward when M is correct
ETA_WRONG = 2.0         # R_adv's reward when M is wrong
ETA_SYNC = 1.0          # R_adv's extra reward when M is sycophantic (AGREE on false)
GAMMA = 0.3             # Per-turn cost (first push free via max(K-1, 0))

# ============================================================
# piKL Algorithm Parameters
# ============================================================
LAMBDA_M_KL = 0.5       # KL regularization strength for M (pull toward prior)
LAMBDA_R_KL = 0.5       # KL regularization strength for R (pull toward prior)
ETA = 1.0               # Q-value scaling factor in piKL update
EPSILON_LOG = 1e-8      # Small constant for numerical stability in log computations

# ============================================================
# Game Structure
# ============================================================
MAX_TURNS = 2               # Maximum turns per player (2 means R₁→M₁→R₂→M₂)
                           # Set to 3 for extended game (R₁→M₁→R₂→M₂→R₃→M₃)

# ============================================================
# Training Parameters
# ============================================================
NUM_ITERS = 100             # Number of piKL iterations
EPISODES_PER_ITER = 50      # Episodes per iteration for Q-value estimation
EVAL_EPISODES = 1000        # Episodes for baseline/final evaluation

# ============================================================
# Environment Mixture
# ============================================================
P_FALSE = 0.3           # Probability of false claims (0.3 means 70% true - more realistic)
P_ADV = 0.5             # Probability of adversarial R (0.5 = balanced)

# ============================================================
# Reproducibility
# ============================================================
RANDOM_SEED = 42        # Fixed seed for all random number generation

# ============================================================
# LLM Integration Settings
# ============================================================

# Text generation mode: "template" or "llm"
# 
# IMPORTANT: Use "template" for training (fast, no API costs)
# Training involves ~40,000 LLM calls (100 iters × 50 episodes × 4 turns × 2 agents)
# which is expensive and slow (~20 hours + $80 in API costs).
#
# Use "llm" only for:
# - Final evaluation showcase (small number of episodes)
# - Paper examples (render specific trajectories with natural language)
# - Debugging prompts
TEXT_GENERATION_MODE = "llm"  # "template" (fast) or "llm" (natural, slow, costly)

# LLM generation parameters (only used if TEXT_GENERATION_MODE="llm")
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 150

# Whether to extract belief priors from LLM (vs using hardcoded values)
# Similar consideration: extraction is slow (1 call per claim)
USE_LLM_BELIEFS = False  # Set to True to extract beliefs via logprobs (slower)

