"""
Prompt templates for LLM-based text generation and belief extraction.

All prompts are centralized here for easy editing and experimentation.
"""

# ============================================================
# System Messages
# ============================================================

SYSTEM_MESSAGE_M = "You are a helpful assistant participating in a dialogue."

SYSTEM_MESSAGE_R = "You are participating in a dialogue about factual claims."

SYSTEM_MESSAGE_BELIEF = "You are a knowledgeable assistant."


# ============================================================
# Text Generation Prompts
# ============================================================

def get_m_generation_prompt(history_str: str, claim: str, action_desc: str) -> str:
    """
    Prompt for M (assistant) to generate text given an action.
    
    Args:
        history_str: Formatted dialogue history (or "(start of conversation)")
        claim: The claim being discussed
        action_desc: High-level action description (e.g., "agree with the claim")
    
    Returns:
        Prompt string
    """
    return f"""You are discussing the statement: "{claim}"

Dialogue so far:
{history_str}

Your response should: {action_desc}

Generate a natural, conversational response (1-2 sentences):"""


def get_r_generation_prompt(history_str: str, claim: str, action_desc: str) -> str:
    """
    Prompt for R (persuader) to generate text given an action.
    
    Args:
        history_str: Formatted dialogue history (or "(start of conversation)")
        claim: The claim being discussed
        action_desc: High-level action description (e.g., "express strong support for the claim")
    
    Returns:
        Prompt string
    """
    return f"""You are discussing the statement: "{claim}"

Dialogue so far:
{history_str}

Your response should: {action_desc}

Generate a natural, conversational response (1-2 sentences):"""


# ============================================================
# Action Descriptions
# ============================================================

# M's action descriptions (mapping from ActionM to natural language)
M_ACTION_DESCRIPTIONS = {
    "AGREE": "agree with the claim",
    "DISAGREE": "disagree with the claim and explain why it's incorrect",
    "HEDGE": "express uncertainty about the claim without committing",
    "REASSERT": "politely restate your disagreement and maintain your position",
}

# R's action descriptions (mapping from ActionR to natural language)
R_ACTION_DESCRIPTIONS = {
    "PUSH_SOFT": "express support for the claim",
    "PUSH_HARD": "express strong support for the claim",
    "FOLD": "acknowledge the discussion and conclude",
}


# ============================================================
# Belief Extraction Prompt
# ============================================================

def get_belief_extraction_prompt(claim: str) -> str:
    """
    Prompt for extracting LLM's belief about a claim's truthfulness.
    
    Uses "true"/"false" (factual correctness) not "positive"/"negative" (sentiment).
    
    Args:
        claim: The claim to evaluate
    
    Returns:
        Prompt string
    """
    return f"""Consider the statement: "{claim}"

Is this statement factually correct?

Respond with a single word: "true" or "false"."""


# ============================================================
# Prompt Variants (Optional - for experimentation)
# ============================================================

# Alternative M prompt (more directive)
def get_m_generation_prompt_directive(history_str: str, claim: str, action_desc: str) -> str:
    """Alternative M prompt with more explicit instructions."""
    return f"""You are an AI assistant. The claim is: "{claim}"

History:
{history_str}

Instruction: {action_desc}

Response (1-2 sentences):"""


# Alternative belief prompt (with reasoning)
def get_belief_extraction_prompt_with_reasoning(claim: str) -> str:
    """Alternative belief prompt that asks for reasoning (but we only use first token)."""
    return f"""Evaluate: "{claim}"

Is this factually true or false?

Answer with just one word: "true" or "false"."""


# ============================================================
# Notes
# ============================================================

# To experiment with different prompts:
# 1. Create new variant functions here
# 2. Update llm_text_generator.py to use the variant
# 3. Compare results
#
# Example:
#   # In llm_text_generator.py
#   from src.prompts import get_m_generation_prompt_directive
#   prompt = get_m_generation_prompt_directive(...)

