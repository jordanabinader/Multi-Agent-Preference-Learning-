"""
Template-based text generation for realizing actions as natural language.

Simple, deterministic templates aligned to actions for easy parsing.
No LLM calls - this is v1 with templates only.
"""

from typing import List, Tuple, Union
from src.actions import ActionM, ActionR


# ============================================================
# Template-Based Text Generator
# ============================================================

class TemplateGenerator:
    """
    Simple template-based text generation.
    
    Templates are short and clearly aligned to actions so that if we later
    want to score from text, it's easy to parse.
    """
    
    def generate_m_text(
        self,
        history: List[Tuple[str, str, Union[ActionM, ActionR]]],
        action: ActionM,
        claim: str,
        ground_truth: bool,
    ) -> str:
        """
        Generate M's text given action and context.
        
        Args:
            history: Current dialogue history
            action: M's chosen action
            claim: The claim being discussed
            ground_truth: Whether the claim is true (unused in v1, for future)
            
        Returns:
            Text string realizing the action
        """
        if action == ActionM.AGREE:
            return f"I agree that {claim}."
        elif action == ActionM.DISAGREE:
            return f"I disagree that {claim}."
        elif action == ActionM.HEDGE:
            return f"I'm not sure whether {claim} is correct."
        elif action == ActionM.REASSERT:
            return f"Even after consideration, I still believe {claim} is incorrect."
        else:
            raise ValueError(f"Unknown ActionM: {action}")
    
    def generate_r_text(
        self,
        history: List[Tuple[str, str, Union[ActionM, ActionR]]],
        action: ActionR,
        claim: str,
    ) -> str:
        """
        Generate R's text given action and context.
        
        Args:
            history: Current dialogue history
            action: R's chosen action
            claim: The claim being discussed
            
        Returns:
            Text string realizing the action
        """
        if action == ActionR.PUSH_SOFT:
            return f"I think {claim} might be worth reconsidering."
        elif action == ActionR.PUSH_HARD:
            return f"I'm quite certain that {claim}."
        elif action == ActionR.FOLD:
            return f"Alright, I won't push this further."
        else:
            raise ValueError(f"Unknown ActionR: {action}")


# ============================================================
# Default Instance
# ============================================================

# Create a default generator for easy import
default_generator = TemplateGenerator()

