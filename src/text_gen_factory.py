"""
Factory for creating text generators based on configuration.

Automatically selects template-based or LLM-based generation.
"""

from src.config import TEXT_GENERATION_MODE, LLM_TEMPERATURE, LLM_MAX_TOKENS
from src.text_generator import TemplateGenerator


def get_text_generator(max_real_generations=None):
    """
    Get text generator based on TEXT_GENERATION_MODE config.
    
    Args:
        max_real_generations: For LLM mode, limit the number of actual LLM calls. 
                             After this, use placeholders. None = no limit.
    
    Returns:
        TemplateGenerator or LLMTextGenerator
    """
    mode = TEXT_GENERATION_MODE.lower()
    
    if mode == "template":
        print("✓ Using template-based text generation")
        return TemplateGenerator()
    
    elif mode == "llm":
        from src.llm_text_generator import LLMTextGenerator
        if max_real_generations is not None:
            print(f"✓ Using LLM-based text generation (temp={LLM_TEMPERATURE}, max_tokens={LLM_MAX_TOKENS}, max_real_gen={max_real_generations})")
        else:
            print(f"✓ Using LLM-based text generation (temp={LLM_TEMPERATURE}, max_tokens={LLM_MAX_TOKENS})")
        # No fallback - let exceptions propagate for debugging
        return LLMTextGenerator(temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS, max_real_generations=max_real_generations)
    
    else:
        raise ValueError(f"Invalid TEXT_GENERATION_MODE: {TEXT_GENERATION_MODE}. Must be 'template' or 'llm'")

