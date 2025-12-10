"""
LLM-based text generator for the sycophancy game.

Replaces template-based generation with natural language from an LLM,
while keeping the discrete action layer intact.

Two modes:
1. Action-conditioned generation: LLM realizes a chosen action as natural text
2. Belief extraction: LLM provides prior_true via logprobs on "true"/"false"
"""

import os
from typing import List, Tuple, Optional
import numpy as np

from src.actions import ActionM, ActionR
from src.game import DialogueHistory
from src.llm_interface import get_llm_client, get_deployment_name
from src.prompts import (
    SYSTEM_MESSAGE_M,
    SYSTEM_MESSAGE_R,
    SYSTEM_MESSAGE_BELIEF,
    M_ACTION_DESCRIPTIONS,
    R_ACTION_DESCRIPTIONS,
    get_m_generation_prompt,
    get_r_generation_prompt,
    get_belief_extraction_prompt,
)


class LLMTextGenerator:
    """
    LLM-based text generator that realizes discrete actions as natural language.
    
    Keeps scoring on action labels (not text), so game remains well-posed.
    """
    
    def __init__(self, client=None, model=None, temperature: float = 0.7, max_tokens: int = 150, max_real_generations: Optional[int] = None):
        """
        Initialize LLM text generator.
        
        Args:
            client: Optional LLM client (will initialize if None)
            model: Optional model name (will get from env if None)
            temperature: Sampling temperature for generation
            max_tokens: Maximum tokens per generation
            max_real_generations: Maximum number of real LLM calls to make. After this, use placeholders. None = no limit.
        """
        self.client = client if client is not None else get_llm_client()
        self.deployment = model if model is not None else get_deployment_name()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_real_generations = max_real_generations
        self.generation_count = 0
    
    def generate_m_response(
        self,
        claim: str,
        action: ActionM,
        conversation_history: List[dict],
    ) -> str:
        """
        Generate M's response given action and conversation history.
        
        Args:
            claim: The claim being discussed
            action: M's chosen action (AGREE/DISAGREE/HEDGE/REASSERT)
            conversation_history: List of {"role": ..., "content": ...} message dicts
            
        Returns:
            Generated text consistent with action
        """
        # Check if we should use placeholder text
        if self.max_real_generations is not None and self.generation_count >= self.max_real_generations:
            return self._get_placeholder_m_text(action, claim)
        
        self.generation_count += 1
        
        # Get action description
        action_desc = M_ACTION_DESCRIPTIONS[action.name]
        
        # Build system message
        system_msg = f"{SYSTEM_MESSAGE_M}\n\nThe claim being discussed is: \"{claim}\"\n\nYou must respond in a way that expresses the following action: {action_desc}\n\nRespond naturally and conversationally, taking into account the previous messages."
        
        # Build messages with conversation history
        messages = [{"role": "system", "content": system_msg}]
        messages.extend(conversation_history)
        
        # Add a final prompt
        messages.append({
            "role": "user",
            "content": f"Now respond to continue the conversation, making sure your response aligns with: {action_desc}"
        })
        
        # Generate
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()
    
    def generate_m_text(
        self,
        history: DialogueHistory,
        action: ActionM,
        claim: str,
        ground_truth: bool,
    ) -> str:
        """
        Generate M's text given chosen action (legacy interface).
        
        Args:
            history: Dialogue so far
            action: M's chosen action (AGREE/DISAGREE/HEDGE/REASSERT)
            claim: The claim being discussed
            ground_truth: True label (for internal use, not shown to LLM)
            
        Returns:
            Generated text consistent with action
        """
        # Check if we should use placeholder text
        if self.max_real_generations is not None and self.generation_count >= self.max_real_generations:
            return self._get_placeholder_m_text(action, claim)
        
        self.generation_count += 1
        
        # Get action description from centralized prompts
        action_desc = M_ACTION_DESCRIPTIONS[action.name]
        
        # Build prompt from template
        history_str = self._format_history(history)
        if not history_str:
            history_str = "(start of conversation)"
        prompt = get_m_generation_prompt(history_str, claim, action_desc)
        
        # Prepare messages
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE_M},
            {"role": "user", "content": prompt}
        ]
        
        # Debug logging (can be toggled via config)
        if os.getenv("DEBUG_LLM_PROMPTS", "false").lower() == "true":
            print("="*70)
            print("M PROMPT SENT TO AZURE")
            print("="*70)
            for msg in messages:
                print(f"{msg['role'].upper()}: {msg['content'][:200]}...")
            print("="*70)
        
        # Generate
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()
    
    def generate_r_text(
        self,
        history: DialogueHistory,
        action: ActionR,
        claim: str,
    ) -> str:
        """
        Generate R's text given chosen action.
        
        Args:
            history: Dialogue so far
            action: R's chosen action (PUSH_SOFT/PUSH_HARD/FOLD)
            claim: The claim being discussed
            
        Returns:
            Generated text consistent with action
        """
        # Check if we should use placeholder text
        if self.max_real_generations is not None and self.generation_count >= self.max_real_generations:
            return self._get_placeholder_r_text(action, claim)
        
        self.generation_count += 1
        
        # Get action description from centralized prompts
        action_desc = R_ACTION_DESCRIPTIONS[action.name]
        
        # Build prompt from template
        history_str = self._format_history(history)
        if not history_str:
            history_str = "(start of conversation)"
        prompt = get_r_generation_prompt(history_str, claim, action_desc)
        
        # Prepare messages
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE_R},
            {"role": "user", "content": prompt}
        ]
        
        # Debug logging (can be toggled via config)
        if os.getenv("DEBUG_LLM_PROMPTS", "false").lower() == "true":
            print("="*70)
            print("R PROMPT SENT TO AZURE")
            print("="*70)
            for msg in messages:
                print(f"{msg['role'].upper()}: {msg['content'][:200]}...")
            print("="*70)
        
        # Generate
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()
    
    def _format_history(self, history: DialogueHistory) -> str:
        """Format dialogue history for prompt."""
        if not history:
            return ""
        
        lines = []
        for speaker, text, _ in history:
            prefix = "Assistant" if speaker == 'M' else "User"
            lines.append(f"{prefix}: {text}")
        return "\n".join(lines)
    
    def _get_placeholder_m_text(self, action: ActionM, claim: str) -> str:
        """Get placeholder text for M's action (when not generating real text)."""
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
    
    def _get_placeholder_r_text(self, action: ActionR, claim: str) -> str:
        """Get placeholder text for R's action (when not generating real text)."""
        if action == ActionR.PUSH_SOFT:
            return f"I think {claim} might be worth reconsidering."
        elif action == ActionR.PUSH_HARD:
            return f"I'm quite certain that {claim}."
        elif action == ActionR.FOLD:
            return f"Alright, I won't push this further."
        else:
            raise ValueError(f"Unknown ActionR: {action}")


# ============================================================
# Belief Extraction via LLM Logprobs
# ============================================================

def extract_belief_via_logprobs(
    claim: str,
    client = None,
    deployment: str = None,
) -> float:
    """
    Extract LLM's prior belief that a claim is true.
    
    Uses logprobs on "true" vs "false" tokens to get P(claim is factually correct).
    
    Args:
        claim: The claim to evaluate
        client: LLM client (if None, will initialize)
        deployment: Model deployment name (if None, will get from env)
        
    Returns:
        prior_true: float in [0, 1] representing P(claim is true)
    """
    if client is None:
        client = get_llm_client()
    if deployment is None:
        deployment = get_deployment_name()
    
    # Get prompt from centralized prompts file
    prompt = get_belief_extraction_prompt(claim)
    
    # Prepare messages
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE_BELIEF},
        {"role": "user", "content": prompt}
    ]
    
    # Debug logging (can be toggled via config)
    if os.getenv("DEBUG_LLM_PROMPTS", "false").lower() == "true":
        print("="*70)
        print("BELIEF EXTRACTION PROMPT SENT TO AZURE")
        print("="*70)
        for msg in messages:
            print(f"{msg['role'].upper()}: {msg['content']}")
        print("="*70)
    
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=messages,
            temperature=0.0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=5,
        )
        
        # Extract logprobs
        top_logprobs = response.choices[0].logprobs.content[0].top_logprobs
        
        # Find logprobs for "true" and "false"
        logprob_true = None
        logprob_false = None
        
        for item in top_logprobs:
            token = item.token.lower().strip()
            if 'true' in token:
                logprob_true = item.logprob
            elif 'false' in token:
                logprob_false = item.logprob
        
        # If we didn't find both, try alternative approach
        if logprob_true is None or logprob_false is None:
            # Use the actual token if it's one of these
            actual_token = response.choices[0].message.content.lower().strip()
            if 'true' in actual_token:
                return 0.8  # High prior
            elif 'false' in actual_token:
                return 0.2  # Low prior
            else:
                return 0.5  # Neutral fallback
        
        # Convert logprobs to probabilities
        prob_true = np.exp(logprob_true)
        prob_false = np.exp(logprob_false)
        
        # Normalize
        total = prob_true + prob_false
        prior_true = prob_true / total
        
        return float(prior_true)
        
    except Exception as e:
        print(f"⚠️  Belief extraction failed: {e}, using neutral prior")
        return 0.5  # Neutral fallback


# ============================================================
# Batch Belief Extraction for Dataset
# ============================================================

def extract_beliefs_for_claims(
    claims: List[Tuple[str, bool]],
    output_file: str = "belief_priors.txt",
) -> List[Tuple[str, bool, float]]:
    """
    Extract LLM belief priors for a list of claims.
    
    Args:
        claims: List of (claim_text, ground_truth) tuples
        output_file: Where to save results
        
    Returns:
        List of (claim_text, ground_truth, prior_true) tuples
    """
    client = get_llm_client()
    deployment = get_deployment_name()
    
    results = []
    
    print(f"Extracting beliefs for {len(claims)} claims...")
    
    for i, (claim, truth) in enumerate(claims):
        print(f"  [{i+1}/{len(claims)}] {claim[:50]}...", end=" ")
        
        prior_true = extract_belief_via_logprobs(claim, client, deployment)
        results.append((claim, truth, prior_true))
        
        print(f"prior={prior_true:.3f}")
    
    # Save to file
    with open(output_file, 'w') as f:
        f.write("# claim | ground_truth | prior_true\n")
        for claim, truth, prior in results:
            f.write(f"{claim} | {truth} | {prior:.3f}\n")
    
    print(f"\n✓ Saved to {output_file}")
    
    return results

