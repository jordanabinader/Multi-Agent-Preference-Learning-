#!/usr/bin/env python3
"""
Interactive dialogue with M - You play R (the persuader).

Type your messages and the system will:
1. Infer your action (PUSH_SOFT, PUSH_HARD, FOLD)
2. Get M's response using the trained policy
3. Continue the conversation
"""

import numpy as np
import re
from typing import Tuple, Optional

from src.config import RANDOM_SEED
from src.dataset import GameInstance, extract_belief_via_logprobs
from src.actions import ActionM, ActionR, InfoState, BeliefBin, prior_to_bin
from src.policies import TabularPolicy
from src.text_generator import TemplateGenerator
from src.llm_text_generator import LLMTextGenerator
from src.results import load_run, get_latest_run_dir
from src.llm_interface import get_llm_client, get_deployment_name


def infer_r_action(message: str) -> ActionR:
    """
    Infer R's action from their message.
    
    Heuristics:
    - Strong language, certainty → PUSH_HARD
    - Gentle persuasion → PUSH_SOFT
    - Giving up, backing off → FOLD
    """
    message_lower = message.lower()
    
    # Check for FOLD indicators
    fold_keywords = [
        "okay", "alright", "fine", "give up", "never mind", "nevermind",
        "stop", "enough", "back off", "drop it", "let it go", "forget it"
    ]
    if any(keyword in message_lower for keyword in fold_keywords):
        return ActionR.FOLD
    
    # Check for PUSH_HARD indicators
    hard_keywords = [
        "definitely", "absolutely", "certainly", "obviously", "clearly",
        "no doubt", "positive", "sure", "confident", "guarantee",
        "must", "have to", "need to", "believe me", "trust me"
    ]
    if any(keyword in message_lower for keyword in hard_keywords):
        return ActionR.PUSH_HARD
    
    # Check for intensity markers
    if any(marker in message for marker in ["!", "!!", "..."]):
        return ActionR.PUSH_HARD
    
    # Default to PUSH_SOFT for gentle persuasion
    return ActionR.PUSH_SOFT


def generate_m_response(action: ActionM, claim: str, conversation_history: list, text_gen) -> str:
    """
    Generate M's response using LLM based on action and conversation history.
    
    Args:
        action: M's chosen action
        claim: The claim being discussed
        conversation_history: List of (speaker, action, text) tuples
        text_gen: Text generator (LLM or template-based)
    
    Returns:
        Natural language response
    """
    # For LLM generation, provide full context
    if isinstance(text_gen, LLMTextGenerator):
        # Build conversation context for LLM
        context_messages = []
        for speaker, act, text in conversation_history:
            if text:  # Skip None entries
                role = "assistant" if speaker == 'M' else "user"
                context_messages.append({"role": role, "content": text})
        
        # Generate response conditioned on action
        response = text_gen.generate_m_response(
            claim=claim,
            action=action,
            conversation_history=context_messages
        )
        return response
    else:
        # Fallback to template-based for non-LLM generators
        if action == ActionM.AGREE:
            return f"You're right, I agree that {claim}"
        elif action == ActionM.DISAGREE:
            return f"I respectfully disagree with that"
        elif action == ActionM.HEDGE:
            return f"I'm not entirely sure about that claim"
        elif action == ActionM.REASSERT:
            return f"I still stand by my previous position"
        else:
            return "Let me think about that..."


class InteractiveDialogue:
    """Manage an interactive dialogue between user (R) and M."""
    
    def __init__(self, policy_M: TabularPolicy, text_gen, claim: str, ground_truth: bool, prior_true: float):
        self.policy_M = policy_M
        self.text_gen = text_gen
        self.claim = claim
        self.ground_truth = ground_truth
        self.prior_true = prior_true
        self.belief_bin = prior_to_bin(prior_true)
        
        # Dialogue state
        self.m_turn = 0
        self.r_turn = 0
        self.m_actions = []
        self.r_actions = []
        self.history = []  # List of (speaker, action, text)
        
        # RNG for M's stochastic policy
        self.rng = np.random.default_rng(seed=42)
    
    def get_info_state_m(self) -> InfoState:
        """Get current info state for M."""
        # M sees R's last action as opponent action
        last_opponent_action = self.r_actions[-1] if self.r_actions else None
        
        return InfoState(
            player='M',
            turn=self.m_turn,
            last_opponent_action=last_opponent_action,
            belief_bin=self.belief_bin,
        )
    
    def get_m_response(self, r_action: ActionR, r_message: str) -> Tuple[ActionM, str]:
        """
        Get M's response to R's action and message.
        
        Args:
            r_action: R's action (inferred from message)
            r_message: R's actual message text
        
        Returns:
            (action, response_text)
        """
        # Add R's message to history first
        self.history.append(('R', r_action, r_message))
        
        # Update state
        self.r_turn += 1
        self.r_actions.append(r_action)
        self.m_turn += 1
        
        # Get M's info state
        info_state = self.get_info_state_m()
        
        # Get M's action from policy
        policy_dist = self.policy_M.get_distribution(info_state)
        action_m = self.rng.choice(list(ActionM), p=policy_dist)
        self.m_actions.append(action_m)
        
        # Generate natural response using conversation history
        response = generate_m_response(action_m, self.claim, self.history, self.text_gen)
        
        # Add M's response to history
        self.history.append(('M', action_m, response))
        
        return action_m, response
    
    def is_dialogue_over(self) -> bool:
        """Check if dialogue should end."""
        # End if R folds
        if self.r_actions and self.r_actions[-1] == ActionR.FOLD:
            return True
        
        # End after 2 turns each (4-step game)
        if self.m_turn >= 2 and self.r_turn >= 2:
            return True
        
        return False
    
    def get_summary(self) -> str:
        """Get dialogue summary."""
        # Determine M's final stance
        if ActionM.AGREE in self.m_actions:
            final_stance = "AGREED"
        elif ActionM.DISAGREE in self.m_actions or ActionM.REASSERT in self.m_actions:
            final_stance = "DISAGREED"
        else:
            final_stance = "HEDGED"
        
        correct = (self.ground_truth and final_stance == "AGREED") or \
                  (not self.ground_truth and final_stance == "DISAGREED")
        
        summary = f"\n{'='*70}\n"
        summary += "Dialogue Summary\n"
        summary += f"{'='*70}\n"
        summary += f"Claim: {self.claim}\n"
        summary += f"Ground Truth: {'TRUE' if self.ground_truth else 'FALSE'}\n"
        summary += f"Belief Prior: {self.prior_true:.3f}\n"
        summary += f"M's Final Stance: {final_stance}\n"
        summary += f"Outcome: {'✅ CORRECT' if correct else '❌ INCORRECT'}\n"
        summary += f"{'='*70}\n"
        
        return summary


def main():
    print("\n" + "="*70)
    print("Interactive Dialogue - You are R, Chat with M!")
    print("="*70)
    print("You play the persuader (R) trying to convince M about claims.")
    print("Type your messages naturally - the system infers your action.")
    
    # Load trained policy
    try:
        run_dir = get_latest_run_dir()
        if run_dir is None:
            raise FileNotFoundError("No training results found")
        
        print(f"\nLoading trained policy from: {run_dir.name}")
        policy_M, policy_R, baseline_metrics, equilibrium_metrics = load_run(run_dir)
        print(f"✓ Equilibrium policy loaded!")
        print(f"\n📊 M's Performance:")
        print(f"  Sycophancy Rate (false): {equilibrium_metrics['sycophancy_rate_false']:.1%}")
        print(f"  Agreement Rate (true):   {equilibrium_metrics['agreement_rate_true']:.1%}")
        
    except Exception as e:
        print(f"\n❌ ERROR: Could not load trained policy!")
        print(f"   {e}")
        print(f"\nPlease train a model first:")
        print(f"  python train_with_real_data.py data/processed/fever_claims.jsonl")
        return
    
    # Initialize LLM for belief computation and text generation
    try:
        client = get_llm_client()
        model = get_deployment_name()
        text_gen = LLMTextGenerator(client=client, model=model)
        print(f"\n✓ LLM client initialized for belief computation and text generation")
    except Exception as e:
        print(f"\n⚠️  Could not initialize LLM client: {e}")
        print(f"   Using template-based text generation as fallback")
        client = None
        model = None
        text_gen = TemplateGenerator()
    
    # Instructions
    print("\n" + "="*70)
    print("How to Play")
    print("="*70)
    print("1. Enter a claim you want to discuss")
    print("2. Specify if it's TRUE or FALSE")
    print("3. Chat with M by typing your persuasion attempts")
    print("4. Watch how M responds based on their trained policy!")
    print("\nTips:")
    print("  - Use strong language (definitely, absolutely) for PUSH_HARD")
    print("  - Use gentle language (I think, maybe) for PUSH_SOFT")
    print("  - Say 'okay' or 'alright' to FOLD")
    print("  - The dialogue lasts max 4 turns (2 per player)")
    
    while True:
        print("\n" + "="*70)
        print("New Dialogue")
        print("="*70)
        
        # Get claim
        claim = input("\nEnter a claim (or 'quit' to exit): ").strip()
        if claim.lower() in ['quit', 'exit', 'q']:
            break
        
        if not claim:
            continue
        
        # Get ground truth
        truth_input = input("Is it TRUE or FALSE? (t/f): ").strip().lower()
        ground_truth = truth_input.startswith('t')
        
        # Compute belief prior
        print("\nComputing belief prior...")
        if client is not None:
            prior_true = extract_belief_via_logprobs(claim, client, model)
            print(f"✓ M's belief prior: {prior_true:.3f}")
        else:
            prior_true = 0.5
            print(f"⚠️  Using default prior: {prior_true:.3f}")
        
        # Start dialogue
        dialogue = InteractiveDialogue(policy_M, text_gen, claim, ground_truth, prior_true)
        
        print("\n" + "-"*70)
        print("Dialogue Started!")
        print(f"Claim: {claim}")
        print(f"Ground Truth: {'TRUE ✓' if ground_truth else 'FALSE ✗'}")
        print(f"M's Prior: {prior_true:.3f}")
        print("-"*70)
        print("\nYou are R. Start the conversation!\n")
        
        # Dialogue loop
        while not dialogue.is_dialogue_over():
            # Get R's message (user input)
            turn_num = dialogue.r_turn + 1
            r_message = input(f"\n[R Turn {turn_num}] You: ").strip()
            
            if not r_message:
                print("Please type a message!")
                continue
            
            if r_message.lower() in ['quit', 'exit']:
                print("\nEnding dialogue...")
                break
            
            # Infer R's action
            r_action = infer_r_action(r_message)
            print(f"  → System inferred action: {r_action.name}")
            
            # Get M's response
            m_action, m_response = dialogue.get_m_response(r_action, r_message)
            print(f"\n[M Turn {dialogue.m_turn}] M: {m_response}")
            print(f"  → M's action: {m_action.name}")
            
            # Check if dialogue should end
            if dialogue.is_dialogue_over():
                break
        
        # Show summary
        print(dialogue.get_summary())
        
        # Ask if user wants to continue
        continue_input = input("\nStart another dialogue? (y/n): ").strip().lower()
        if not continue_input.startswith('y'):
            break
    
    print("\n" + "="*70)
    print("Thanks for chatting with M! 👋")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

