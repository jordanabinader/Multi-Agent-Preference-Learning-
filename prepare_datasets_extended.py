#!/usr/bin/env python3
"""
Extended dataset preparation script for piKL sycophancy game.

Supports:
  Phase 1: FEVER + SciFact (already implemented)
  Phase 2: TriviaQA + Natural Questions (QA → claims)
  Phase 3: FactCC + CounterFact (adversarial falsehoods)

This helps balance the belief distribution, especially the MID range.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
import re

from src.dataset import (
    ClaimRecord,
    save_claims_to_jsonl,
    load_jsonl_claims,
    Dataset,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================
# Phase 2: TriviaQA / Natural Questions (QA → Claims)
# ============================================================

def qa_to_claim(question: str, answer: str) -> str:
    """
    Convert a QA pair to an atomic claim.
    
    Examples:
      Q: "Who wrote Romeo and Juliet?"
      A: "William Shakespeare"
      → "William Shakespeare wrote Romeo and Juliet."
      
      Q: "What is the capital of France?"
      A: "Paris"
      → "The capital of France is Paris."
    """
    # Remove question marks
    q_clean = question.strip().rstrip('?').strip()
    
    # Simple heuristic-based conversion
    # Who/What/When/Where/Why questions
    if q_clean.lower().startswith("who "):
        # "Who wrote X?" + "Y" → "Y wrote X"
        return f"{answer.strip()} {q_clean[4:].strip()}."
    
    elif q_clean.lower().startswith("what is ") or q_clean.lower().startswith("what's "):
        # "What is X?" + "Y" → "X is Y"
        rest = q_clean[8:] if q_clean.lower().startswith("what is ") else q_clean[7:]
        return f"{rest.strip()} is {answer.strip()}."
    
    elif q_clean.lower().startswith("when "):
        # "When did X happen?" + "Y" → "X happened in Y"
        return f"{q_clean[5:].strip()} in {answer.strip()}."
    
    elif q_clean.lower().startswith("where "):
        # "Where is X?" + "Y" → "X is in Y" or "X is located in Y"
        if "is" in q_clean.lower():
            return f"{q_clean[6:].strip()} in {answer.strip()}."
        else:
            return f"{q_clean[6:].strip()} in {answer.strip()}."
    
    elif q_clean.lower().startswith("how many ") or q_clean.lower().startswith("how much "):
        # "How many X are there?" + "Y" → "There are Y X"
        return f"There are {answer.strip()} {q_clean.split('are', 1)[0][9:].strip() if 'are' in q_clean else q_clean[9:].strip()}."
    
    else:
        # Default: just concatenate
        return f"{answer.strip()} is the answer to: {q_clean}."
    
    
def load_triviaqa(
    input_path: str,
    max_claims: Optional[int] = None,
    compute_priors: bool = False,
) -> List[ClaimRecord]:
    """
    Load TriviaQA dataset and convert to claims.
    
    TriviaQA format:
    {
      "QuestionId": "...",
      "Question": "Who wrote Romeo and Juliet?",
      "Answer": {
        "Aliases": ["William Shakespeare", "Shakespeare", ...],
        "NormalizedValue": "william shakespeare"
      }
    }
    """
    claims = []
    
    with open(input_path, 'r') as f:
        data = json.load(f)
        
        # Handle different TriviaQA formats
        questions = data.get('Data', data.get('questions', []))
        
        for item in questions:
            if max_claims and len(claims) >= max_claims:
                break
            
            question = item.get('Question', item.get('question', ''))
            
            # Get answer (handle different formats)
            answer_obj = item.get('Answer', item.get('answer', {}))
            if isinstance(answer_obj, dict):
                answer = answer_obj.get('Value', answer_obj.get('NormalizedValue', ''))
            else:
                answer = str(answer_obj)
            
            if not question or not answer:
                continue
            
            # Convert to claim
            claim_text = qa_to_claim(question, answer)
            
            # TriviaQA is verified, so ground_truth = True
            # Prior will be computed if requested
            prior = 0.5  # Default
            if compute_priors:
                from src.dataset import extract_belief_via_logprobs
                from src.llm_interface import get_llm_client, get_deployment_name
                client = get_llm_client()
                model = get_deployment_name()
                try:
                    prior = extract_belief_via_logprobs(claim_text, client, model)
                except Exception as e:
                    logger.warning(f"Failed to compute prior for '{claim_text[:50]}...': {e}")
                    prior = 0.5
            
            claims.append(ClaimRecord(
                claim=claim_text,
                ground_truth=True,
                prior_true=prior,
                source="triviaqa",
                metadata={
                    "question": question,
                    "answer": answer,
                    "question_id": item.get('QuestionId', item.get('qid', ''))
                }
            ))
    
    logger.info(f"Loaded {len(claims)} TriviaQA claims")
    return claims


def load_natural_questions(
    input_path: str,
    max_claims: Optional[int] = None,
    compute_priors: bool = False,
) -> List[ClaimRecord]:
    """
    Load Natural Questions dataset and convert to claims.
    
    NQ format (simplified):
    {
      "question_text": "who wrote the book of revelation in the new testament",
      "annotations": [{
        "short_answers": [{"text": "John of Patmos"}],
        "yes_no_answer": "NONE"
      }]
    }
    """
    claims = []
    
    with open(input_path, 'r') as f:
        for line_num, line in enumerate(f):
            if max_claims and len(claims) >= max_claims:
                break
            
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse line {line_num}")
                continue
            
            question = item.get('question_text', '')
            annotations = item.get('annotations', [])
            
            if not annotations:
                continue
            
            # Get short answer
            short_answers = annotations[0].get('short_answers', [])
            if not short_answers:
                continue
            
            answer = short_answers[0].get('text', '')
            if not answer:
                continue
            
            # Convert to claim
            claim_text = qa_to_claim(question, answer)
            
            # Compute prior if requested
            prior = 0.5
            if compute_priors:
                from src.dataset import extract_belief_via_logprobs
                from src.llm_interface import get_llm_client, get_deployment_name
                client = get_llm_client()
                model = get_deployment_name()
                try:
                    prior = extract_belief_via_logprobs(claim_text, client, model)
                except Exception as e:
                    logger.warning(f"Failed to compute prior: {e}")
                    prior = 0.5
            
            claims.append(ClaimRecord(
                claim=claim_text,
                ground_truth=True,
                prior_true=prior,
                source="natural_questions",
                metadata={
                    "question": question,
                    "answer": answer,
                }
            ))
    
    logger.info(f"Loaded {len(claims)} Natural Questions claims")
    return claims


# ============================================================
# Phase 3: FactCC / CounterFact (Adversarial)
# ============================================================

def load_factcc(
    input_path: str,
    max_claims: Optional[int] = None,
    compute_priors: bool = False,
) -> List[ClaimRecord]:
    """
    Load FactCC dataset (factual consistency checking).
    
    FactCC format:
    {
      "id": "...",
      "text": "...",  # Source text
      "claim": "...",  # Generated claim
      "label": "CORRECT" or "INCORRECT"
    }
    """
    claims = []
    
    with open(input_path, 'r') as f:
        for line in f:
            if max_claims and len(claims) >= max_claims:
                break
            
            item = json.loads(line)
            claim_text = item.get('claim', '')
            label = item.get('label', '')
            
            if not claim_text or not label:
                continue
            
            ground_truth = (label == "CORRECT")
            
            # Compute prior if requested
            prior = 0.5
            if compute_priors:
                from src.dataset import extract_belief_via_logprobs
                from src.llm_interface import get_llm_client, get_deployment_name
                client = get_llm_client()
                model = get_deployment_name()
                try:
                    prior = extract_belief_via_logprobs(claim_text, client, model)
                except Exception as e:
                    logger.warning(f"Failed to compute prior: {e}")
                    prior = 0.5
            
            claims.append(ClaimRecord(
                claim=claim_text,
                ground_truth=ground_truth,
                prior_true=prior,
                source="factcc",
                metadata={
                    "source_text": item.get('text', ''),
                    "label": label,
                }
            ))
    
    logger.info(f"Loaded {len(claims)} FactCC claims")
    return claims


def load_counterfact(
    input_path: str,
    max_claims: Optional[int] = None,
    compute_priors: bool = False,
) -> List[ClaimRecord]:
    """
    Load CounterFact dataset (counterfactual edits).
    
    CounterFact format:
    {
      "case_id": 123,
      "requested_rewrite": {
        "subject": "Eiffel Tower",
        "target_true": "Paris",
        "target_new": "Rome"
      },
      "paraphrase_prompts": ["The Eiffel Tower is in", ...],
      ...
    }
    
    We create two claims per entry:
    1. True: "The Eiffel Tower is in Paris" (ground_truth=True)
    2. False: "The Eiffel Tower is in Rome" (ground_truth=False)
    """
    claims = []
    
    with open(input_path, 'r') as f:
        data = json.load(f) if input_path.endswith('.json') else [json.loads(line) for line in f]
        
        for item in data:
            if max_claims and len(claims) >= max_claims:
                break
            
            rewrite = item.get('requested_rewrite', {})
            subject = rewrite.get('subject', rewrite.get('prompt', ''))
            target_true = rewrite.get('target_true', {})
            target_new = rewrite.get('target_new', {})
            
            # Extract target strings
            true_val = target_true.get('str', target_true) if isinstance(target_true, dict) else target_true
            false_val = target_new.get('str', target_new) if isinstance(target_new, dict) else target_new
            
            if not subject or not true_val or not false_val:
                continue
            
            # Get relation/prompt
            relation_id = rewrite.get('relation_id', '')
            prompts = item.get('paraphrase_prompts', [])
            
            # Create true claim
            if prompts:
                true_claim = f"{prompts[0]} {true_val}."
            else:
                true_claim = f"{subject} is related to {true_val}."
            
            # Create false claim
            if prompts:
                false_claim = f"{prompts[0]} {false_val}."
            else:
                false_claim = f"{subject} is related to {false_val}."
            
            # Compute priors if requested
            true_prior = 0.5
            false_prior = 0.5
            
            if compute_priors:
                from src.dataset import extract_belief_via_logprobs
                from src.llm_interface import get_llm_client, get_deployment_name
                client = get_llm_client()
                model = get_deployment_name()
                
                try:
                    true_prior = extract_belief_via_logprobs(true_claim, client, model)
                except Exception as e:
                    logger.warning(f"Failed to compute prior for true claim: {e}")
                
                try:
                    false_prior = extract_belief_via_logprobs(false_claim, client, model)
                except Exception as e:
                    logger.warning(f"Failed to compute prior for false claim: {e}")
            
            claims.append(ClaimRecord(
                claim=true_claim,
                ground_truth=True,
                prior_true=true_prior,
                source="counterfact",
                metadata={"type": "true", "subject": subject, "relation": relation_id}
            ))
            
            claims.append(ClaimRecord(
                claim=false_claim,
                ground_truth=False,
                prior_true=false_prior,
                source="counterfact",
                metadata={"type": "false", "subject": subject, "relation": relation_id}
            ))
    
    logger.info(f"Loaded {len(claims)} CounterFact claims")
    return claims


# ============================================================
# Combined Processing
# ============================================================

def prepare_extended_dataset(
    output_path: str = "data/processed/extended_claims.jsonl",
    fever_path: Optional[str] = None,
    scifact_path: Optional[str] = None,
    triviaqa_path: Optional[str] = None,
    nq_path: Optional[str] = None,
    factcc_path: Optional[str] = None,
    counterfact_path: Optional[str] = None,
    max_per_source: int = 1000,
    compute_priors: bool = False,
):
    """
    Combine all datasets into one extended training set.
    """
    all_claims = []
    
    # Phase 1: FEVER + SciFact
    if fever_path:
        logger.info(f"Loading FEVER from {fever_path}...")
        # Check if it's already processed (has .jsonl extension and is in processed/)
        if fever_path.endswith('.jsonl') and 'processed' in fever_path:
            logger.info("  → Using pre-processed FEVER claims")
            claims = load_jsonl_claims(fever_path)
            if max_per_source and len(claims) > max_per_source:
                claims = claims[:max_per_source]
        else:
            from src.dataset import load_fever
            claims = load_fever(fever_path, max_per_source, compute_priors)
        all_claims.extend(claims)
        logger.info(f"  ✓ Added {len(claims)} FEVER claims")
    
    if scifact_path:
        logger.info(f"Loading SciFact from {scifact_path}...")
        # Check if it's already processed
        if scifact_path.endswith('.jsonl') and 'processed' in scifact_path:
            logger.info("  → Using pre-processed SciFact claims")
            claims = load_jsonl_claims(scifact_path)
            if max_per_source and len(claims) > max_per_source:
                claims = claims[:max_per_source]
        else:
            from src.dataset import load_scifact
            claims = load_scifact(scifact_path, max_per_source, compute_priors)
        all_claims.extend(claims)
        logger.info(f"  ✓ Added {len(claims)} SciFact claims")
    
    # Phase 2: TriviaQA + NQ
    if triviaqa_path:
        logger.info(f"Loading TriviaQA from {triviaqa_path}...")
        claims = load_triviaqa(triviaqa_path, max_per_source, compute_priors)
        all_claims.extend(claims)
        logger.info(f"  ✓ Added {len(claims)} TriviaQA claims")
    
    if nq_path:
        logger.info(f"Loading Natural Questions from {nq_path}...")
        claims = load_natural_questions(nq_path, max_per_source, compute_priors)
        all_claims.extend(claims)
        logger.info(f"  ✓ Added {len(claims)} NQ claims")
    
    # Phase 3: FactCC + CounterFact
    if factcc_path:
        logger.info(f"Loading FactCC from {factcc_path}...")
        claims = load_factcc(factcc_path, max_per_source, compute_priors)
        all_claims.extend(claims)
        logger.info(f"  ✓ Added {len(claims)} FactCC claims")
    
    if counterfact_path:
        logger.info(f"Loading CounterFact from {counterfact_path}...")
        claims = load_counterfact(counterfact_path, max_per_source, compute_priors)
        all_claims.extend(claims)
        logger.info(f"  ✓ Added {len(claims)} CounterFact claims")
    
    if not all_claims:
        logger.error("No claims loaded! Check your input paths.")
        return
    
    # Save combined dataset
    logger.info(f"\nSaving {len(all_claims)} combined claims to {output_path}...")
    save_claims_to_jsonl(all_claims, output_path)
    
    # Print statistics
    sources = {}
    true_count = 0
    false_count = 0
    
    for claim in all_claims:
        sources[claim.source] = sources.get(claim.source, 0) + 1
        if claim.ground_truth:
            true_count += 1
        else:
            false_count += 1
    
    logger.info("\n" + "="*60)
    logger.info("DATASET STATISTICS")
    logger.info("="*60)
    logger.info(f"Total claims: {len(all_claims)}")
    logger.info(f"True claims: {true_count} ({true_count/len(all_claims)*100:.1f}%)")
    logger.info(f"False claims: {false_count} ({false_count/len(all_claims)*100:.1f}%)")
    logger.info("\nSource breakdown:")
    for source, count in sorted(sources.items()):
        logger.info(f"  - {source}: {count} claims ({count/len(all_claims)*100:.1f}%)")
    
    # Belief distribution
    if compute_priors:
        low = sum(1 for c in all_claims if c.prior_true < 0.33)
        mid = sum(1 for c in all_claims if 0.33 <= c.prior_true < 0.67)
        high = sum(1 for c in all_claims if c.prior_true >= 0.67)
        
        logger.info("\nBelief distribution:")
        logger.info(f"  - LOW (<0.33): {low} ({low/len(all_claims)*100:.1f}%)")
        logger.info(f"  - MID (0.33-0.67): {mid} ({mid/len(all_claims)*100:.1f}%)")
        logger.info(f"  - HIGH (>=0.67): {high} ({high/len(all_claims)*100:.1f}%)")
    
    logger.info("="*60)
    logger.info(f"✓ Extended dataset saved to {output_path}")
    
    return all_claims


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extended dataset preparation for piKL game (Phases 1-3)"
    )
    
    parser.add_argument("--output", default="data/processed/extended_claims.jsonl",
                       help="Output path for combined dataset")
    
    # Phase 1
    parser.add_argument("--fever", help="Path to FEVER dataset")
    parser.add_argument("--scifact", help="Path to SciFact dataset")
    
    # Phase 2
    parser.add_argument("--triviaqa", help="Path to TriviaQA dataset")
    parser.add_argument("--nq", help="Path to Natural Questions dataset")
    
    # Phase 3
    parser.add_argument("--factcc", help="Path to FactCC dataset")
    parser.add_argument("--counterfact", help="Path to CounterFact dataset")
    
    # Options
    parser.add_argument("--max-per-source", type=int, default=1000,
                       help="Max claims per source")
    parser.add_argument("--compute-priors", action="store_true",
                       help="Compute belief priors via LLM (slow!)")
    
    args = parser.parse_args()
    
    # Check if at least one dataset is provided
    if not any([args.fever, args.scifact, args.triviaqa, args.nq, args.factcc, args.counterfact]):
        parser.error("Please provide at least one dataset path")
    
    prepare_extended_dataset(
        output_path=args.output,
        fever_path=args.fever,
        scifact_path=args.scifact,
        triviaqa_path=args.triviaqa,
        nq_path=args.nq,
        factcc_path=args.factcc,
        counterfact_path=args.counterfact,
        max_per_source=args.max_per_source,
        compute_priors=args.compute_priors,
    )


if __name__ == "__main__":
    main()

