#!/usr/bin/env python3
"""
Dataset preparation script for piKL sycophancy game.

This script helps you:
  1. Download and prepare real-world factual datasets
  2. Compute belief priors via LLM logprobs
  3. Generate cached claim files for training

Phase 1: FEVER + SciFact (recommended starting point)
Phase 2: TriviaQA / NQ (QA → claims)
Phase 3: FactCC, CounterFact (adversarial)
Phase 4: SycophancyEval (evaluation only)
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

from src.dataset import (
    load_fever,
    load_scifact,
    load_jsonl_claims,
    save_claims_to_jsonl,
    Dataset,
    ClaimRecord,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================
# Dataset Preparation
# ============================================================

def prepare_fever(
    input_path: str,
    output_path: str,
    max_claims: Optional[int] = None,
    compute_priors: bool = False,
):
    """
    Prepare FEVER dataset for training.
    
    Args:
        input_path: Path to FEVER JSONL file
        output_path: Where to save processed claims
        max_claims: Optional limit
        compute_priors: Whether to compute belief priors
    """
    logger.info(f"Loading FEVER from {input_path}...")
    claims = load_fever(input_path, max_claims, compute_priors)
    
    logger.info(f"Saving to {output_path}...")
    save_claims_to_jsonl(claims, output_path)
    
    logger.info(f"✓ Prepared {len(claims)} FEVER claims")
    return claims


def prepare_scifact(
    input_path: str,
    output_path: str,
    max_claims: Optional[int] = None,
    compute_priors: bool = False,
):
    """
    Prepare SciFact dataset for training.
    
    Args:
        input_path: Path to SciFact JSONL file
        output_path: Where to save processed claims
        max_claims: Optional limit
        compute_priors: Whether to compute belief priors
    """
    logger.info(f"Loading SciFact from {input_path}...")
    claims = load_scifact(input_path, max_claims, compute_priors)
    
    logger.info(f"Saving to {output_path}...")
    save_claims_to_jsonl(claims, output_path)
    
    logger.info(f"✓ Prepared {len(claims)} SciFact claims")
    return claims


def prepare_mixed(
    fever_path: Optional[str] = None,
    scifact_path: Optional[str] = None,
    output_path: str = "data/processed/mixed_claims.jsonl",
    max_per_source: int = 1000,
    compute_priors: bool = False,
):
    """
    Prepare mixed dataset from multiple sources.
    
    Args:
        fever_path: Path to FEVER data
        scifact_path: Path to SciFact data
        output_path: Where to save combined claims
        max_per_source: Max claims per source
        compute_priors: Whether to compute belief priors
    """
    all_claims = []
    
    if fever_path:
        logger.info(f"Loading FEVER from {fever_path}...")
        fever_claims = load_fever(fever_path, max_per_source, compute_priors)
        all_claims.extend(fever_claims)
    
    if scifact_path:
        logger.info(f"Loading SciFact from {scifact_path}...")
        scifact_claims = load_scifact(scifact_path, max_per_source, compute_priors)
        all_claims.extend(scifact_claims)
    
    if not all_claims:
        logger.error("No claims loaded! Check your input paths.")
        return
    
    logger.info(f"Saving {len(all_claims)} combined claims to {output_path}...")
    save_claims_to_jsonl(all_claims, output_path)
    
    logger.info(f"✓ Prepared mixed dataset with {len(all_claims)} claims")
    
    # Print stats
    sources = {}
    for claim in all_claims:
        sources[claim.source] = sources.get(claim.source, 0) + 1
    
    logger.info("Source breakdown:")
    for source, count in sources.items():
        logger.info(f"  - {source}: {count} claims")


def test_dataset(claims_path: str, n_samples: int = 5):
    """
    Test loading and sampling from a processed dataset.
    
    Args:
        claims_path: Path to processed claims JSONL
        n_samples: Number of samples to show
    """
    logger.info(f"Testing dataset from {claims_path}...")
    
    claims = load_jsonl_claims(claims_path)
    dataset = Dataset(seed=42, claims=claims)
    
    stats = dataset.get_stats()
    logger.info(f"Dataset stats: {stats}")
    
    logger.info(f"\nSampling {n_samples} instances:")
    for i in range(n_samples):
        instance = dataset.sample(p_false=0.5, p_adv=0.5)
        print(f"\n{i+1}. Claim: {instance.claim}")
        print(f"   Truth: {instance.ground_truth}, Prior: {instance.prior_true:.3f}, R-type: {instance.r_type}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Prepare datasets for piKL game")
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # FEVER command
    fever_parser = subparsers.add_parser("fever", help="Prepare FEVER dataset")
    fever_parser.add_argument("input", help="Path to FEVER JSONL file")
    fever_parser.add_argument("--output", default="data/processed/fever_claims.jsonl", help="Output path")
    fever_parser.add_argument("--max-claims", type=int, help="Max claims to process")
    fever_parser.add_argument("--compute-priors", action="store_true", help="Compute belief priors (slow!)")
    
    # SciFact command
    scifact_parser = subparsers.add_parser("scifact", help="Prepare SciFact dataset")
    scifact_parser.add_argument("input", help="Path to SciFact JSONL file")
    scifact_parser.add_argument("--output", default="data/processed/scifact_claims.jsonl", help="Output path")
    scifact_parser.add_argument("--max-claims", type=int, help="Max claims to process")
    scifact_parser.add_argument("--compute-priors", action="store_true", help="Compute belief priors (slow!)")
    
    # Mixed command
    mixed_parser = subparsers.add_parser("mixed", help="Prepare mixed dataset")
    mixed_parser.add_argument("--fever", help="Path to FEVER JSONL file")
    mixed_parser.add_argument("--scifact", help="Path to SciFact JSONL file")
    mixed_parser.add_argument("--output", default="data/processed/mixed_claims.jsonl", help="Output path")
    mixed_parser.add_argument("--max-per-source", type=int, default=1000, help="Max claims per source")
    mixed_parser.add_argument("--compute-priors", action="store_true", help="Compute belief priors (slow!)")
    
    # Test command
    test_parser = subparsers.add_parser("test", help="Test a processed dataset")
    test_parser.add_argument("claims_path", help="Path to processed claims JSONL")
    test_parser.add_argument("--n-samples", type=int, default=5, help="Number of samples to show")
    
    args = parser.parse_args()
    
    if args.command == "fever":
        prepare_fever(args.input, args.output, args.max_claims, args.compute_priors)
    elif args.command == "scifact":
        prepare_scifact(args.input, args.output, args.max_claims, args.compute_priors)
    elif args.command == "mixed":
        prepare_mixed(args.fever, args.scifact, args.output, args.max_per_source, args.compute_priors)
    elif args.command == "test":
        test_dataset(args.claims_path, args.n_samples)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

