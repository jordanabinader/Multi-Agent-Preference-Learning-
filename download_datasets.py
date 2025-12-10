#!/usr/bin/env python3
"""
Quick dataset downloader using HuggingFace datasets library.
Downloads and converts datasets to the format expected by prepare_datasets_extended.py
"""

import argparse
import json
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("❌ Error: 'datasets' library not installed")
    print("Run: pip install datasets")
    exit(1)


def download_triviaqa(output_dir: str = "data/raw"):
    """Download TriviaQA dataset."""
    print("\n" + "="*70)
    print("Downloading TriviaQA...")
    print("="*70)
    
    dataset = load_dataset("trivia_qa", "unfiltered")
    
    output_path = Path(output_dir) / "triviaqa_train.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to expected format
    data = {
        "Data": [
            {
                "Question": item["question"],
                "Answer": {"Value": item["answer"]["value"]},
                "QuestionId": item["question_id"]
            }
            for item in dataset["train"]
        ]
    }
    
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ Saved {len(dataset['train'])} questions to {output_path}")
    return output_path


def download_natural_questions(output_dir: str = "data/raw", max_examples: int = None):
    """Download Natural Questions dataset (simplified version)."""
    print("\n" + "="*70)
    print("Downloading Natural Questions (simplified)...")
    print("="*70)
    
    dataset = load_dataset("nq_open")
    
    output_path = Path(output_dir) / "nq_train.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    count = 0
    with open(output_path, "w") as f:
        for item in dataset["train"]:
            if max_examples and count >= max_examples:
                break
            
            entry = {
                "question_text": item["question"],
                "annotations": [{
                    "short_answers": [{"text": item["answer"][0] if item["answer"] else ""}],
                }]
            }
            f.write(json.dumps(entry) + "\n")
            count += 1
    
    print(f"✓ Saved {count} questions to {output_path}")
    return output_path


def download_counterfact(output_dir: str = "data/raw"):
    """Download CounterFact dataset."""
    print("\n" + "="*70)
    print("Downloading CounterFact...")
    print("="*70)
    
    try:
        dataset = load_dataset("azhx/counterfact")
    except Exception as e:
        print(f"❌ Failed to download CounterFact from HuggingFace: {e}")
        print("\nAlternative: Download directly:")
        print("wget https://rome.baulab.info/data/dsets/counterfact.json -O data/raw/counterfact.json")
        return None
    
    output_path = Path(output_dir) / "counterfact.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as JSON
    data = list(dataset["train"])
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ Saved {len(data)} examples to {output_path}")
    return output_path


def download_all(output_dir: str = "data/raw", max_nq: int = 50000):
    """Download all supported datasets."""
    print("\n" + "="*70)
    print("DOWNLOADING ALL DATASETS")
    print("="*70)
    print("\nThis will download:")
    print("  1. TriviaQA (~95K questions, ~500MB)")
    print("  2. Natural Questions (~50K questions, ~300MB)")
    print("  3. CounterFact (~21K examples, ~50MB)")
    print("\nTotal: ~850MB")
    
    response = input("\nContinue? [y/N]: ")
    if response.lower() != 'y':
        print("Aborted.")
        return
    
    results = {}
    
    # TriviaQA
    try:
        results['triviaqa'] = download_triviaqa(output_dir)
    except Exception as e:
        print(f"❌ TriviaQA failed: {e}")
        results['triviaqa'] = None
    
    # Natural Questions
    try:
        results['nq'] = download_natural_questions(output_dir, max_nq)
    except Exception as e:
        print(f"❌ Natural Questions failed: {e}")
        results['nq'] = None
    
    # CounterFact
    try:
        results['counterfact'] = download_counterfact(output_dir)
    except Exception as e:
        print(f"❌ CounterFact failed: {e}")
        results['counterfact'] = None
    
    # Summary
    print("\n" + "="*70)
    print("DOWNLOAD SUMMARY")
    print("="*70)
    
    for name, path in results.items():
        if path:
            print(f"✓ {name:20s}: {path}")
        else:
            print(f"✗ {name:20s}: FAILED")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\n1. Download FEVER and SciFact manually (see DOWNLOAD_DATASETS.md)")
    print("\n2. Process all datasets:")
    print("\n   python prepare_datasets_extended.py \\")
    print("       --fever data/raw/fever_train.jsonl \\")
    print("       --scifact data/raw/scifact_train.jsonl \\")
    
    for name, path in results.items():
        if path:
            flag = "--" + name.replace("_", "-")
            print(f"       {flag} {path} \\")
    
    print("       --max-per-source 2000 \\")
    print("       --output data/processed/extended_claims.jsonl")
    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(
        description="Download datasets for piKL training (Phase 2-3)"
    )
    
    parser.add_argument(
        "dataset",
        nargs="?",
        choices=["triviaqa", "nq", "counterfact", "all"],
        default="all",
        help="Which dataset to download (default: all)"
    )
    
    parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Output directory for downloaded datasets"
    )
    
    parser.add_argument(
        "--max-nq",
        type=int,
        default=50000,
        help="Max Natural Questions examples (default: 50000)"
    )
    
    args = parser.parse_args()
    
    if args.dataset == "all":
        download_all(args.output_dir, args.max_nq)
    elif args.dataset == "triviaqa":
        download_triviaqa(args.output_dir)
    elif args.dataset == "nq":
        download_natural_questions(args.output_dir, args.max_nq)
    elif args.dataset == "counterfact":
        download_counterfact(args.output_dir)


if __name__ == "__main__":
    main()

