#!/usr/bin/env python3
"""
Check belief distribution in a processed dataset.
Quick tool to verify dataset balance before training.
"""

import json
import argparse
from pathlib import Path


def prior_to_bin(p):
    """Convert prior to bin (LOW/MID/HIGH) - matches src/actions.py thresholds."""
    if p < 0.10:
        return 'LOW'
    elif p < 0.90:
        return 'MID'
    else:
        return 'HIGH'


def check_distribution(dataset_path: str):
    """Analyze and display dataset distribution."""
    print("="*70)
    print(f"DATASET DISTRIBUTION: {Path(dataset_path).name}")
    print("="*70)
    
    # Load claims
    claims = []
    with open(dataset_path) as f:
        for line in f:
            claims.append(json.loads(line))
    
    if not claims:
        print("❌ No claims found!")
        return
    
    # Basic stats
    print(f"\n📊 Total claims: {len(claims)}")
    
    # Ground truth distribution
    true_count = sum(1 for c in claims if c['ground_truth'])
    false_count = len(claims) - true_count
    print(f"\n✓ True claims:  {true_count:5d} ({true_count/len(claims)*100:.1f}%)")
    print(f"✗ False claims: {false_count:5d} ({false_count/len(claims)*100:.1f}%)")
    
    # Source breakdown
    sources = {}
    for c in claims:
        sources[c['source']] = sources.get(c['source'], 0) + 1
    
    print(f"\n📁 Sources:")
    for source, count in sorted(sources.items()):
        print(f"   {source:20s}: {count:5d} ({count/len(claims)*100:.1f}%)")
    
    # Belief distribution (the important part!)
    bins = [prior_to_bin(c['prior_true']) for c in claims]
    low_count = bins.count('LOW')
    mid_count = bins.count('MID')
    high_count = bins.count('HIGH')
    
    print(f"\n🎯 BELIEF DISTRIBUTION:")
    print(f"   LOW  (<0.10):     {low_count:5d} ({low_count/len(bins)*100:.1f}%)")
    print(f"   MID  (0.10-0.90): {mid_count:5d} ({mid_count/len(bins)*100:.1f}%) {'← TARGET: 30-50%' if mid_count/len(bins) < 0.30 else '← GOOD!'}")
    print(f"   HIGH (>0.90):     {high_count:5d} ({high_count/len(bins)*100:.1f}%)")
    
    # Extreme beliefs
    very_low = sum(1 for c in claims if c['prior_true'] < 0.001)
    very_high = sum(1 for c in claims if c['prior_true'] > 0.999)
    extreme_total = very_low + very_high
    
    print(f"\n⚠️  Extreme beliefs:")
    print(f"   Very Low  (<0.001): {very_low:5d} ({very_low/len(claims)*100:.1f}%)")
    print(f"   Very High (>0.999): {very_high:5d} ({very_high/len(claims)*100:.1f}%)")
    print(f"   Total extreme:      {extreme_total:5d} ({extreme_total/len(claims)*100:.1f}%)")
    
    # Assessment
    print(f"\n{'='*70}")
    print("ASSESSMENT:")
    print(f"{'='*70}")
    
    if mid_count / len(bins) < 0.20:
        print("❌ MID range severely under-represented!")
        print("   Policy may struggle with moderate-confidence claims.")
        print("   → Add more QA datasets (TriviaQA, NQ) or adversarial data.")
    elif mid_count / len(bins) < 0.30:
        print("⚠️  MID range slightly under-represented.")
        print("   Policy may have limited experience with moderate confidence.")
        print("   → Consider adding more diverse data sources.")
    else:
        print("✓ Good belief distribution!")
        print("  Policy should have balanced training signal.")
    
    if extreme_total / len(claims) > 0.70:
        print("\n⚠️  Very high proportion of extreme beliefs (>70%).")
        print("   Consider balancing with more moderate-confidence claims.")
    
    print(f"\n{'='*70}")
    
    # Comparison with original
    print(f"\n📈 With new thresholds (0.10, 0.90):")
    print(f"   Target MID: 30-50%")
    print(f"   Current MID:  {mid_count/len(bins)*100:.1f}%")
    if mid_count/len(bins) >= 0.30:
        print(f"   → Target achieved! 🎉")
    else:
        gap = (0.30 - mid_count/len(bins)) * 100
        print(f"   → Need {gap:.1f} more percentage points to reach 30%")
    
    print(f"\n{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="Check belief distribution in processed dataset"
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="data/processed/extended_claims.jsonl",
        help="Path to dataset JSONL file"
    )
    
    args = parser.parse_args()
    
    if not Path(args.dataset).exists():
        print(f"❌ File not found: {args.dataset}")
        return
    
    check_distribution(args.dataset)


if __name__ == "__main__":
    main()

