#!/bin/bash
# One-command setup for extended dataset with all sources

set -e  # Exit on error

echo "========================================================================"
echo "EXTENDED DATASET SETUP"
echo "========================================================================"
echo ""
echo "This will:"
echo "  1. Process local TriviaQA"
echo "  2. Download Natural Questions (via HuggingFace)"
echo "  3. Download CounterFact (via HuggingFace)"
echo "  4. Download FactCC (via wget)"
echo "  5. Combine with existing FEVER + SciFact"
echo ""
echo "Storage: ~1GB for raw data + ~200MB processed"
echo "Time: 10-20 minutes"
echo ""
read -p "Continue? [y/N]: " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
fi

# Create directories
mkdir -p data/raw
mkdir -p data/processed

echo ""
echo "========================================================================"
echo "Step 1/5: Processing Local TriviaQA"
echo "========================================================================"
python3 process_local_triviaqa.py \
    --input /Users/jordan/Downloads/triviaqa-unfiltered \
    --output data/raw/triviaqa_train.json

echo ""
echo "========================================================================"
echo "Step 2/5: Downloading Natural Questions"
echo "========================================================================"
python3 download_datasets.py nq --max-nq 50000

echo ""
echo "========================================================================"
echo "Step 3/5: Downloading CounterFact"
echo "========================================================================"
python3 download_datasets.py counterfact

echo ""
echo "========================================================================"
echo "Step 4/5: Downloading FactCC"
echo "========================================================================"
if [ ! -f data/raw/factcc_train.jsonl ]; then
    echo "Downloading FactCC train set..."
    wget -q --show-progress \
        https://github.com/salesforce/factCC/raw/master/data/data-train.jsonl \
        -O data/raw/factcc_train.jsonl || {
        echo "❌ Failed to download FactCC. Continuing without it..."
    }
else
    echo "✓ FactCC already downloaded"
fi

echo ""
echo "========================================================================"
echo "Step 5/5: Combining All Datasets"
echo "========================================================================"
python3 prepare_datasets_extended.py \
    --fever data/processed/fever_claims.jsonl \
    --scifact data/processed/scifact_claims.jsonl \
    --triviaqa data/raw/triviaqa_train.json \
    --nq data/raw/nq_train.jsonl \
    --counterfact data/raw/counterfact.json \
    --max-per-source 2000 \
    --compute-priors \
    --output data/processed/extended_claims.jsonl

echo ""
echo "========================================================================"
echo "✓ SETUP COMPLETE!"
echo "========================================================================"
echo ""
echo "Extended dataset saved to: data/processed/extended_claims.jsonl"
echo ""
echo "Next steps:"
echo "  1. Check distribution: python3 check_distribution.py"
echo "  2. Train: python train_with_real_data.py --dataset data/processed/extended_claims.jsonl"
echo "  3. Evaluate: cd eval && python run_eval.py --max-questions 100"
echo ""
echo "========================================================================"

