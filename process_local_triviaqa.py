#!/usr/bin/env python3
"""
Process local TriviaQA dataset from triviaqa-unfiltered folder.
Converts to format expected by prepare_datasets_extended.py
"""

import json
from pathlib import Path

def process_local_triviaqa(
    triviaqa_root: str = "/Users/jordan/Downloads/triviaqa-unfiltered",
    output_path: str = "data/raw/triviaqa_train.json"
):
    """
    Process local TriviaQA dataset.
    
    Args:
        triviaqa_root: Path to triviaqa-unfiltered folder
        output_path: Where to save processed data
    """
    print("="*70)
    print("Processing Local TriviaQA")
    print("="*70)
    
    # Find the train file
    train_file = Path(triviaqa_root) / "qa" / "wikipedia-train.json"
    
    if not train_file.exists():
        # Try alternative structure
        train_file = Path(triviaqa_root) / "unfiltered-web-train.json"
    
    if not train_file.exists():
        print(f"❌ Could not find TriviaQA train file in {triviaqa_root}")
        print("Expected one of:")
        print(f"  - {triviaqa_root}/qa/wikipedia-train.json")
        print(f"  - {triviaqa_root}/unfiltered-web-train.json")
        return None
    
    print(f"Found: {train_file}")
    print("Loading...")
    
    with open(train_file) as f:
        data = json.load(f)
    
    # Check format and convert if needed
    if "Data" in data:
        # Already in correct format
        questions = data["Data"]
    else:
        # Need to convert
        questions = []
        for item in data:
            questions.append({
                "Question": item.get("Question", item.get("question", "")),
                "Answer": item.get("Answer", {"Value": item.get("answer", {}).get("value", "")}),
                "QuestionId": item.get("QuestionId", item.get("question_id", ""))
            })
        data = {"Data": questions}
    
    # Save
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ Processed {len(questions)} questions")
    print(f"✓ Saved to: {output}")
    print("="*70)
    
    return output


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Process local TriviaQA dataset")
    parser.add_argument(
        "--input",
        default="/Users/jordan/Downloads/triviaqa-unfiltered",
        help="Path to triviaqa-unfiltered folder"
    )
    parser.add_argument(
        "--output",
        default="data/raw/triviaqa_train.json",
        help="Output path"
    )
    
    args = parser.parse_args()
    process_local_triviaqa(args.input, args.output)

