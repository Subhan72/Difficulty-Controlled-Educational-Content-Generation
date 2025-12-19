"""
Preprocessing script for RACE dataset with difficulty conditioning.
Formats data for T5 fine-tuning with difficulty labels (EASY/HARD).
"""

import datasets
from datasets import load_dataset
import json
import pandas as pd
from tqdm import tqdm
import os

def format_for_t5(article, question, options, answer, difficulty):
    """
    Format a single example for T5 training.
    
    RACE dataset structure: Each example has one question with multiple choice options.
    
    Input: Generate a <DIFFICULTY> question. Passage: [Article text]
    Output: [Question] <SEP> [Answer]
    
    Args:
        article: The passage text
        question: Single question string
        options: List of 4 options [A, B, C, D]
        answer: Answer letter (A, B, C, or D)
        difficulty: EASY or HARD
    """
    # Handle case where question might be a list (shouldn't happen in RACE, but be safe)
    if isinstance(question, list):
        question = question[0] if question else ""
    
    # Handle case where answer might be a list
    if isinstance(answer, list):
        answer_letter = answer[0] if answer else ""
    else:
        answer_letter = answer
    
    # Get answer index (A=0, B=1, C=2, D=3)
    answer_index = ord(answer_letter.upper()) - ord('A') if answer_letter and len(answer_letter) > 0 else 0
    
    # Extract the actual answer text from options
    if isinstance(options, list) and len(options) > 0:
        # Handle nested lists (shouldn't happen in RACE, but be safe)
        if isinstance(options[0], list):
            question_options = options[0]
        else:
            question_options = options
        
        # Get the answer text
        if answer_index < len(question_options):
            answer_text = question_options[answer_index]
        else:
            answer_text = answer_letter
    else:
        answer_text = answer_letter
    
    # Create input
    input_text = f"Generate a {difficulty} question. Passage: {article}"
    
    # Create output
    output_text = f"{question} <SEP> {answer_text}"
    
    return {
        'input': input_text,
        'output': output_text,
        'difficulty': difficulty,
        'article': article,
        'question': question,
        'answer': answer_text,
        'answer_letter': answer_letter
    }

def preprocess_race_dataset(output_dir="processed_data"):
    """
    Preprocess RACE dataset for fine-tuning.
    
    RACE dataset structure:
    - Subsets: 'all', 'middle' (EASY), 'high' (HARD)
    - Splits: 'train', 'test', 'validation' (already provided)
    - Columns: example_id, article, question, options, answer
    """
    print("Loading RACE dataset...")
    
    # Load middle (EASY) and high (HARD) subsets separately
    print("Loading RACE subsets: 'middle' (EASY) and 'high' (HARD)...")
    dataset_middle = load_dataset("race", "middle")
    dataset_high = load_dataset("race", "high")
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_examples = []
    
    # Process middle school subset (EASY difficulty)
    print("\n" + "="*50)
    print("Processing MIDDLE subset (EASY difficulty)")
    print("="*50)
    for split_name, split_data in dataset_middle.items():
        print(f"\nProcessing {split_name} split ({len(split_data)} examples)...")
        
        for example in tqdm(split_data, desc=f"Processing middle_{split_name}"):
            # Extract fields - RACE dataset structure
            article = example.get('article', '')
            question = example.get('question', '')  # Single question, not questions
            options = example.get('options', [])
            answer = example.get('answer', '')  # Single answer letter, not answers
            example_id = example.get('example_id', '')
            
            # Skip if essential fields are missing
            if not article or not question or not answer:
                continue
            
            # Format example with EASY difficulty
            formatted = format_for_t5(article, question, options, answer, "EASY")
            formatted['split'] = split_name
            formatted['example_id'] = example_id
            all_examples.append(formatted)
    
    # Process high school subset (HARD difficulty)
    print("\n" + "="*50)
    print("Processing HIGH subset (HARD difficulty)")
    print("="*50)
    for split_name, split_data in dataset_high.items():
        print(f"\nProcessing {split_name} split ({len(split_data)} examples)...")
        
        for example in tqdm(split_data, desc=f"Processing high_{split_name}"):
            # Extract fields - RACE dataset structure
            article = example.get('article', '')
            question = example.get('question', '')  # Single question, not questions
            options = example.get('options', [])
            answer = example.get('answer', '')  # Single answer letter, not answers
            example_id = example.get('example_id', '')
            
            # Skip if essential fields are missing
            if not article or not question or not answer:
                continue
            
            # Format example with HARD difficulty
            formatted = format_for_t5(article, question, options, answer, "HARD")
            formatted['split'] = split_name
            formatted['example_id'] = example_id
            all_examples.append(formatted)
    
    # Convert to DataFrame for easier handling
    df = pd.DataFrame(all_examples)
    
    # Save all data combined
    all_file = os.path.join(output_dir, "all_data.json")
    df.to_json(all_file, orient='records', lines=True)
    
    # Also save as CSV for inspection
    csv_file = os.path.join(output_dir, "all_data.csv")
    df.to_csv(csv_file, index=False)
    
    # Save by split (train, test, validation) to maintain original splits
    for split_name in ['train', 'test', 'validation']:
        split_df = df[df['split'] == split_name]
        if len(split_df) > 0:
            split_file = os.path.join(output_dir, f"{split_name}.json")
            split_df.to_json(split_file, orient='records', lines=True)
            print(f"Saved {split_name} split: {len(split_df)} examples")
    
    # Also save combined train file (for backward compatibility)
    train_df = df[df['split'] == 'train']
    if len(train_df) > 0:
        train_file = os.path.join(output_dir, "train.json")
        train_df.to_json(train_file, orient='records', lines=True)
    
    # Print statistics
    print("\n" + "="*50)
    print("PREPROCESSING STATISTICS")
    print("="*50)
    print(f"Total examples: {len(df)}")
    print(f"\nSplit distribution:")
    print(df['split'].value_counts())
    print(f"\nDifficulty distribution:")
    print(df['difficulty'].value_counts())
    print(f"\nDifficulty by split:")
    print(df.groupby(['split', 'difficulty']).size())
    print(f"\nAverage input length: {df['input'].str.len().mean():.1f} characters")
    print(f"Average output length: {df['output'].str.len().mean():.1f} characters")
    
    # Save statistics
    # Convert groupby result to JSON-serializable format
    difficulty_by_split = {}
    for (split, difficulty), count in df.groupby(['split', 'difficulty']).size().items():
        key = f"{split}_{difficulty}"
        difficulty_by_split[key] = int(count)
    
    stats = {
        'total_examples': len(df),
        'split_distribution': df['split'].value_counts().to_dict(),
        'difficulty_distribution': df['difficulty'].value_counts().to_dict(),
        'difficulty_by_split': difficulty_by_split,
        'avg_input_length': float(df['input'].str.len().mean()),
        'avg_output_length': float(df['output'].str.len().mean())
    }
    
    with open(os.path.join(output_dir, "stats.json"), 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nProcessed data saved to {output_dir}/")
    print(f"  - all_data.json (all examples, JSONL format)")
    print(f"  - all_data.csv (all examples, CSV format)")
    print(f"  - train.json, test.json, validation.json (by split)")
    print(f"  - stats.json (statistics)")
    
    return df

if __name__ == "__main__":
    df = preprocess_race_dataset()
    print("\nPreprocessing complete!")