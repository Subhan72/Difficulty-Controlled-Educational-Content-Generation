"""
Script to download and analyze the RACE dataset from Hugging Face.
RACE-M (Middle school) → EASY
RACE-H (High school) → HARD
"""

import datasets
from datasets import load_dataset
import pandas as pd
import json
from collections import Counter

def download_race_dataset():
    """Download RACE dataset from Hugging Face"""
    print("Downloading RACE dataset from Hugging Face...")
    print("RACE has 3 subsets: 'all', 'middle' (EASY), 'high' (HARD)")
    print("Each subset has splits: 'train', 'test', 'validation'")
    
    # Load all subsets
    datasets_dict = {}
    for subset in ['all', 'middle', 'high']:
        print(f"\nLoading subset: {subset}...")
        try:
            datasets_dict[subset] = load_dataset("race", subset)
        except Exception as e:
            print(f"Warning: Could not load subset '{subset}': {e}")
    
    print("\n" + "="*50)
    print("Dataset downloaded successfully!")
    print("="*50)
    
    return datasets_dict

def analyze_dataset(datasets_dict):
    """Analyze the structure and content of the RACE dataset"""
    print("\n" + "="*50)
    print("DATASET ANALYSIS")
    print("="*50)
    
    # Analyze each subset
    for subset_name, dataset in datasets_dict.items():
        print(f"\n{'='*60}")
        print(f"SUBSET: {subset_name.upper()}")
        if subset_name == 'middle':
            print("Difficulty: EASY (Middle school level)")
        elif subset_name == 'high':
            print("Difficulty: HARD (High school level)")
        print(f"{'='*60}")
        
        # Print dataset splits
        print(f"\nAvailable splits: {list(dataset.keys())}")
        
        for split_name, split_data in dataset.items():
            print(f"\n  Split: {split_name}")
            print(f"  Number of examples: {len(split_data)}")
            print(f"  Features: {list(split_data.features.keys())}")
            
            # Show first example
            if len(split_data) > 0:
                print(f"\n  First example structure:")
                example = split_data[0]
                for key, value in example.items():
                    if isinstance(value, str) and len(value) > 150:
                        print(f"    {key}: {value[:150]}...")
                    elif isinstance(value, list):
                        print(f"    {key}: list with {len(value)} items")
                        if len(value) > 0 and isinstance(value[0], str) and len(value[0]) > 50:
                            print(f"      First item: {value[0][:50]}...")
                    else:
                        print(f"    {key}: {value}")
        
        # Summary statistics
        total_examples = sum(len(split_data) for split_data in dataset.values())
        print(f"\n  Total examples in '{subset_name}' subset: {total_examples}")
    
    return datasets_dict

def save_sample_data(datasets_dict, output_file="dataset_sample.json", num_samples=3):
    """Save a few sample examples to JSON for inspection"""
    print(f"\nSaving {num_samples} sample examples per subset to {output_file}...")
    
    samples = []
    for subset_name, dataset in datasets_dict.items():
        for split_name, split_data in dataset.items():
            for i in range(min(num_samples, len(split_data))):
                example = split_data[i]
                # Convert to serializable format
                sample = {}
                for key, value in example.items():
                    if isinstance(value, (list, dict)):
                        sample[key] = value
                    else:
                        sample[key] = str(value)
                samples.append({
                    'subset': subset_name,
                    'split': split_name,
                    'difficulty': 'EASY' if subset_name == 'middle' else 'HARD' if subset_name == 'high' else 'UNKNOWN',
                    'example': sample
                })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    
    print(f"Sample data saved to {output_file}")

if __name__ == "__main__":
    # Download dataset
    datasets_dict = download_race_dataset()
    
    # Analyze dataset
    analyze_dataset(datasets_dict)
    
    # Save sample data
    save_sample_data(datasets_dict)
    
    print("\n" + "="*50)
    print("Analysis complete!")
    print("="*50)
    print("\nKey findings:")
    print("- RACE dataset has 3 subsets: 'all', 'middle' (EASY), 'high' (HARD)")
    print("- Each subset has splits: 'train', 'test', 'validation'")
    print("- Columns: example_id, article, question, options, answer")
    print("- Each example has one question with multiple choice options")

