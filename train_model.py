"""
Training script for fine-tuning T5-small on RACE dataset with difficulty conditioning.
Optimized for RTX 3080 10GB GPU.
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split

class RACEDataset(Dataset):
    """Dataset class for RACE question generation"""
    
    def __init__(self, data, tokenizer, max_input_length=512, max_output_length=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Tokenize input
        input_encoding = self.tokenizer(
            item['input'],
            max_length=self.max_input_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Tokenize output
        output_encoding = self.tokenizer(
            item['output'],
            max_length=self.max_output_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': output_encoding['input_ids'].squeeze()
        }

def load_processed_data(data_path="processed_data/train.json", use_existing_splits=True):
    """
    Load preprocessed data.
    If use_existing_splits is True, tries to load train/test/validation separately.
    """
    data_dir = os.path.dirname(data_path) if os.path.dirname(data_path) else "processed_data"
    
    # Try to load existing splits if available
    if use_existing_splits:
        train_path = os.path.join(data_dir, "train.json")
        test_path = os.path.join(data_dir, "test.json")
        val_path = os.path.join(data_dir, "validation.json")
        
        if all(os.path.exists(p) for p in [train_path, test_path, val_path]):
            print(f"Loading data with existing splits from {data_dir}...")
            splits = {}
            for split_name, path in [('train', train_path), ('test', test_path), ('validation', val_path)]:
                split_data = []
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        split_data.append(json.loads(line))
                splits[split_name] = split_data
                print(f"  {split_name}: {len(split_data)} examples")
            return splits
    
    # Fallback to loading single file
    print(f"Loading processed data from {data_path}...")
    
    if data_path.endswith('.json'):
        # JSONL format
        data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
    elif data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
        data = df.to_dict('records')
    else:
        raise ValueError(f"Unsupported file format: {data_path}")
    
    print(f"Loaded {len(data)} examples")
    return data

def prepare_datasets(data, tokenizer, test_size=0.1, val_size=0.1, save_splits=True, output_dir=None):
    """
    Prepare datasets for training.
    If data is a dict with 'train', 'test', 'validation' keys, uses those splits.
    Otherwise, splits the data randomly.
    """
    # Check if data already has splits
    if isinstance(data, dict) and all(k in data for k in ['train', 'test', 'validation']):
        print("\nUsing existing train/test/validation splits from dataset...")
        train_data = data['train']
        val_data = data['validation']
        test_data = data['test']
    else:
        # Split data randomly
        print("\nSplitting data into train/val/test sets...")
        
        # First split: train+val vs test
        train_val_data, test_data = train_test_split(
            data, test_size=test_size, random_state=42, shuffle=True
        )
        
        # Second split: train vs val
        train_data, val_data = train_test_split(
            train_val_data, test_size=val_size/(1-test_size), random_state=42, shuffle=True
        )
    
    print(f"Train: {len(train_data)} examples")
    print(f"Validation: {len(val_data)} examples")
    print(f"Test: {len(test_data)} examples")
    
    # Save test data for evaluation
    if save_splits and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        test_file = os.path.join(output_dir, "test_data.json")
        with open(test_file, 'w', encoding='utf-8') as f:
            for item in test_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Test data saved to {test_file}")
    
    # Create datasets
    train_dataset = RACEDataset(train_data, tokenizer)
    val_dataset = RACEDataset(val_data, tokenizer)
    test_dataset = RACEDataset(test_data, tokenizer)
    
    return train_dataset, val_dataset, test_dataset

def train_model(
    model_name="t5-small",
    data_path="processed_data/train.json",
    output_dir="models/t5-race-difficulty",
    num_epochs=3,
    batch_size=8,  # Optimized for RTX 3080 10GB
    gradient_accumulation_steps=4,  # Effective batch size = 8 * 4 = 32
    learning_rate=3e-4,
    max_input_length=512,
    max_output_length=128,
    save_steps=1000,
    eval_steps=500,
    logging_steps=100
):
    """Train T5 model on RACE dataset"""
    
    # Check GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load tokenizer and model
    print(f"\nLoading {model_name}...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    # Move model to device
    model.to(device)
    
    # Load and prepare data (try to use existing splits)
    data = load_processed_data(data_path, use_existing_splits=True)
    train_dataset, val_dataset, test_dataset = prepare_datasets(
        data, tokenizer, save_splits=True, output_dir=output_dir
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=500,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_steps=save_steps,
        eval_strategy="steps",  # Changed from evaluation_strategy in newer transformers
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,  # Use mixed precision for RTX 3080
        dataloader_pin_memory=True,
        report_to="none",  # Disable wandb/tensorboard
        remove_unused_columns=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save final model
    print(f"\nSaving final model to {output_dir}...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    print(f"Test Loss: {test_results['eval_loss']:.4f}")
    
    # Save test results
    with open(os.path.join(output_dir, "test_results.json"), 'w') as f:
        json.dump(test_results, f, indent=2)
    
    print(f"\nTraining complete! Model saved to {output_dir}")
    
    return trainer, model, tokenizer

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train T5 on RACE dataset")
    parser.add_argument("--data_path", type=str, default="processed_data/train.json",
                       help="Path to processed data")
    parser.add_argument("--output_dir", type=str, default="models/t5-race-difficulty",
                       help="Output directory for model")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size per device")
    parser.add_argument("--learning_rate", type=float, default=3e-4,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    train_model(
        data_path=args.data_path,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )