"""
Evaluation script for the fine-tuned T5 model.
Computes BLEU, ROUGE, and METEOR scores.
"""

import os
import json
import torch
from torch.utils.data import DataLoader
from transformers import T5ForConditionalGeneration, T5Tokenizer
import pandas as pd
from tqdm import tqdm
import numpy as np
from train_model import RACEDataset, load_processed_data
from sklearn.model_selection import train_test_split

def load_metrics():
    """Load evaluation metrics using evaluate library"""
    try:
        # Try new evaluate library (recommended)
        import evaluate
        bleu = evaluate.load("sacrebleu")
        rouge = evaluate.load("rouge")
        meteor = evaluate.load("meteor")
    except ImportError:
        try:
            # Fallback to datasets load_metric (deprecated but might work)
            from datasets import load_metric
            bleu = load_metric("sacrebleu")
            rouge = load_metric("rouge")
            meteor = load_metric("meteor")
        except:
            # Manual fallback
            import sacrebleu
            from rouge_score import rouge_scorer
            bleu = None
            rouge = None
            meteor = None
    return bleu, rouge, meteor

def generate_predictions(model, tokenizer, dataset, device, max_length=128, num_beams=4):
    """Generate predictions for a dataset"""
    model.eval()
    predictions = []
    references = []
    inputs = []
    
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False)
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating predictions"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Generate predictions
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
            
            # Decode predictions and references
            preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            refs = tokenizer.batch_decode(labels, skip_special_tokens=True)
            inp = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
            
            predictions.extend(preds)
            references.extend(refs)
            inputs.extend(inp)
    
    return predictions, references, inputs

def compute_metrics(predictions, references):
    """Compute BLEU, ROUGE, and METEOR scores"""
    bleu, rouge, meteor = load_metrics()
    
    results = {}
    
    # Compute BLEU
    if bleu is not None:
        try:
            if hasattr(bleu, 'compute'):
                # Evaluate library or datasets API
                bleu_score = bleu.compute(
                    predictions=predictions,
                    references=[[ref] for ref in references]  # sacrebleu expects list of lists
                )
                # Handle different return formats
                if isinstance(bleu_score, dict):
                    results['bleu'] = bleu_score.get('score', bleu_score.get('bleu', 0.0)) / 100.0
                else:
                    results['bleu'] = float(bleu_score) / 100.0 if bleu_score > 1 else float(bleu_score)
            else:
                # Manual BLEU computation
                import sacrebleu
                bleu_score = sacrebleu.corpus_bleu(predictions, [references])
                results['bleu'] = bleu_score.score / 100.0
        except Exception as e:
            print(f"Error computing BLEU: {e}")
            results['bleu'] = 0.0
    else:
        results['bleu'] = 0.0
    
    # Compute ROUGE
    if rouge is not None:
        try:
            rouge_scores = rouge.compute(
                predictions=predictions,
                references=references
            )
            # Handle different return formats
            if isinstance(rouge_scores, dict):
                # Evaluate library format
                results['rouge_l'] = rouge_scores.get('rougeL', {}).get('f', 0.0) if isinstance(rouge_scores.get('rougeL'), dict) else rouge_scores.get('rougeL', 0.0)
                results['rouge_1'] = rouge_scores.get('rouge1', {}).get('f', 0.0) if isinstance(rouge_scores.get('rouge1'), dict) else rouge_scores.get('rouge1', 0.0)
                results['rouge_2'] = rouge_scores.get('rouge2', {}).get('f', 0.0) if isinstance(rouge_scores.get('rouge2'), dict) else rouge_scores.get('rouge2', 0.0)
            else:
                results['rouge_l'] = 0.0
                results['rouge_1'] = 0.0
                results['rouge_2'] = 0.0
        except Exception as e:
            print(f"Error computing ROUGE: {e}")
            # Fallback to rouge-score library
            try:
                from rouge_score import rouge_scorer
                scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
                rouge_1_scores = []
                rouge_2_scores = []
                rouge_l_scores = []
                for pred, ref in zip(predictions, references):
                    scores = scorer.score(ref, pred)
                    rouge_1_scores.append(scores['rouge1'].fmeasure)
                    rouge_2_scores.append(scores['rouge2'].fmeasure)
                    rouge_l_scores.append(scores['rougeL'].fmeasure)
                results['rouge_1'] = np.mean(rouge_1_scores)
                results['rouge_2'] = np.mean(rouge_2_scores)
                results['rouge_l'] = np.mean(rouge_l_scores)
            except Exception as e2:
                print(f"Error with rouge-score fallback: {e2}")
                results['rouge_l'] = 0.0
                results['rouge_1'] = 0.0
                results['rouge_2'] = 0.0
    else:
        results['rouge_l'] = 0.0
        results['rouge_1'] = 0.0
        results['rouge_2'] = 0.0
    
    # Compute METEOR
    if meteor is not None:
        try:
            # METEOR can be computed on all at once or one by one
            try:
                meteor_score = meteor.compute(predictions=predictions, references=references)
                if isinstance(meteor_score, dict):
                    results['meteor'] = meteor_score.get('meteor', 0.0)
                else:
                    results['meteor'] = float(meteor_score)
            except:
                # Fallback to computing one by one
                meteor_scores = []
                for pred, ref in zip(predictions, references):
                    try:
                        meteor_score = meteor.compute(predictions=[pred], references=[ref])
                        meteor_scores.append(meteor_score.get('meteor', 0.0) if isinstance(meteor_score, dict) else float(meteor_score))
                    except:
                        meteor_scores.append(0.0)
                results['meteor'] = np.mean(meteor_scores) if meteor_scores else 0.0
        except Exception as e:
            print(f"Error computing METEOR: {e}")
            results['meteor'] = 0.0
    else:
        results['meteor'] = 0.0
    
    return results

def evaluate_by_difficulty(predictions, references, inputs, data):
    """Evaluate separately for EASY and HARD difficulty"""
    easy_preds = []
    easy_refs = []
    hard_preds = []
    hard_refs = []
    
    for i, item in enumerate(data):
        if i < len(predictions):
            if item['difficulty'] == 'EASY':
                easy_preds.append(predictions[i])
                easy_refs.append(references[i])
            elif item['difficulty'] == 'HARD':
                hard_preds.append(predictions[i])
                hard_refs.append(references[i])
    
    results = {}
    
    if easy_preds:
        results['EASY'] = compute_metrics(easy_preds, easy_refs)
    
    if hard_preds:
        results['HARD'] = compute_metrics(hard_preds, hard_refs)
    
    return results

def evaluate_model(
    model_path="models/t5-race-difficulty",
    data_path="processed_data/train.json",
    output_file="evaluation_results.json",
    test_size=0.1
):
    """Evaluate the fine-tuned model"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    print(f"\nLoading model from {model_path}...")
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    # Load and prepare test data
    print("Loading test data...")
    
    # Try to load saved test data from training
    test_data_path = os.path.join(model_path, "test_data.json")
    if os.path.exists(test_data_path):
        print(f"Loading saved test data from {test_data_path}...")
        test_data = []
        with open(test_data_path, 'r', encoding='utf-8') as f:
            for line in f:
                test_data.append(json.loads(line))
    else:
        print("Saved test data not found. Creating new split...")
        data = load_processed_data(data_path)
        _, test_data = train_test_split(data, test_size=test_size, random_state=42)
    
    # Create test dataset
    test_dataset = RACEDataset(test_data, tokenizer)
    
    # Generate predictions
    print("\nGenerating predictions...")
    predictions, references, inputs = generate_predictions(
        model, tokenizer, test_dataset, device
    )
    
    # Compute overall metrics
    print("\nComputing metrics...")
    overall_metrics = compute_metrics(predictions, references)
    
    # Compute metrics by difficulty
    print("Computing metrics by difficulty...")
    difficulty_metrics = evaluate_by_difficulty(predictions, references, inputs, test_data)
    
    # Save results
    results = {
        'overall': overall_metrics,
        'by_difficulty': difficulty_metrics,
        'num_test_examples': len(test_data)
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print("\nOverall Metrics:")
    for metric, value in overall_metrics.items():
        if isinstance(value, dict):
            print(f"  {metric}:")
            for k, v in value.items():
                print(f"    {k}: {v:.4f}")
        else:
            print(f"  {metric}: {value:.4f}")
    
    print("\nMetrics by Difficulty:")
    for difficulty, metrics in difficulty_metrics.items():
        print(f"\n  {difficulty}:")
        for metric, value in metrics.items():
            if isinstance(value, dict):
                print(f"    {metric}:")
                for k, v in value.items():
                    print(f"      {k}: {v:.4f}")
            else:
                print(f"    {metric}: {value:.4f}")
    
    print(f"\nResults saved to {output_file}")
    
    # Save sample predictions
    sample_output = []
    for i in range(min(20, len(predictions))):
        sample_output.append({
            'input': inputs[i],
            'prediction': predictions[i],
            'reference': references[i],
            'difficulty': test_data[i]['difficulty'] if i < len(test_data) else 'unknown'
        })
    
    with open("sample_predictions.json", 'w', encoding='utf-8') as f:
        json.dump(sample_output, f, indent=2, ensure_ascii=False)
    
    print("Sample predictions saved to sample_predictions.json")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate T5 model")
    parser.add_argument("--model_path", type=str, default="models/t5-race-difficulty",
                       help="Path to trained model")
    parser.add_argument("--data_path", type=str, default="processed_data/train.json",
                       help="Path to processed data")
    parser.add_argument("--output_file", type=str, default="evaluation_results.json",
                       help="Output file for results")
    
    args = parser.parse_args()
    
    evaluate_model(
        model_path=args.model_path,
        data_path=args.data_path,
        output_file=args.output_file
    )

