"""
Main pipeline script to run the complete workflow:
1. Download and analyze dataset
2. Preprocess data
3. Train model
4. Evaluate model
"""

import os
import sys
import subprocess

def run_step(step_name, script_name, description):
    """Run a pipeline step"""
    print("\n" + "="*60)
    print(f"STEP: {step_name}")
    print(f"Description: {description}")
    print("="*60)
    
    if not os.path.exists(script_name):
        print(f"Error: {script_name} not found!")
        return False
    
    try:
        result = subprocess.run([sys.executable, script_name], check=True)
        print(f"\n✓ {step_name} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {step_name} failed with error: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\n✗ {step_name} interrupted by user")
        return False

def main():
    print("="*60)
    print("DIFFICULTY-CONDITIONED QUESTION GENERATION PIPELINE")
    print("="*60)
    
    # Check if user wants to run all steps or specific ones
    if len(sys.argv) > 1:
        steps_to_run = sys.argv[1:]
    else:
        steps_to_run = ['setup', 'download', 'preprocess', 'train', 'evaluate']
    
    steps = {
        'setup': ('setup_nltk.py', 'Setup NLTK data for evaluation'),
        'download': ('download_and_analyze_dataset.py', 'Download and analyze RACE dataset'),
        'preprocess': ('preprocess_race.py', 'Preprocess dataset with difficulty labels'),
        'train': ('train_model.py', 'Train T5-small model'),
        'evaluate': ('evaluate_model.py', 'Evaluate model performance')
    }
    
    for step in steps_to_run:
        if step not in steps:
            print(f"Unknown step: {step}")
            print(f"Available steps: {', '.join(steps.keys())}")
            continue
        
        script, description = steps[step]
        success = run_step(step.upper(), script, description)
        
        if not success:
            print(f"\nPipeline stopped at step: {step}")
            print("Please fix the error and rerun the pipeline.")
            sys.exit(1)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Test the model using Streamlit: streamlit run streamlit_app.py")
    print("2. Check evaluation results in: evaluation_results.json")
    print("3. Check sample predictions in: sample_predictions.json")

if __name__ == "__main__":
    main()

