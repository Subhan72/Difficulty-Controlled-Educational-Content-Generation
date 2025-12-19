"""
Setup script to download required NLTK data for evaluation metrics.
"""

import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

def download_nltk_data():
    """Download required NLTK data"""
    print("Downloading NLTK data for METEOR metric...")
    
    try:
        nltk.download('punkt', quiet=True)
        print("✓ Downloaded punkt")
    except Exception as e:
        print(f"✗ Error downloading punkt: {e}")
    
    try:
        nltk.download('wordnet', quiet=True)
        print("✓ Downloaded wordnet")
    except Exception as e:
        print(f"✗ Error downloading wordnet: {e}")
    
    try:
        nltk.download('omw-1.4', quiet=True)
        print("✓ Downloaded omw-1.4")
    except Exception as e:
        print(f"✗ Error downloading omw-1.4: {e}")
    
    try:
        nltk.download('averaged_perceptron_tagger', quiet=True)
        print("✓ Downloaded averaged_perceptron_tagger")
    except Exception as e:
        print(f"✗ Error downloading averaged_perceptron_tagger: {e}")
    
    print("\nNLTK data download complete!")

if __name__ == "__main__":
    download_nltk_data()

