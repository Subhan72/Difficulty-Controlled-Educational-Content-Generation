# 🎓 AI Question Generator: Difficulty-Conditioned Question Generation with T5

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![Transformers](https://img.shields.io/badge/Transformers-4.30+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**An intelligent question generation system that creates contextually appropriate questions from text passages with controllable difficulty levels**

[Features](#-features) • [Quick Start](#-quick-start) • [Usage](#-usage) • [Results](#-results) • [Architecture](#-architecture)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Technologies](#-technologies)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

This project implements a state-of-the-art **difficulty-conditioned question generation system** using a fine-tuned T5 transformer model. The system can automatically generate high-quality questions from any text passage, with the ability to control question difficulty (EASY or HARD), making it perfect for educational content creation, assessment generation, and reading comprehension applications.

### Key Highlights

- 🧠 **Fine-tuned T5-small model** on the RACE dataset (97,687 examples)
- 🎚️ **Difficulty Control**: Generate questions at EASY or HARD difficulty levels
- 📝 **Multiple Question Types**: Support for both Multiple Choice Questions (MCQ) and Open-Ended questions
- 🚀 **Interactive Web Interface**: Beautiful Streamlit app for easy question generation
- 📊 **Comprehensive Evaluation**: BLEU, ROUGE, and METEOR metrics for quality assessment
- ⚡ **GPU Optimized**: Optimized for RTX 3080 10GB with mixed precision training

---

## ✨ Features

### Core Capabilities

- **🎯 Difficulty-Conditioned Generation**: Control question complexity through simple difficulty labels
- **📚 Multiple Question Formats**: 
  - Multiple Choice Questions (MCQ) with automatically generated distractors
  - Open-ended questions for deeper comprehension
- **📖 Passage Processing**: Intelligent text chunking for long passages
- **🔄 Batch Generation**: Generate multiple diverse questions from a single passage
- **🎨 Interactive UI**: User-friendly Streamlit interface with real-time generation

### Technical Features

- **Fine-tuned Model**: T5-small model specifically trained for question generation
- **Smart Preprocessing**: Automatic data formatting and difficulty labeling
- **Robust Evaluation**: Multi-metric evaluation (BLEU, ROUGE-1/2/L, METEOR)
- **Memory Efficient**: Optimized for GPU memory constraints
- **Production Ready**: Complete pipeline from data preprocessing to model deployment

---

## 🏗️ Architecture

### System Pipeline

```
┌─────────────────┐
│  RACE Dataset   │
│  (HuggingFace)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing   │
│  • Format data   │
│  • Add difficulty│
│  • Split train/  │
│    val/test      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Model Training │
│  • T5-small     │
│  • Fine-tuning  │
│  • Mixed prec.  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Evaluation    │
│  • BLEU/ROUGE   │
│  • METEOR       │
│  • By difficulty│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Streamlit App  │
│  • Interactive  │
│  • Question Gen │
│  • MCQ/Open-end │
└─────────────────┘
```

### Model Architecture

- **Base Model**: T5-small (60M parameters)
- **Task Format**: Seq2Seq generation
- **Input Format**: `"Generate a {DIFFICULTY} question. Passage: {text}"`
- **Output Format**: `"{question} <SEP> {answer}"`
- **Training**: Fine-tuned on 87,866 training examples

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 10GB+ free disk space for model and data

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-question-generator.git
   cd ai-question-generator
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup NLTK data**
   ```bash
   python setup_nltk.py
   ```

### Quick Usage

#### Option 1: Use the Interactive Web App (Recommended)

```bash
streamlit run streamlit_app.py
```

Then open your browser to `http://localhost:8501` and start generating questions!

#### Option 2: Run the Complete Pipeline

```bash
python run_pipeline.py
```

This will:
1. Download and analyze the RACE dataset
2. Preprocess the data with difficulty labels
3. Train the T5 model
4. Evaluate the model performance

#### Option 3: Use Individual Scripts

```bash
# Download dataset
python download_and_analyze_dataset.py

# Preprocess data
python preprocess_race.py

# Train model
python train_model.py

# Evaluate model
python evaluate_model.py
```

---

## 💻 Usage

### Using the Streamlit App

1. **Launch the app**
   ```bash
   streamlit run streamlit_app.py
   ```

2. **Configure settings** (in the sidebar):
   - **Question Type**: Choose between Multiple Choice (MCQ) or Open Ended
   - **Difficulty Level**: Select EASY or HARD
   - **Target Number of Questions**: Set how many questions to generate (3-10)

3. **Input your passage** in the text area

4. **Click "Generate Questions"** and wait for results!

### Programmatic Usage

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

# Load model
model_path = "models/t5-race-difficulty"
tokenizer = T5Tokenizer.from_pretrained(model_path)
model = T5ForConditionalGeneration.from_pretrained(model_path)
model.eval()

# Generate question
passage = "Your text passage here..."
difficulty = "HARD"  # or "EASY"
input_text = f"Generate a {difficulty} question. Passage: {passage}"

inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
outputs = model.generate(
    inputs.input_ids,
    max_length=128,
    num_beams=4,
    early_stopping=True
)

question_answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(question_answer)
```

### Training Custom Models

```bash
python train_model.py \
    --data_path processed_data/train.json \
    --output_dir models/my-custom-model \
    --num_epochs 5 \
    --batch_size 8 \
    --learning_rate 3e-4
```

---

## 📊 Results

### Model Performance

The fine-tuned model achieves the following performance metrics on the test set (4,934 examples):

#### Overall Metrics
| Metric | Score |
|--------|-------|
| **METEOR** | **0.323** |
| **ROUGE-L** | **0.229** |
| **ROUGE-1** | **0.293** |
| **ROUGE-2** | **0.084** |
| **BLEU** | **0.092** |

#### Performance by Difficulty

**EASY Questions:**
- METEOR: 0.330
- ROUGE-L: 0.237
- ROUGE-1: 0.296

**HARD Questions:**
- METEOR: 0.320
- ROUGE-L: 0.226
- ROUGE-1: 0.292

### Dataset Statistics

- **Total Examples**: 97,687
- **Training Set**: 87,866 examples
- **Validation Set**: 4,887 examples
- **Test Set**: 4,934 examples
- **Difficulty Distribution**:
  - EASY: 28,293 examples (29%)
  - HARD: 69,394 examples (71%)

---

## 📁 Project Structure

```
ai-question-generator/
│
├── models/                          # Trained model checkpoints
│   └── t5-race-difficulty/          # Fine-tuned T5 model
│
├── processed_data/                  # Preprocessed datasets
│   ├── train.json                   # Training data
│   ├── validation.json              # Validation data
│   ├── test.json                    # Test data
│   └── stats.json                   # Dataset statistics
│
├── download_and_analyze_dataset.py  # Dataset download script
├── preprocess_race.py               # Data preprocessing
├── train_model.py                   # Model training script
├── evaluate_model.py                # Model evaluation
├── streamlit_app.py                 # Interactive web interface
├── run_pipeline.py                  # Complete pipeline runner
├── setup_nltk.py                    # NLTK setup script
│
├── requirements.txt                 # Python dependencies
├── evaluation_results.json          # Evaluation metrics
├── sample_predictions.json          # Sample model outputs
└── README.md                        # This file
```

---

## 🛠️ Technologies

### Core Libraries
- **PyTorch** (≥2.0.0) - Deep learning framework
- **Transformers** (≥4.30.0) - Hugging Face transformers library
- **Streamlit** (≥1.25.0) - Web application framework
- **Datasets** (≥2.12.0) - Dataset handling

### NLP & Evaluation
- **NLTK** (≥3.8.1) - Natural language processing
- **sacrebleu** (≥2.3.1) - BLEU score computation
- **rouge-score** (≥0.1.2) - ROUGE metrics
- **textstat** (≥0.7.3) - Text statistics

### Data Processing
- **Pandas** (≥2.0.0) - Data manipulation
- **NumPy** (≥1.24.0) - Numerical computing
- **scikit-learn** (≥1.3.0) - Machine learning utilities

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Here are some ways you can contribute:

- 🐛 Report bugs
- 💡 Suggest new features
- 📝 Improve documentation
- 🔧 Submit code improvements
- 🧪 Add tests

### Development Setup

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **RACE Dataset**: Reading Comprehension dataset from English Examinations
- **Hugging Face**: For the Transformers library and model hub
- **T5 Model**: Google's Text-To-Text Transfer Transformer
- **Streamlit**: For the amazing web framework

---

## 📧 Contact

For questions, suggestions, or collaborations, please open an issue on GitHub.

---

<div align="center">

**⭐ If you find this project useful, please consider giving it a star! ⭐**

Made with ❤️ using PyTorch and Transformers

</div>

