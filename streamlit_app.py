import streamlit as st
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
import os
import nltk
import random
import re
import math
import gc

# Ensure nltk data is available
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger_eng')

@st.cache_resource
def load_model(model_path="models/t5-race-difficulty"):
    """Load the fine-tuned model and tokenizer"""
    if not os.path.exists(model_path):
        st.error(f"❌ Model not found at `{model_path}`")
        return None, None
    
    try:
        tokenizer = T5Tokenizer.from_pretrained(model_path)
        model = T5ForConditionalGeneration.from_pretrained(model_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        return model, tokenizer
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None

def clear_memory():
    """Force garbage collection and clear CUDA cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def chunk_text(text, max_tokens=300):
    """Split text into chunks of approximately max_tokens words, respecting sentence boundaries."""
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length > max_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
        
        current_chunk.append(sentence)
        current_length += sentence_length
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks

def get_distractors(text, answer, count=3):
    """Generate distractors (wrong answers) from the text."""
    # Tokenize and POS tag
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    
    # Extract nouns and proper nouns
    candidates = []
    for word, tag in tagged:
        if tag.startswith('NN') and len(word) > 3:
            clean_word = word.strip(".,!?\"'")
            # Avoid words that are part of the answer
            if clean_word.lower() not in answer.lower() and clean_word not in candidates:
                candidates.append(clean_word)
    
    # If we have enough candidates, pick random ones
    if len(candidates) >= count:
        return random.sample(candidates, count)
    
    # Fallback: If not enough nouns, try to get random phrases/words
    words = text.split()
    unique_words = list(set([w.strip(".,!?\"'") for w in words if len(w) > 4 and w.lower() not in answer.lower()]))
    
    if len(unique_words) >= count:
        return random.sample(unique_words, count)
        
    return ["Option A", "Option B", "Option C"][:count]

def generate_questions_batch(passage, difficulty, model, tokenizer, num_questions=3, max_length=128, temperature=0.9, top_k=50):
    """Generate multiple questions from a passage with specified difficulty using sampling"""
    device = next(model.parameters()).device
    
    input_text = f"Generate a {difficulty} question. Passage: {passage}"
    
    inputs = tokenizer(
        input_text,
        max_length=512,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    ).to(device)
    
    try:
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=max_length,
                do_sample=True,          # Enable sampling for diversity
                temperature=temperature, # Dynamic temperature
                top_k=top_k,             # Dynamic top_k
                top_p=0.95,              # Nucleus sampling
                num_return_sequences=num_questions, # Generate multiple sequences
                early_stopping=True,
                no_repeat_ngram_size=2
            )
        
        results = []
        for output in outputs:
            generated_text = tokenizer.decode(output, skip_special_tokens=True)
            
            # Parse question and answer
            question = generated_text
            answer = ""
            
            separators = ['<SEP>', '<sep>', 'SEP>', 'sep>']
            found = False
            for sep in separators:
                if sep in generated_text:
                    parts = generated_text.split(sep, 1)
                    if len(parts) == 2:
                        question = parts[0].strip()
                        answer = parts[1].strip()
                        found = True
                        break
            
            if not found:
                match = re.search(r'(.+?)\s*(?:<SEP>|SEP>)\s*(.+)', generated_text, re.IGNORECASE)
                if match:
                    question = match.group(1).strip()
                    answer = match.group(2).strip()
                    found = True
            
            if found and question and answer:
                results.append((question, answer))
                
        return results
    except RuntimeError as e:
        if "out of memory" in str(e):
            st.error("⚠️ GPU Out of Memory! Try reducing the Target Number of Questions or restarting the app.")
            clear_memory()
        else:
            st.error(f"⚠️ Generation Error: {str(e)}")
        return []

def main():
    st.set_page_config(page_title="Question Generator", page_icon="📝", layout="wide")
    
    st.title("📝 AI Question Generator")
    st.markdown("Generate questions from your text using a fine-tuned T5 model.")
    
    model, tokenizer = load_model()
    if not model:
        st.stop()
    
    with st.sidebar:
        st.header("Settings")
        
        # Question Type Selector
        q_type = st.radio("Question Type", ["Multiple Choice (MCQ)", "Open Ended"])
        
        difficulty = st.radio("Difficulty Level", ["EASY", "HARD"])
        
        # Set sampling parameters based on difficulty
        if difficulty == "EASY":
            # Lower temperature for more predictable/simpler outputs
            temperature = 0.5
            top_k = 30
            st.caption("Using lower randomness for simpler questions.")
        else:
            # Higher temperature for more diverse/complex outputs
            temperature = 1.0
            top_k = 80
            st.caption("Using higher randomness for more complex questions.")
        
        target_q_count = st.slider("Target Number of Questions", 3, 10, 6)
        
        st.divider()
        if st.button("Clear Memory"):
            clear_memory()
            st.toast("Memory cleared!")

    passage = st.text_area("Input Passage", height=300, placeholder="Paste your text here (at least a few sentences)...")
    
    if st.button("Generate Questions", type="primary"):
        if not passage.strip():
            st.warning("Please enter a passage.")
            return

        clear_memory() # Clear before starting
        
        with st.spinner("Analyzing passage and generating questions..."):
            # 1. Chunk the text
            chunks = chunk_text(passage)
            st.write(f"ℹ️ Processing {len(chunks)} text segments.")
            
            # Calculate how many questions to generate per chunk to meet target
            base_q_per_chunk = math.ceil(target_q_count / len(chunks))
            q_per_chunk = max(base_q_per_chunk, 3) 
            
            # 2. Generate for each chunk
            results = []
            seen_questions = set()
            progress_bar = st.progress(0)
            
            for i, chunk in enumerate(chunks):
                # Generate batch of questions for this chunk
                batch_results = generate_questions_batch(
                    chunk, difficulty, model, tokenizer, 
                    num_questions=q_per_chunk,
                    temperature=temperature,
                    top_k=top_k
                )
                
                for q, a in batch_results:
                    # Deduplication
                    q_clean = q.lower().strip()
                    if q_clean in seen_questions:
                        continue
                    
                    seen_questions.add(q_clean)
                    
                    item = {
                        "question": q,
                        "answer": a,
                        "chunk_id": i+1
                    }
                    
                    if q_type == "Multiple Choice (MCQ)":
                        # Generate Distractors
                        distractors = get_distractors(chunk, a)
                        options = distractors + [a]
                        random.shuffle(options)
                        item["options"] = options
                    
                    results.append(item)
                    
                    if len(results) >= target_q_count + 2: 
                        break
                
                progress_bar.progress((i + 1) / len(chunks))
                if len(results) >= target_q_count + 2:
                    break
            
            # 3. Display results
            st.divider()
            st.subheader(f"Generated Questions ({len(results)})")
            
            if not results:
                st.error("Could not generate valid questions. The model might be struggling with this text.")
            else:
                for i, res in enumerate(results):
                    st.markdown(f"### {i+1}. {res['question']}")
                    
                    if q_type == "Multiple Choice (MCQ)":
                        choice = st.radio(
                            f"Select answer for Q{i+1}:", 
                            res['options'], 
                            key=f"q_{i}", 
                            index=None
                        )
                        
                        with st.expander(f"Show Answer"):
                            st.success(f"**Correct Answer:** {res['answer']}")
                            if choice == res['answer']:
                                st.write("✅ Correct!")
                            elif choice:
                                st.write(f"❌ Incorrect. You selected: {choice}")
                    else:
                        # Open Ended
                        with st.expander("Show Answer"):
                            st.info(res['answer'])

if __name__ == "__main__":
    main()