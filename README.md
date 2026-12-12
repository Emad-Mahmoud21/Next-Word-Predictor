# 🔮 Next Word Predictor (GRU)

A language model trained on *The Adventures of Sherlock Holmes* that predicts the next word(s) of a sentence, deployed with **Streamlit**.

## Features
- Top-k next-word suggestions with confidence
- Generate a full continuation of N words
- Temperature slider (stable ↔ creative)
- Warning for out-of-vocabulary words

## Pipeline
Clean Project-Gutenberg text → sentence tokenisation (NLTK) → n-gram sequences & padding → **Embedding + GRU** (Keras) → save model & tokenizer → Streamlit app.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech
Python · TensorFlow / Keras · NLTK · Streamlit

---
**Author:** Emad Mahmoud · [LinkedIn](https://www.linkedin.com/in/emad-mahmoud-09ab0a28a) · [GitHub](https://github.com/Emad-Mahmoud21)
