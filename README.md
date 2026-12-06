# Emoji-Fused Airline Sentiment Analysis with MLflow Tracking

**Course:** MAI608 / AIC530 — Advanced Programming for Artificial Intelligence  
**Institution:** COMSATS University Islamabad (Department of Computer Science)  
**Paper Implemented:** *Sentiment analysis of emoji fused reviews using machine learning and Bert* — Amit Khan, Dipankar Majumdar, & Bikromadittya Mondal (*Scientific Reports*, 2025, 15:7538)

---

## Project Overview

Most traditional sentiment analysis pipelines strip emojis and emoticons out during text cleaning, throwing away rich emotional cues. This repository reproduces and evaluates the methodology proposed by **Khan et al. (2025)** on the **Twitter US Airline Sentiment** dataset (14,640 tweets across `negative`, `neutral`, and `positive` classes), while integrating **MLflow** for systematic experiment tracking, ablation comparison, and model registration.

### Experimental Variants Implemented
1. **Variant I (Baseline — No Emojis, No Augmentation):** Strips all emojis/emoticons as noise and trains on the original imbalanced dataset.
2. **Variant II (In-Built Emoji Dictionary + SMOTE):** Converts emojis/emoticons into descriptive tag words (e.g., `❤️ -> red_heart`, `🙂 -> smiling_face`, `👍 -> thumps_up`) and balances classes with SMOTE.
3. **Variant III (Customized `EMOJIXT` Sentiment Dictionary + SMOTE):** Maps emojis/emoticons directly to contextual sentiment words (e.g., `❤️ -> love`, `🙂 -> happiness`, `👍 -> like`, `👏 -> great`) using a 250-entry sentiment lexicon, followed by SMOTE balancing.

### Models & Feature Representations
- **Traditional ML (80:20 split):** SVM (`LinearSVC`), Multinomial Logistic Regression (`LR`), Random Forest (`RF`), and Multinomial Naive Bayes (`MNB`) evaluated with both **TF-IDF** and **300-dim Word2Vec** features.
- **Deep Learning (80:10:10 split):** Fine-tuned **BERT-base (`bert-base-uncased`)** (`max_len=80`, `batch_size=16`, `epochs=10`, `lr=3e-5`, `Adam` optimizer).
- **SMOTE Ablation:** Compares leak-free **train-only SMOTE** against **pre-split dataset balancing** to rigorously examine how data augmentation placement affects reported metrics.

---

## Repository Structure

```text
PAI-ASSIGNMENT-2/
├── README.md
├── requirements.txt
├── data/
│   └── Tweets.csv                                    # Twitter US Airline Sentiment dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py                                # Automatic dataset loader for Tweets.csv
│   ├── emoji_dictionaries.py                         # Variant I/II/III handlers + 250-emoji EMOJIXT lexicon
│   ├── preprocessing.py                              # NLTK tokenization, stopwords, lemmatization, stemming
│   ├── features.py                                   # TF-IDF, 300-d Word2Vec, and SMOTE utilities
│   ├── models.py                                     # SVM, LR, RF, MNB, and BERT-base training/eval
│   └── mlflow_pipeline.py                            # End-to-end MLflow tracking & Model Registry script
├── notebooks/
│   └── Emoji_Fused_Sentiment_Analysis_MLflow.ipynb   # Full walkthrough, plots & comparative analysis
└── artifacts/                                        # Generated plots, metrics CSV, and MLflow screenshot
```

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Full Experiment Pipeline with MLflow
```bash
python -m src.mlflow_pipeline
```
*(To run Traditional ML + ablations only on CPU before fine-tuning BERT, pass `--skip-bert`, or customize `--bert-epochs`.)*

### 3. Launch MLflow UI (Experiment Tracking & Model Registry)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open `http://127.0.0.1:5000` in your browser to inspect:
- Run comparisons across Variants I, II, and III
- Hyperparameters, per-class metrics, and BERT epoch curves
- Logged confusion matrices and trained model artifacts
- **Model Registry** (`Airline_Emoji_Sentiment_Best_Model` with `@champion` alias)

### 4. Open the Jupyter Notebook
```bash
jupyter notebook notebooks/Emoji_Fused_Sentiment_Analysis_MLflow.ipynb
```
