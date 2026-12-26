# Semi-Supervised Sentiment Analysis with Phrase-Aware Word2Vec & Bi-LSTM

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Bi--LSTM%20%2B%20Attention-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gensim](https://img.shields.io/badge/Gensim-Phrased%20Word2Vec-3776AB)](https://radimrehurek.com/gensim/)
[![Optuna](https://img.shields.io/badge/Optuna-50%20Trials-4F46E5)](https://optuna.org/)
[![W&B](https://img.shields.io/badge/Tracking-Weights%20%26%20Biases-FFBE00?logo=weightsandbiases&logoColor=black)](https://wandb.ai/)

An end-to-end **semi-supervised binary text sentiment classification** pipeline combining **domain-specific phrase-aware Word2Vec embeddings** trained on 100,001 labeled + unlabeled + test sentences with a **Self-Attention Bi-LSTM classifier**, **confidence-based pseudo-labeling**, **Optuna hyperparameter tuning**, and a **5-fold cross-validation ensemble**.

---

## Dataset & Task

| Split | Samples | Description |
|---|---:|---|
| `train.csv` | 25,000 | Labeled binary sentiment texts (`0` = positive, `1` = negative) |
| `train_unlabel.csv` | 50,001 | Unlabeled in-domain texts leveraged for Word2Vec pre-training & pseudo-labeling |
| `test.csv` | 25,000 | Unlabeled evaluation set |
| **Total (Word2Vec corpus)** | **100,001** | Combined sentences used to learn domain phrases & word embeddings |

*Note: Raw dataset CSVs (~33–67 MB each), trained checkpoints, and W&B logs are excluded from Git.*

---

## Pipeline Architecture (`ALL.sh`)

```text
  100,001 In-Domain Sentences (labeled + unlabeled + test)
                          │
                          ▼
        ┌───────────────────────────────────┐
        │ 1. train_phrased_w2v.py           │  Gensim Phrases + Word2Vec
        │    (W&B experiment tracking)      │  (captures multi-word sentiment)
        └─────────────────┬─────────────────┘
                          ▼
        ┌───────────────────────────────────┐
        │ 2. advanced_sentiment_classifier  │  Optuna search (50 trials) →
        │    .py (Self-Attention Bi-LSTM)   │  5-fold CV + pseudo-labeling
        └─────────────────┬─────────────────┘
                          ▼
        ┌───────────────────────────────────┐
        │ 3. predict_from_checkpoints.py    │  5-fold ensemble inference
        │    & check_final_results.py       │  + submission format validation
        └───────────────────────────────────┘
```

---

## Verified 5-Fold Cross-Validation Results

Results recorded from the completed 5-fold ensemble training pipeline:

| Fold | Validation Accuracy |
|:---:|---:|
| Fold 1 | 90.62% |
| Fold 2 | 91.06% |
| Fold 3 | 89.90% |
| Fold 4 | 90.42% |
| Fold 5 | **91.48%** |
| **Mean (5-Fold CV)** | **90.70%** |

- **Test Prediction Balance (n = 25,000):** 12,551 positive (50.2%) / 12,449 negative (49.8%) — closely aligned with a balanced sentiment distribution.

---

## Repository Structure

```text
sentiment-analysis-phrased-w2v-bilstm/
├── ALL.sh                                # End-to-end automated pipeline runner
├── train_phrased_w2v.py                  # Phrase-aware Word2Vec trainer (Gensim + W&B)
├── advanced_sentiment_classifier.py      # Attention Bi-LSTM, Optuna, pseudo-labeling & 5-fold CV
├── advanced_sentiment_classifier_v2.py   # Experimental v2 iteration
├── improved_sentiment_classifier.py      # Intermediate improved classifier
├── predict_from_checkpoints.py           # Ensemble prediction from saved fold weights
├── check_final_results.py                # Output CSV integrity & distribution checks
├── check_setup.py                        # CUDA / environment sanity checker
├── HW3 Baseline.ipynb                    # Original Word2Vec + LSTM baseline
├── pk-w2c_class.ipynb                    # Custom PK-Word2Vec classification notebook
├── Advanced_Sentiment_Classifier.ipynb   # Notebook version of advanced pipeline
├── HW3 DATA.pptx                         # Dataset overview & presentation slides
└── sample_submission.csv                 # Expected submission schema (id, label)
```

---

## How to Run

### 1. Environment Check
```bash
git clone https://github.com/Lewis-Cheng/sentiment-analysis-phrased-w2v-bilstm.git
cd sentiment-analysis-phrased-w2v-bilstm

pip install torch gensim numpy pandas scikit-learn optuna wandb tqdm
python check_setup.py
```

### 2. Run the Full Pipeline
Ensure `train.csv`, `train_unlabel.csv`, and `test.csv` are placed in the expected data directory, then run:
```bash
bash ALL.sh
```

Or run individual stages with custom GPU / tuning settings:
```bash
python train_phrased_w2v.py

python advanced_sentiment_classifier.py \
  --gpu_ids "0" \
  --use_pseudo_labeling \
  --use_cross_validation \
  --n_folds 5 \
  --mode tune \
  --n_trials 50 \
  --epochs 70

python predict_from_checkpoints.py
python check_final_results.py
```

---

## Author
Authored by [Lewis Cheng](https://github.com/Lewis-Cheng).
