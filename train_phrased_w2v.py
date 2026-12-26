import os
import re
from typing import List

import pandas as pd
import wandb
from gensim.models import Phrases, Word2Vec
from gensim.models.phrases import Phraser
from tqdm import tqdm

# Initialize wandb
wandb.init(project="word2vec-sentiment-analysis", config={
    "vector_size": 250,
    "window": 5,
    "min_count": 3,
    "workers": 1,
    "epochs": 40,
})

def _clean_text(text: str) -> str:
    """Basic normalization to improve phrase detection and vocab quality."""
    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"@[\w_]+|#", " ", text)  # remove mentions/hashtags
    text = re.sub(r"&amp;|&lt;|&gt;|<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)  # keep alnum and apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> List[str]:
    return _clean_text(text).split()


def load_data(data_path: str) -> List[List[str]]:
    """Load labeled, unlabeled, and test data as list of token lists.

    Expects CSVs with:
      - train.csv: [text, label]
      - train_unlabel.csv: [text]
      - test.csv: [text]
    """
    sentences: List[List[str]] = []

    # Load labeled train
    train_path = os.path.join(data_path, 'train.csv')
    if os.path.exists(train_path):
        train_df = pd.read_csv(train_path, header=None, names=["text", "label"], usecols=[0, 1])
        sentences += [_tokenize(t) for t in train_df["text"].astype(str).tolist()]

    # Load unlabeled (optional)
    unlabel_path = os.path.join(data_path, 'train_unlabel.csv')
    if os.path.exists(unlabel_path):
        unlabel_df = pd.read_csv(unlabel_path, header=None, names=["text"], usecols=[0])
        sentences += [_tokenize(t) for t in unlabel_df["text"].astype(str).tolist()]

    # Load test
    test_path = os.path.join(data_path, 'test.csv')
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path, header=None, names=["text"], usecols=[0])
        sentences += [_tokenize(t) for t in test_df["text"].astype(str).tolist()]

    # Filter out any empty tokens
    sentences = [s for s in sentences if len(s) > 0]
    return sentences

def main():
    data_path = "."
    sentences = load_data(data_path)

    if not sentences:
        raise RuntimeError("No sentences loaded. Please check train.csv, train_unlabel.csv, and test.csv formats.")

    # Train phrases (bigrams)
    print("Training phrases (bigrams/trigrams)...")
    bigram = Phrases(sentences, min_count=max(2, wandb.config.min_count), threshold=10.0)
    bigram_phraser = Phraser(bigram)
    trigram = Phrases(bigram_phraser[sentences], min_count=max(2, wandb.config.min_count), threshold=10.0)
    trigram_phraser = Phraser(trigram)
    processed_sentences = [list(trigram_phraser[bigram_phraser[sent]]) for sent in sentences]

    # Word2Vec model setup (enable compute_loss for logging)
    print("Building Word2Vec vocabulary...")
    model = Word2Vec(
        vector_size=wandb.config.vector_size,
        window=wandb.config.window,
        min_count=wandb.config.min_count,
        workers=wandb.config.workers,
        sg=1,
        negative=10,
        compute_loss=True
    )
    model.build_vocab(processed_sentences)

    # Train loop (epoch-wise training over full corpus)
    prev_loss = 0.0
    # Optional env override for quick smoke tests without editing code
    epochs_env = os.getenv("W2V_EPOCHS")
    epochs = int(epochs_env) if epochs_env is not None else int(wandb.config.epochs)
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        model.train(processed_sentences, total_examples=len(processed_sentences), epochs=1)
        cum_loss = model.get_latest_training_loss()
        epoch_loss = cum_loss - prev_loss
        prev_loss = cum_loss
        wandb.log({"epoch": epoch + 1, "loss": epoch_loss})
        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

        # Save model and phrasers every epoch
        out_path = os.path.join(data_path, 'w2v_advanced.model')
        model.save(out_path)
        bigram_phraser.save(os.path.join(data_path, 'w2v_advanced.model.bigram.phr'))
        trigram_phraser.save(os.path.join(data_path, 'w2v_advanced.model.trigram.phr'))
    
    wandb.finish()
    print("Word2Vec training complete. Model and phrase models saved.")

if __name__ == '__main__':
    main()
