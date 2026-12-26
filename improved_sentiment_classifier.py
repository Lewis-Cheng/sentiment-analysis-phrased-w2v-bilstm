"""
Improved Text Sentiment Classification with LSTM + Attention
Implements Phase 1-3 optimizations from suggestion file with auto-tuning capabilities
"""

import warnings
warnings.filterwarnings('ignore')

import os
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import argparse

# ============================================================================
# Configuration
# ============================================================================

class Config:
    """Configuration class for model hyperparameters"""
    def __init__(self):
        self.data_path = './'
        self.sen_len = 40  # Increased from 30
        self.embedding_dim = 250
        self.hidden_dim = 256
        self.num_layers = 2  # Bidirectional LSTM with 2 layers
        self.dropout = 0.4
        self.batch_size = 128
        self.num_epochs = 25  # Increased from 2
        self.lr = 0.001
        self.weight_decay = 1e-5
        self.fix_embedding = False  # Fine-tune embeddings
        self.bidirectional = True
        self.use_attention = True
        self.gradient_clip = 1.0
        self.early_stopping_patience = 5
        self.pseudo_label_confidence = 0.92
        self.pseudo_label_rounds = 3
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# Data Loading Functions
# ============================================================================

def load_training_data_csv(path='train.csv'):
    """Load training data from CSV format"""
    df = pd.read_csv(path, header=None, names=['text', 'label'])
    texts = df['text'].astype(str).tolist()
    labels = df['label'].tolist()
    # Tokenize
    x = [text.split() for text in texts]
    return x, labels

def load_unlabeled_data_csv(path='train_unlabel.csv'):
    """Load unlabeled training data from CSV"""
    df = pd.read_csv(path, header=None, names=['text'])
    texts = df['text'].astype(str).tolist()
    x = [text.split() for text in texts]
    return x

def load_testing_data_csv(path='test.csv'):
    """Load testing data from CSV"""
    df = pd.read_csv(path, header=None, names=['text'])
    texts = df['text'].astype(str).tolist()
    x = [text.split() for text in texts]
    return x

def evaluation(outputs, labels):
    """Calculate accuracy"""
    outputs = (outputs >= 0.5).float()
    correct = torch.sum(torch.eq(outputs, labels)).item()
    return correct

# ============================================================================
# Word2Vec Training
# ============================================================================

def train_word2vec(sentences, config):
    """Train Word2Vec model on all available text data"""
    print("Training Word2Vec model...")
    model = Word2Vec(
        sentences, 
        vector_size=config.embedding_dim, 
        window=5, 
        min_count=3,  # Reduced to capture more words
        workers=8,
        sg=1,  # Skip-gram
        epochs=10
    )
    return model

# ============================================================================
# Preprocessing
# ============================================================================

class Preprocess:
    def __init__(self, sentences, sen_len, w2v_path=None):
        self.w2v_path = w2v_path
        self.sentences = sentences
        self.sen_len = sen_len
        self.idx2word = []
        self.word2idx = {}
        self.embedding_matrix = []
        
    def get_w2v_model(self):
        """Load Word2Vec model"""
        self.embedding = Word2Vec.load(self.w2v_path)
        self.embedding_dim = self.embedding.vector_size
        
    def add_embedding(self, word):
        """Add special token to embedding"""
        vector = torch.empty(1, self.embedding_dim)
        torch.nn.init.uniform_(vector)
        self.word2idx[word] = len(self.word2idx)
        self.idx2word.append(word)
        self.embedding_matrix = torch.cat([self.embedding_matrix, vector], 0)
        
    def make_embedding(self, load=True):
        """Create embedding matrix from Word2Vec"""
        print("Creating embedding matrix...")
        if load:
            self.get_w2v_model()
        else:
            raise NotImplementedError
            
        for i, word in enumerate(self.embedding.wv.index_to_key):
            self.word2idx[word] = len(self.word2idx)
            self.idx2word.append(word)
            self.embedding_matrix.append(self.embedding.wv[word])
            
        self.embedding_matrix = torch.tensor(self.embedding_matrix)
        self.add_embedding("<PAD>")
        self.add_embedding("<UNK>")
        print(f"Total words in vocabulary: {len(self.embedding_matrix)}")
        return self.embedding_matrix
        
    def pad_sequence(self, sentence):
        """Pad or truncate sentence to fixed length"""
        if len(sentence) > self.sen_len:
            sentence = sentence[:self.sen_len]
        else:
            pad_len = self.sen_len - len(sentence)
            sentence.extend([self.word2idx["<PAD>"]] * pad_len)
        return sentence
        
    def sentence_word2idx(self):
        """Convert sentences to indices"""
        sentence_list = []
        for sen in tqdm(self.sentences, desc="Converting sentences"):
            sentence_idx = []
            for word in sen:
                if word in self.word2idx:
                    sentence_idx.append(self.word2idx[word])
                else:
                    sentence_idx.append(self.word2idx["<UNK>"])
            sentence_idx = self.pad_sequence(sentence_idx)
            sentence_list.append(sentence_idx)
        return torch.LongTensor(sentence_list)
        
    def labels_to_tensor(self, y):
        """Convert labels to tensor"""
        y = [int(label) for label in y]
        return torch.LongTensor(y)

# ============================================================================
# Dataset
# ============================================================================

class SentimentDataset(Dataset):
    def __init__(self, X, y=None):
        self.data = X
        self.label = y
        
    def __getitem__(self, idx):
        if self.label is None:
            return self.data[idx]
        return self.data[idx], self.label[idx]
        
    def __len__(self):
        return len(self.data)

# ============================================================================
# Attention Mechanism
# ============================================================================

class AttentionLayer(nn.Module):
    """Additive attention mechanism"""
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, lstm_output):
        # lstm_output shape: (batch, seq_len, hidden_dim)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        # attention_weights shape: (batch, seq_len, 1)
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        # context_vector shape: (batch, hidden_dim)
        return context_vector, attention_weights

# ============================================================================
# Improved LSTM Model with Attention
# ============================================================================

class ImprovedLSTM(nn.Module):
    def __init__(self, embedding, embedding_dim, hidden_dim, num_layers, 
                 dropout=0.5, fix_embedding=False, bidirectional=True, use_attention=True):
        super(ImprovedLSTM, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(embedding.size(0), embedding.size(1))
        self.embedding.weight = nn.Parameter(embedding)
        self.embedding.weight.requires_grad = not fix_embedding
        
        self.embedding_dim = embedding.size(1)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        
        # LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        if use_attention:
            self.attention = AttentionLayer(lstm_output_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, inputs):
        # Embedding
        embedded = self.embedding(inputs)
        
        # LSTM
        lstm_out, _ = self.lstm(embedded)
        
        # Attention or last hidden state
        if self.use_attention:
            context, _ = self.attention(lstm_out)
        else:
            context = lstm_out[:, -1, :]
        
        # Classification
        output = self.classifier(context)
        return output

# ============================================================================
# Training Function with Early Stopping
# ============================================================================

def train_model(config, train_loader, val_loader, model, save_path='best_model.pt'):
    """Train model with early stopping and learning rate scheduling"""
    
    print(f"\n{'='*60}")
    print(f"Training on device: {config.device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"{'='*60}\n")
    
    model = model.to(config.device)
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config.lr, 
        weight_decay=config.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )
    
    best_acc = 0
    patience_counter = 0
    
    for epoch in range(config.num_epochs):
        # Training
        model.train()
        total_loss = 0
        total_acc = 0
        
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.num_epochs} [Train]')
        for inputs, labels in train_bar:
            inputs = inputs.to(config.device, dtype=torch.long)
            labels = labels.to(config.device, dtype=torch.float)
            
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            
            optimizer.step()
            
            correct = evaluation(outputs, labels)
            acc = correct / len(labels)
            total_acc += acc
            total_loss += loss.item()
            
            train_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{acc*100:.2f}%'
            })
        
        avg_train_loss = total_loss / len(train_loader)
        avg_train_acc = total_acc / len(train_loader)
        
        # Validation
        model.eval()
        total_val_loss = 0
        total_val_acc = 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{config.num_epochs} [Valid]')
            for inputs, labels in val_bar:
                inputs = inputs.to(config.device, dtype=torch.long)
                labels = labels.to(config.device, dtype=torch.float)
                
                outputs = model(inputs).squeeze()
                loss = criterion(outputs, labels)
                
                correct = evaluation(outputs, labels)
                acc = correct / len(labels)
                total_val_acc += acc
                total_val_loss += loss.item()
                
                val_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{acc*100:.2f}%'
                })
        
        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_acc = total_val_acc / len(val_loader)
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc*100:.2f}%")
        print(f"  Valid Loss: {avg_val_loss:.4f} | Valid Acc: {avg_val_acc*100:.2f}%")
        
        # Learning rate scheduling
        scheduler.step(avg_val_acc)
        
        # Early stopping and model saving
        if avg_val_acc > best_acc:
            best_acc = avg_val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ New best model saved! Accuracy: {best_acc*100:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{config.early_stopping_patience})")
            
        if patience_counter >= config.early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
        
        print(f"{'='*60}\n")
    
    print(f"Training completed! Best validation accuracy: {best_acc*100:.2f}%")
    return best_acc

# ============================================================================
# Pseudo-labeling for Semi-supervised Learning
# ============================================================================

def pseudo_labeling(config, labeled_x, labeled_y, unlabeled_x, preprocess, model_path, round_num=1):
    """
    Implement pseudo-labeling:
    1. Train on labeled data
    2. Predict on unlabeled data
    3. Add high-confidence predictions to training set
    """
    print(f"\n{'='*60}")
    print(f"Pseudo-labeling Round {round_num}")
    print(f"{'='*60}\n")
    
    # Load best model
    embedding = preprocess.embedding_matrix
    model = ImprovedLSTM(
        embedding, 
        config.embedding_dim, 
        config.hidden_dim, 
        config.num_layers,
        config.dropout, 
        config.fix_embedding,
        config.bidirectional,
        config.use_attention
    )
    model.load_state_dict(torch.load(model_path))
    model = model.to(config.device)
    model.eval()
    
    # Predict on unlabeled data
    unlabeled_dataset = SentimentDataset(unlabeled_x)
    unlabeled_loader = DataLoader(
        unlabeled_dataset, 
        batch_size=config.batch_size, 
        shuffle=False
    )
    
    predictions = []
    confidences = []
    
    print("Generating pseudo-labels for unlabeled data...")
    with torch.no_grad():
        for inputs in tqdm(unlabeled_loader):
            inputs = inputs.to(config.device, dtype=torch.long)
            outputs = model(inputs).squeeze()
            predictions.extend(outputs.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # Select high-confidence samples
    high_conf_positive = predictions >= config.pseudo_label_confidence
    high_conf_negative = predictions <= (1 - config.pseudo_label_confidence)
    high_conf_mask = high_conf_positive | high_conf_negative
    
    # Get indices of high-confidence samples
    high_conf_indices = np.where(high_conf_mask)[0]
    pseudo_labels = (predictions[high_conf_indices] >= 0.5).astype(int)
    
    print(f"High-confidence samples: {len(high_conf_indices)} / {len(unlabeled_x)}")
    print(f"  Positive: {np.sum(pseudo_labels == 1)}")
    print(f"  Negative: {np.sum(pseudo_labels == 0)}")
    
    # Add pseudo-labeled data to training set
    if len(high_conf_indices) > 0:
        new_x = [unlabeled_x[i] for i in high_conf_indices]
        new_y = pseudo_labels.tolist()
        
        # Remove used samples from unlabeled set
        remaining_indices = np.delete(np.arange(len(unlabeled_x)), high_conf_indices)
        unlabeled_x = [unlabeled_x[i] for i in remaining_indices]
        
        return new_x, new_y, unlabeled_x
    
    return [], [], unlabeled_x

# ============================================================================
# Testing Function
# ============================================================================

def test_model(config, test_loader, model_path):
    """Generate predictions on test set"""
    embedding = torch.load(model_path.replace('.pt', '_embedding.pt'))
    
    model = ImprovedLSTM(
        embedding, 
        config.embedding_dim, 
        config.hidden_dim, 
        config.num_layers,
        config.dropout, 
        config.fix_embedding,
        config.bidirectional,
        config.use_attention
    )
    model.load_state_dict(torch.load(model_path))
    model = model.to(config.device)
    model.eval()
    
    predictions = []
    
    print("Generating test predictions...")
    with torch.no_grad():
        for inputs in tqdm(test_loader):
            inputs = inputs.to(config.device, dtype=torch.long)
            outputs = model(inputs).squeeze()
            preds = (outputs >= 0.5).int()
            predictions.extend(preds.cpu().tolist())
    
    return predictions

# ============================================================================
# Main Execution
# ============================================================================

def main(args):
    config = Config()
    
    # Override config with command line arguments if provided
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.lr = args.lr
    if args.epochs:
        config.num_epochs = args.epochs
    if args.hidden_dim:
        config.hidden_dim = args.hidden_dim
    
    print("="*60)
    print("Improved LSTM Sentiment Classifier")
    print("="*60)
    print(f"Device: {config.device}")
    print(f"Configuration:")
    for key, value in vars(config).items():
        if not key.startswith('_'):
            print(f"  {key}: {value}")
    print("="*60)
    
    # Load data
    print("\n[1/8] Loading data...")
    train_x, train_y = load_training_data_csv(os.path.join(config.data_path, 'train.csv'))
    unlabeled_x = load_unlabeled_data_csv(os.path.join(config.data_path, 'train_unlabel.csv'))
    test_x = load_testing_data_csv(os.path.join(config.data_path, 'test.csv'))
    
    print(f"  Labeled samples: {len(train_x)}")
    print(f"  Unlabeled samples: {len(unlabeled_x)}")
    print(f"  Test samples: {len(test_x)}")
    
    # Train Word2Vec
    w2v_path = os.path.join(config.data_path, 'w2v_improved.model')
    if not os.path.exists(w2v_path):
        print("\n[2/8] Training Word2Vec model...")
        all_sentences = train_x + unlabeled_x + test_x
        w2v_model = train_word2vec(all_sentences, config)
        w2v_model.save(w2v_path)
    else:
        print("\n[2/8] Word2Vec model already exists, skipping training...")
    
    # Preprocessing
    print("\n[3/8] Preprocessing data...")
    preprocess = Preprocess(train_x, config.sen_len, w2v_path)
    embedding = preprocess.make_embedding(load=True)
    train_x_tensor = preprocess.sentence_word2idx()
    train_y_tensor = preprocess.labels_to_tensor(train_y)
    
    # Save embedding for later use
    torch.save(embedding, os.path.join(config.data_path, 'best_model_embedding.pt'))
    
    # Split train/validation
    X_train, X_val, y_train, y_val = train_test_split(
        train_x_tensor, train_y_tensor, test_size=0.1, random_state=42, stratify=train_y_tensor
    )
    
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    
    # Create datasets
    train_dataset = SentimentDataset(X_train, y_train)
    val_dataset = SentimentDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Initial training
    print("\n[4/8] Initial model training...")
    model = ImprovedLSTM(
        embedding, 
        config.embedding_dim, 
        config.hidden_dim, 
        config.num_layers,
        config.dropout, 
        config.fix_embedding,
        config.bidirectional,
        config.use_attention
    )
    
    model_path = os.path.join(config.data_path, 'best_model.pt')
    best_acc = train_model(config, train_loader, val_loader, model, model_path)
    
    # Pseudo-labeling rounds
    if args.use_pseudo_labeling and len(unlabeled_x) > 0:
        print("\n[5/8] Semi-supervised learning with pseudo-labeling...")
        
        # Process unlabeled data
        preprocess_unlabeled = Preprocess(unlabeled_x, config.sen_len, w2v_path)
        preprocess_unlabeled.word2idx = preprocess.word2idx
        preprocess_unlabeled.idx2word = preprocess.idx2word
        preprocess_unlabeled.embedding_matrix = preprocess.embedding_matrix
        unlabeled_x_tensor = preprocess_unlabeled.sentence_word2idx()
        
        original_train_x = train_x.copy()
        original_train_y = train_y.copy()
        
        for round_num in range(1, config.pseudo_label_rounds + 1):
            # Generate pseudo-labels
            pseudo_x, pseudo_y, unlabeled_x_tensor = pseudo_labeling(
                config, train_x, train_y, unlabeled_x_tensor, 
                preprocess, model_path, round_num
            )
            
            if len(pseudo_x) == 0:
                print("No more high-confidence pseudo-labels available.")
                break
            
            # Convert pseudo-labeled data to tensors
            preprocess_pseudo = Preprocess(pseudo_x, config.sen_len, w2v_path)
            preprocess_pseudo.word2idx = preprocess.word2idx
            preprocess_pseudo.idx2word = preprocess.idx2word
            preprocess_pseudo.embedding_matrix = preprocess.embedding_matrix
            pseudo_x_tensor = preprocess_pseudo.sentence_word2idx()
            pseudo_y_tensor = preprocess_pseudo.labels_to_tensor(pseudo_y)
            
            # Combine with original training data
            combined_x = torch.cat([train_x_tensor, pseudo_x_tensor], dim=0)
            combined_y = torch.cat([train_y_tensor, pseudo_y_tensor], dim=0)
            
            # Create new datasets
            train_dataset = SentimentDataset(combined_x, combined_y)
            train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
            
            # Retrain model
            model = ImprovedLSTM(
                embedding, 
                config.embedding_dim, 
                config.hidden_dim, 
                config.num_layers,
                config.dropout, 
                config.fix_embedding,
                config.bidirectional,
                config.use_attention
            )
            
            round_acc = train_model(config, train_loader, val_loader, model, model_path)
            
            if round_acc <= best_acc:
                print(f"No improvement in round {round_num}. Stopping pseudo-labeling.")
                break
            
            best_acc = round_acc
    else:
        print("\n[5/8] Skipping pseudo-labeling...")
    
    # Test predictions
    print("\n[6/8] Generating test predictions...")
    preprocess_test = Preprocess(test_x, config.sen_len, w2v_path)
    preprocess_test.word2idx = preprocess.word2idx
    preprocess_test.idx2word = preprocess.idx2word
    preprocess_test.embedding_matrix = preprocess.embedding_matrix
    test_x_tensor = preprocess_test.sentence_word2idx()
    
    test_dataset = SentimentDataset(test_x_tensor)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    predictions = test_model(config, test_loader, model_path)
    
    # Save predictions
    print("\n[7/8] Saving predictions to CSV...")
    submission = pd.DataFrame({
        'id': range(len(predictions)),
        'label': predictions
    })
    submission.to_csv(os.path.join(config.data_path, 'improved_predictions.csv'), index=False)
    print(f"  Saved to: improved_predictions.csv")
    
    print("\n[8/8] Training completed successfully!")
    print(f"  Best validation accuracy: {best_acc*100:.2f}%")
    print("="*60)

# ============================================================================
# Hyperparameter Tuning with Optuna (Optional)
# ============================================================================

def objective(trial, config, train_x, train_y, w2v_path):
    """Optuna objective function for hyperparameter tuning"""
    
    # Suggest hyperparameters
    config.hidden_dim = trial.suggest_int('hidden_dim', 128, 512, step=64)
    config.num_layers = trial.suggest_int('num_layers', 1, 3)
    config.dropout = trial.suggest_float('dropout', 0.2, 0.5)
    config.lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    config.batch_size = trial.suggest_categorical('batch_size', [64, 128, 256])
    
    # Preprocessing
    preprocess = Preprocess(train_x, config.sen_len, w2v_path)
    embedding = preprocess.make_embedding(load=True)
    train_x_tensor = preprocess.sentence_word2idx()
    train_y_tensor = preprocess.labels_to_tensor(train_y)
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        train_x_tensor, train_y_tensor, test_size=0.1, random_state=42, stratify=train_y_tensor
    )
    
    # Datasets
    train_dataset = SentimentDataset(X_train, y_train)
    val_dataset = SentimentDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Model
    model = ImprovedLSTM(
        embedding, 
        config.embedding_dim, 
        config.hidden_dim, 
        config.num_layers,
        config.dropout, 
        config.fix_embedding,
        config.bidirectional,
        config.use_attention
    )
    
    # Train with fewer epochs for tuning
    config.num_epochs = 10
    config.early_stopping_patience = 3
    
    best_acc = train_model(
        config, train_loader, val_loader, model, 
        f'optuna_trial_{trial.number}.pt'
    )
    
    return best_acc

def run_hyperparameter_tuning(args):
    """Run Optuna hyperparameter optimization"""
    try:
        import optuna
    except ImportError:
        print("Optuna not installed. Install with: pip install optuna")
        return
    
    config = Config()
    
    print("Loading data for hyperparameter tuning...")
    train_x, train_y = load_training_data_csv(os.path.join(config.data_path, 'train.csv'))
    unlabeled_x = load_unlabeled_data_csv(os.path.join(config.data_path, 'train_unlabel.csv'))
    test_x = load_testing_data_csv(os.path.join(config.data_path, 'test.csv'))
    
    # Train Word2Vec if needed
    w2v_path = os.path.join(config.data_path, 'w2v_improved.model')
    if not os.path.exists(w2v_path):
        print("Training Word2Vec model...")
        all_sentences = train_x + unlabeled_x + test_x
        w2v_model = train_word2vec(all_sentences, config)
        w2v_model.save(w2v_path)
    
    # Create study
    study = optuna.create_study(direction='maximize', study_name='sentiment_lstm_tuning')
    
    # Optimize
    study.optimize(
        lambda trial: objective(trial, config, train_x, train_y, w2v_path),
        n_trials=args.n_trials,
        timeout=args.timeout
    )
    
    print("\n" + "="*60)
    print("Hyperparameter Tuning Results")
    print("="*60)
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best validation accuracy: {study.best_value*100:.2f}%")
    print("Best hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print("="*60)

# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Improved LSTM Sentiment Classifier')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'tune'],
                        help='Mode: train model or tune hyperparameters')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--hidden_dim', type=int, default=None,
                        help='Hidden dimension size')
    parser.add_argument('--use_pseudo_labeling', action='store_true',
                        help='Enable pseudo-labeling for semi-supervised learning')
    parser.add_argument('--n_trials', type=int, default=20,
                        help='Number of trials for hyperparameter tuning')
    parser.add_argument('--timeout', type=int, default=None,
                        help='Timeout in seconds for hyperparameter tuning')
    
    args = parser.parse_args()
    
    if args.mode == 'tune':
        run_hyperparameter_tuning(args)
    else:
        main(args)
