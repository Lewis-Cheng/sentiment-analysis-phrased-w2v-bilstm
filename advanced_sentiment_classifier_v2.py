# import os
# import sys
# import random
# import argparse
# import warnings
# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torch.utils.data import Dataset, DataLoader
# from gensim.models import Word2Vec
# from sklearn.model_selection import StratifiedKFold, train_test_split
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
# from tqdm import tqdm
# from collections import Counter
# import json
# from datetime import datetime

# warnings.filterwarnings('ignore')

# # Set seeds for reproducibility
# def set_seed(seed=42):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False

# set_seed(42)

# # ============================================================================
# # Advanced Configuration
# # ============================================================================

# class AdvancedConfig:
#     """Configuration for advanced model"""
#     def __init__(self):
#         self.data_path = './'
#         self.sen_len = 60  # Optimized sequence length
#         self.embedding_dim = 300  # Standard embedding dimension
#         self.hidden_dim = 512  # Larger hidden dimension
#         self.num_layers = 3  # Deeper network
#         self.num_heads = 8  # Multi-head attention
#         self.dropout = 0.3
#         self.batch_size = 64
#         self.accumulation_steps = 2  # Effective batch size = 128
#         self.num_epochs = 50
#         self.lr = 0.001
#         self.weight_decay = 1e-5
#         self.fix_embedding = False  # Allow embedding fine-tuning
#         self.bidirectional = True
#         self.use_attention = True
#         self.use_layer_norm = True
#         self.gradient_clip = 1.0
#         self.early_stopping_patience = 10
#         self.label_smoothing = 0.1
#         self.use_focal_loss = True
#         self.focal_alpha = 0.25
#         self.focal_gamma = 2.0
#         self.pseudo_label_confidence = 0.95
#         self.pseudo_label_rounds = 3
#         self.min_word_freq = 2
#         self.use_augmentation = True
#         self.aug_probability = 0.2
#         self.warmup_epochs = 5
#         self.use_cross_validation = True
#         self.n_folds = 5
        
#         # Multi-GPU settings
#         self.gpu_ids = [0]  # Default to single GPU
#         self.distributed = False
        
#         # Device setup
#         if torch.cuda.is_available():
#             self.device = torch.device(f"cuda:{self.gpu_ids[0]}")
#         else:
#             self.device = torch.device("cpu")
            
#     def update_from_trial(self, trial):
#         """Update config from Optuna trial"""
#         self.hidden_dim = trial.suggest_categorical('hidden_dim', [256, 384, 512, 640])
#         self.num_layers = trial.suggest_int('num_layers', 2, 4)
#         self.num_heads = trial.suggest_categorical('num_heads', [4, 6, 8])
#         self.dropout = trial.suggest_float('dropout', 0.2, 0.4)
#         self.lr = trial.suggest_float('lr', 5e-4, 2e-3, log=True)
#         self.weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-4, log=True)
#         self.batch_size = trial.suggest_categorical('batch_size', [32, 64, 96])
#         self.label_smoothing = trial.suggest_float('label_smoothing', 0.05, 0.15)
#         self.gradient_clip = trial.suggest_float('gradient_clip', 0.5, 2.0)
#         self.warmup_epochs = trial.suggest_int('warmup_epochs', 3, 7)
#         self.focal_gamma = trial.suggest_float('focal_gamma', 1.5, 2.5)
#         self.sen_len = trial.suggest_categorical('sen_len', [50, 60, 70])
#         self.embedding_dim = trial.suggest_categorical('embedding_dim', [256, 300])
#         self.fix_embedding = trial.suggest_categorical('fix_embedding', [True, False])

# # ============================================================================
# # Data Augmentation
# # ============================================================================

# class TextAugmenter:
#     """Advanced text augmentation techniques"""
    
#     def __init__(self, probability=0.2):
#         self.probability = probability
    
#     def random_deletion(self, words, p=0.15):
#         """Randomly delete words with probability p"""
#         if len(words) == 1:
#             return words
        
#         new_words = []
#         for word in words:
#             if random.random() > p:
#                 new_words.append(word)
        
#         if len(new_words) == 0:
#             return [random.choice(words)]
#         return new_words
    
#     def random_swap(self, words, n=2):
#         """Randomly swap n pairs of words"""
#         new_words = words.copy()
#         for _ in range(n):
#             if len(new_words) < 2:
#                 break
#             idx1, idx2 = random.sample(range(len(new_words)), 2)
#             new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
#         return new_words
    
#     def random_insertion(self, words, n=1):
#         """Randomly insert synonyms"""
#         new_words = words.copy()
#         for _ in range(n):
#             if len(new_words) == 0:
#                 break
#             random_word = random.choice(words)
#             random_idx = random.randint(0, len(new_words))
#             new_words.insert(random_idx, random_word)
#         return new_words
    
#     def augment(self, words):
#         """Apply random augmentation"""
#         if random.random() > self.probability:
#             return words
        
#         aug_type = random.choice(['delete', 'swap', 'insert', 'none'])
        
#         if aug_type == 'delete':
#             return self.random_deletion(words)
#         elif aug_type == 'swap':
#             return self.random_swap(words)
#         elif aug_type == 'insert':
#             return self.random_insertion(words)
#         else:
#             return words

# # ============================================================================
# # Data Loading
# # ============================================================================

# def load_training_data_csv(path='train.csv'):
#     """Load training data from CSV format"""
#     print(f"Loading training data from {path}...")
#     df = pd.read_csv(path, header=None, names=['text', 'label'])
#     texts = df['text'].astype(str).tolist()
#     labels = df['label'].tolist()
#     x = [text.split() for text in texts]
#     print(f"  Loaded {len(x)} training samples")
#     print(f"  Label distribution: {Counter(labels)}")
#     return x, labels

# def load_unlabeled_data_csv(path='train_unlabel.csv'):
#     """Load unlabeled data"""
#     if not os.path.exists(path):
#         print(f"No unlabeled data found at {path}")
#         return []
#     print(f"Loading unlabeled data from {path}...")
#     df = pd.read_csv(path, header=None, names=['text'])
#     texts = df['text'].astype(str).tolist()
#     x = [text.split() for text in texts]
#     print(f"  Loaded {len(x)} unlabeled samples")
#     return x

# def load_testing_data_csv(path='test.csv'):
#     """Load testing data"""
#     print(f"Loading test data from {path}...")
#     df = pd.read_csv(path, header=None, names=['text'])
#     texts = df['text'].astype(str).tolist()
#     x = [text.split() for text in texts]
#     print(f"  Loaded {len(x)} test samples")
#     return x

# def evaluation(outputs, labels):
#     """Calculate accuracy"""
#     outputs = (outputs >= 0.5).float()
#     correct = torch.sum(torch.eq(outputs, labels)).item()
#     return correct

# # ============================================================================
# # Enhanced Word2Vec Training
# # ============================================================================

# def train_word2vec_advanced(sentences, config):
#     """Train advanced Word2Vec model"""
#     print("Training Word2Vec model...")
#     print(f"  Total sentences: {len(sentences)}")
#     print(f"  Embedding dimension: {config.embedding_dim}")
#     print(f"  Min word frequency: {config.min_word_freq}")
    
#     model = Word2Vec(
#         sentences,
#         vector_size=config.embedding_dim,
#         window=8,  # Larger context window
#         min_count=config.min_word_freq,
#         workers=8,
#         sg=1,  # Skip-gram
#         epochs=20,  # More epochs
#         negative=15,  # More negative samples
#         alpha=0.025,
#         min_alpha=0.0001
#     )
    
#     print(f"  Vocabulary size: {len(model.wv)}")
#     return model

# # ============================================================================
# # Advanced Preprocessing
# # ============================================================================

# class AdvancedPreprocess:
#     def __init__(self, sentences, sen_len, w2v_path=None, augmenter=None):
#         self.w2v_path = w2v_path
#         self.sentences = sentences
#         self.sen_len = sen_len
#         self.augmenter = augmenter
#         self.idx2word = []
#         self.word2idx = {}
#         self.embedding_matrix = []
        
#     def get_w2v_model(self):
#         """Load Word2Vec model"""
#         self.embedding = Word2Vec.load(self.w2v_path)
#         self.embedding_dim = self.embedding.vector_size
        
#     def add_embedding(self, word):
#         """Add special token"""
#         vector = torch.empty(1, self.embedding_dim)
#         torch.nn.init.uniform_(vector, -0.1, 0.1)
#         self.word2idx[word] = len(self.word2idx)
#         self.idx2word.append(word)
#         self.embedding_matrix = torch.cat([self.embedding_matrix, vector], 0)
        
#     def make_embedding(self, load=True):
#         """Create embedding matrix"""
#         print("Creating embedding matrix...")
#         if load:
#             self.get_w2v_model()
#         else:
#             raise NotImplementedError
            
#         for i, word in enumerate(self.embedding.wv.index_to_key):
#             self.word2idx[word] = len(self.word2idx)
#             self.idx2word.append(word)
#             self.embedding_matrix.append(self.embedding.wv[word])
            
#         self.embedding_matrix = torch.tensor(self.embedding_matrix)
#         self.add_embedding("<PAD>")
#         self.add_embedding("<UNK>")
#         print(f"  Total vocabulary size: {len(self.embedding_matrix)}")
#         return self.embedding_matrix
        
#     def pad_sequence(self, sentence):
#         """Pad or truncate"""
#         if len(sentence) > self.sen_len:
#             sentence = sentence[:self.sen_len]
#         else:
#             pad_len = self.sen_len - len(sentence)
#             sentence.extend([self.word2idx["<PAD>"]] * pad_len)
#         return sentence
        
#     def sentence_word2idx(self, apply_augmentation=False):
#         """Convert sentences to indices with optional augmentation"""
#         sentence_list = []
#         for sen in tqdm(self.sentences, desc="Converting sentences"):
#             # Apply augmentation if enabled
#             if apply_augmentation and self.augmenter:
#                 sen = self.augmenter.augment(sen)
            
#             sentence_idx = []
#             for word in sen:
#                 if word in self.word2idx:
#                     sentence_idx.append(self.word2idx[word])
#                 else:
#                     sentence_idx.append(self.word2idx["<UNK>"])
#             sentence_idx = self.pad_sequence(sentence_idx)
#             sentence_list.append(sentence_idx)
#         return torch.LongTensor(sentence_list)
        
#     def labels_to_tensor(self, y):
#         """Convert labels"""
#         y = [int(label) for label in y]
#         return torch.LongTensor(y)

# # ============================================================================
# # Dataset
# # ============================================================================

# class SentimentDataset(Dataset):
#     def __init__(self, X, y=None):
#         self.data = X
#         self.label = y
        
#     def __getitem__(self, idx):
#         if self.label is None:
#             return self.data[idx]
#         return self.data[idx], self.label[idx]
        
#     def __len__(self):
#         return len(self.data)

# # ============================================================================
# # Multi-Head Self-Attention with improvements
# # ============================================================================

# class MultiHeadAttention(nn.Module):
#     """Improved multi-head self-attention mechanism"""
#     def __init__(self, hidden_dim, num_heads, dropout=0.1):
#         super(MultiHeadAttention, self).__init__()
#         assert hidden_dim % num_heads == 0
        
#         self.hidden_dim = hidden_dim
#         self.num_heads = num_heads
#         self.head_dim = hidden_dim // num_heads
        
#         self.query = nn.Linear(hidden_dim, hidden_dim)
#         self.key = nn.Linear(hidden_dim, hidden_dim)
#         self.value = nn.Linear(hidden_dim, hidden_dim)
        
#         self.fc_out = nn.Linear(hidden_dim, hidden_dim)
#         self.dropout = nn.Dropout(dropout)
#         self.layer_norm = nn.LayerNorm(hidden_dim)
        
#     def forward(self, x, mask=None):
#         batch_size = x.shape[0]
#         residual = x
        
#         # Linear projections
#         Q = self.query(x)
#         K = self.key(x)
#         V = self.value(x)
        
#         # Reshape for multi-head
#         Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
#         K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
#         V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
#         # Attention scores
#         scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        
#         if mask is not None:
#             scores = scores.masked_fill(mask == 0, -1e9)
        
#         attention = torch.softmax(scores, dim=-1)
#         attention = self.dropout(attention)
        
#         # Apply attention to values
#         x = torch.matmul(attention, V)
        
#         # Reshape and project
#         x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_dim)
#         x = self.fc_out(x)
#         x = self.dropout(x)
        
#         # Residual connection and layer normalization
#         x = self.layer_norm(x + residual)
        
#         return x, attention

# # ============================================================================
# # Advanced LSTM Model with Residual Connections
# # ============================================================================

# class AdvancedLSTM(nn.Module):
#     def __init__(self, embedding, embedding_dim, hidden_dim, num_layers, num_heads,
#                  dropout=0.3, fix_embedding=False, bidirectional=True, 
#                  use_attention=True, use_layer_norm=True):
#         super(AdvancedLSTM, self).__init__()
        
#         # Embedding
#         self.embedding = nn.Embedding(embedding.size(0), embedding.size(1))
#         self.embedding.weight = nn.Parameter(embedding)
#         self.embedding.weight.requires_grad = not fix_embedding
        
#         self.embedding_dim = embedding.size(1)
#         self.hidden_dim = hidden_dim
#         self.num_layers = num_layers
#         self.bidirectional = bidirectional
#         self.use_attention = use_attention
#         self.use_layer_norm = use_layer_norm
        
#         # Embedding dropout
#         self.emb_dropout = nn.Dropout(dropout * 0.5)
        
#         # LSTM layers
#         self.lstm = nn.LSTM(
#             embedding_dim,
#             hidden_dim,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0,
#             bidirectional=bidirectional
#         )
        
#         lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
#         # Multi-head attention
#         if use_attention:
#             self.attention = MultiHeadAttention(lstm_output_dim, num_heads, dropout)
        
#         # Layer normalization
#         if use_layer_norm:
#             self.lstm_norm = nn.LayerNorm(lstm_output_dim)
        
#         # Advanced classifier with residual connections
#         self.fc1 = nn.Linear(lstm_output_dim * 2, hidden_dim)  # *2 for concat pooling
#         self.bn1 = nn.BatchNorm1d(hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
#         self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
#         self.fc3 = nn.Linear(hidden_dim // 2, 1)
        
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout * 0.7)
#         self.dropout3 = nn.Dropout(dropout * 0.5)
        
#         self.relu = nn.ReLU()
#         self.sigmoid = nn.Sigmoid()
        
#     def forward(self, inputs):
#         # Embedding with dropout
#         embedded = self.embedding(inputs)
#         embedded = self.emb_dropout(embedded)
        
#         # LSTM
#         lstm_out, _ = self.lstm(embedded)
        
#         if self.use_layer_norm:
#             lstm_out = self.lstm_norm(lstm_out)
        
#         # Attention
#         if self.use_attention:
#             attn_out, _ = self.attention(lstm_out)
#             # Use max and mean pooling
#             max_pool = torch.max(attn_out, dim=1)[0]
#             mean_pool = torch.mean(attn_out, dim=1)
#             context = torch.cat([max_pool, mean_pool], dim=1)
#         else:
#             max_pool = torch.max(lstm_out, dim=1)[0]
#             mean_pool = torch.mean(lstm_out, dim=1)
#             context = torch.cat([max_pool, mean_pool], dim=1)
        
#         # Deep classifier with batch normalization
#         x = self.dropout1(context)
#         x = self.fc1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
        
#         x = self.dropout2(x)
#         x = self.fc2(x)
#         x = self.bn2(x)
#         x = self.relu(x)
        
#         x = self.dropout3(x)
#         x = self.fc3(x)
#         x = self.sigmoid(x)
        
#         return x

# # ============================================================================
# # Focal Loss
# # ============================================================================

# class FocalLoss(nn.Module):
#     """Focal loss for handling class imbalance"""
#     def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
#         super(FocalLoss, self).__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction
        
#     def forward(self, inputs, targets):
#         BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
#         pt = torch.exp(-BCE_loss)
#         focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
#         if self.reduction == 'mean':
#             return focal_loss.mean()
#         elif self.reduction == 'sum':
#             return focal_loss.sum()
#         else:
#             return focal_loss

# # ============================================================================
# # Label Smoothing BCE Loss
# # ============================================================================

# class LabelSmoothingBCELoss(nn.Module):
#     """BCE with label smoothing"""
#     def __init__(self, smoothing=0.1):
#         super(LabelSmoothingBCELoss, self).__init__()
#         self.smoothing = smoothing
        
#     def forward(self, inputs, targets):
#         targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
#         return F.binary_cross_entropy(inputs, targets)

# # ============================================================================
# # Multi-GPU Support
# # ============================================================================

# def setup_multi_gpu(model, config):
#     """Setup multi-GPU training"""
#     if len(config.gpu_ids) > 1 and torch.cuda.is_available():
#         print(f"Using {len(config.gpu_ids)} GPUs: {config.gpu_ids}")
#         model = nn.DataParallel(model, device_ids=config.gpu_ids)
#     elif torch.cuda.is_available():
#         print(f"Using single GPU: {config.gpu_ids[0]}")
#     else:
#         print("Using CPU")
#     return model

# # ============================================================================
# # Advanced Training with Gradient Accumulation
# # ============================================================================

# def train_advanced_model(config, train_loader, val_loader, model, save_path='best_model.pt', fold=None):
#     """Advanced training with all optimizations"""
    
#     fold_str = f" (Fold {fold+1})" if fold is not None else ""
#     print(f"\n{'='*70}")
#     print(f"Training{fold_str} on device: {config.device}")
#     print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
#     print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
#     print(f"Effective batch size: {config.batch_size * config.accumulation_steps}")
#     print(f"{'='*70}\n")
    
#     # Setup multi-GPU
#     model = setup_multi_gpu(model, config)
#     model = model.to(config.device)
    
#     # Loss function
#     if config.use_focal_loss:
#         criterion = FocalLoss(alpha=config.focal_alpha, gamma=config.focal_gamma)
#     else:
#         criterion = LabelSmoothingBCELoss(smoothing=config.label_smoothing)
    
#     # Optimizer with weight decay
#     optimizer = optim.AdamW(
#         model.parameters(),
#         lr=config.lr,
#         weight_decay=config.weight_decay,
#         betas=(0.9, 0.999)
#     )
    
#     # Warmup + Cosine annealing scheduler
#     total_steps = len(train_loader) * config.num_epochs
#     warmup_steps = len(train_loader) * config.warmup_epochs
    
#     def lr_lambda(current_step):
#         if current_step < warmup_steps:
#             return float(current_step) / float(max(1, warmup_steps))
#         progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
#         return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
#     scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
#     best_acc = 0
#     patience_counter = 0
#     global_step = 0
#     train_history = []
    
#     for epoch in range(config.num_epochs):
#         # Training
#         model.train()
#         total_loss = 0
#         total_acc = 0
#         optimizer.zero_grad()
        
#         train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.num_epochs}{fold_str} [Train]')
#         for i, (inputs, labels) in enumerate(train_bar):
#             inputs = inputs.to(config.device, dtype=torch.long)
#             labels = labels.to(config.device, dtype=torch.float)
            
#             outputs = model(inputs).squeeze()
#             loss = criterion(outputs, labels)
#             loss = loss / config.accumulation_steps
#             loss.backward()
            
#             if (i + 1) % config.accumulation_steps == 0:
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
#                 optimizer.step()
#                 scheduler.step()
#                 optimizer.zero_grad()
#                 global_step += 1
            
#             correct = evaluation(outputs, labels)
#             acc = correct / len(labels)
#             total_acc += acc
#             total_loss += loss.item() * config.accumulation_steps
            
#             current_lr = scheduler.get_last_lr()[0]
#             train_bar.set_postfix({
#                 'loss': f'{loss.item() * config.accumulation_steps:.4f}',
#                 'acc': f'{acc*100:.2f}%',
#                 'lr': f'{current_lr:.6f}'
#             })
        
#         avg_train_loss = total_loss / len(train_loader)
#         avg_train_acc = total_acc / len(train_loader)
        
#         # Validation
#         model.eval()
#         total_val_loss = 0
#         total_val_acc = 0
#         all_preds = []
#         all_labels = []
        
#         with torch.no_grad():
#             val_bar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{config.num_epochs}{fold_str} [Valid]')
#             for inputs, labels in val_bar:
#                 inputs = inputs.to(config.device, dtype=torch.long)
#                 labels = labels.to(config.device, dtype=torch.float)
                
#                 outputs = model(inputs).squeeze()
#                 loss = criterion(outputs, labels)
                
#                 correct = evaluation(outputs, labels)
#                 acc = correct / len(labels)
#                 total_val_acc += acc
#                 total_val_loss += loss.item()
                
#                 # Store predictions for detailed metrics
#                 preds = (outputs >= 0.5).cpu().numpy()
#                 all_preds.extend(preds)
#                 all_labels.extend(labels.cpu().numpy())
                
#                 val_bar.set_postfix({
#                     'loss': f'{loss.item():.4f}',
#                     'acc': f'{acc*100:.2f}%'
#                 })
        
#         avg_val_loss = total_val_loss / len(val_loader)
#         avg_val_acc = total_val_acc / len(val_loader)
        
#         # Calculate additional metrics
#         precision, recall, f1, _ = precision_recall_fscore_support(
#             all_labels, all_preds, average='binary', zero_division=0
#         )
        
#         print(f"\nEpoch {epoch+1}{fold_str} Summary:")
#         print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc*100:.2f}%")
#         print(f"  Valid Loss: {avg_val_loss:.4f} | Valid Acc: {avg_val_acc*100:.2f}%")
#         print(f"  Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
#         print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        
#         # Track history
#         train_history.append({
#             'epoch': epoch + 1,
#             'train_loss': avg_train_loss,
#             'train_acc': avg_train_acc,
#             'val_loss': avg_val_loss,
#             'val_acc': avg_val_acc,
#             'precision': precision,
#             'recall': recall,
#             'f1': f1
#         })
        
#         # Model saving
#         if avg_val_acc > best_acc:
#             best_acc = avg_val_acc
#             # Get the actual model (unwrap DataParallel if needed)
#             model_to_save = model.module if isinstance(model, nn.DataParallel) else model
#             torch.save({
#                 'epoch': epoch,
#                 'model_state_dict': model_to_save.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'best_acc': best_acc,
#                 'config': config,
#                 'train_history': train_history
#             }, save_path)
#             print(f"  ✓ New best model saved! Accuracy: {best_acc*100:.2f}%")
#             patience_counter = 0
#         else:
#             patience_counter += 1
#             print(f"  No improvement ({patience_counter}/{config.early_stopping_patience})")
            
#         if patience_counter >= config.early_stopping_patience:
#             print(f"\nEarly stopping triggered after {epoch+1} epochs")
#             break
        
#         print(f"{'='*70}\n")
    
#     print(f"Training{fold_str} completed! Best validation accuracy: {best_acc*100:.2f}%")
#     return best_acc

# # ============================================================================
# # Cross-Validation Training
# # ============================================================================

# def train_with_cross_validation(config, train_x_tensor, train_y_tensor, preprocess):
#     """Train with K-fold cross-validation and ensemble"""
    
#     print(f"\n{'='*70}")
#     print(f"Starting {config.n_folds}-Fold Cross-Validation")
#     print(f"{'='*70}\n")
    
#     kfold = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=42)
#     fold_scores = []
#     fold_models = []
    
#     for fold, (train_idx, val_idx) in enumerate(kfold.split(train_x_tensor, train_y_tensor)):
#         print(f"\n{'='*70}")
#         print(f"Fold {fold + 1}/{config.n_folds}")
#         print(f"{'='*70}\n")
        
#         # Split data
#         X_train_fold = train_x_tensor[train_idx]
#         y_train_fold = train_y_tensor[train_idx]
#         X_val_fold = train_x_tensor[val_idx]
#         y_val_fold = train_y_tensor[val_idx]
        
#         # Create datasets
#         train_dataset = SentimentDataset(X_train_fold, y_train_fold)
#         val_dataset = SentimentDataset(X_val_fold, y_val_fold)
        
#         train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4, pin_memory=True)
#         val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
#         # Create model
#         embedding = preprocess.embedding_matrix
#         model = AdvancedLSTM(
#             embedding,
#             config.embedding_dim,
#             config.hidden_dim,
#             config.num_layers,
#             config.num_heads,
#             config.dropout,
#             config.fix_embedding,
#             config.bidirectional,
#             config.use_attention,
#             config.use_layer_norm
#         )
        
#         # Train
#         model_path = os.path.join(config.data_path, f'best_model_fold{fold}.pt')
#         fold_acc = train_advanced_model(config, train_loader, val_loader, model, model_path, fold)
        
#         fold_scores.append(fold_acc)
#         fold_models.append(model_path)
        
#         print(f"\nFold {fold + 1} completed with accuracy: {fold_acc*100:.2f}%")
    
#     mean_acc = np.mean(fold_scores)
#     std_acc = np.std(fold_scores)
    
#     print(f"\n{'='*70}")
#     print(f"Cross-Validation Results:")
#     print(f"{'='*70}")
#     for fold, score in enumerate(fold_scores):
#         print(f"  Fold {fold + 1}: {score*100:.2f}%")
#     print(f"\n  Mean Accuracy: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
#     print(f"  Best Fold: {max(fold_scores)*100:.2f}%")
#     print(f"{'='*70}\n")
    
#     return fold_models, fold_scores

# # ============================================================================
# # Ensemble Prediction
# # ============================================================================

# def ensemble_predict(config, test_loader, model_paths, preprocess):
#     """Ensemble prediction from multiple models"""
    
#     print("\nGenerating ensemble predictions...")
    
#     all_predictions = []
    
#     for i, model_path in enumerate(model_paths):
#         print(f"Loading model {i+1}/{len(model_paths)}...")
        
#         checkpoint = torch.load(model_path, map_location=config.device)
#         embedding = preprocess.embedding_matrix
        
#         model = AdvancedLSTM(
#             embedding,
#             config.embedding_dim,
#             config.hidden_dim,
#             config.num_layers,
#             config.num_heads,
#             config.dropout,
#             config.fix_embedding,
#             config.bidirectional,
#             config.use_attention,
#             config.use_layer_norm
#         )
#         model.load_state_dict(checkpoint['model_state_dict'])
#         model = setup_multi_gpu(model, config)
#         model = model.to(config.device)
#         model.eval()
        
#         predictions = []
#         with torch.no_grad():
#             for inputs in tqdm(test_loader, desc=f"Model {i+1} predictions"):
#                 inputs = inputs.to(config.device, dtype=torch.long)
#                 outputs = model(inputs).squeeze()
#                 predictions.extend(outputs.cpu().numpy())
        
#         all_predictions.append(predictions)
    
#     # Average predictions
#     ensemble_pred = np.mean(all_predictions, axis=0)
#     final_pred = (ensemble_pred >= 0.5).astype(int)
    
#     print(f"Ensemble complete! Used {len(model_paths)} models.")
    
#     return final_pred, ensemble_pred

# # ============================================================================
# # Optuna Hyperparameter Optimization
# # ============================================================================

# def objective_advanced(trial, config, train_x, train_y, w2v_path):
#     """Advanced Optuna objective with extensive search space"""
    
#     # Update config from trial
#     config.update_from_trial(trial)
    
#     # Preprocessing
#     augmenter = TextAugmenter(probability=config.aug_probability)
#     preprocess = AdvancedPreprocess(train_x, config.sen_len, w2v_path, augmenter)
#     embedding = preprocess.make_embedding(load=True)
#     train_x_tensor = preprocess.sentence_word2idx(apply_augmentation=config.use_augmentation)
#     train_y_tensor = preprocess.labels_to_tensor(train_y)
    
#     # Stratified split
#     X_train, X_val, y_train, y_val = train_test_split(
#         train_x_tensor, train_y_tensor, test_size=0.15, random_state=42, stratify=train_y_tensor
#     )
    
#     train_dataset = SentimentDataset(X_train, y_train)
#     val_dataset = SentimentDataset(X_val, y_val)
    
#     train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4)
#     val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    
#     # Model
#     model = AdvancedLSTM(
#         embedding,
#         config.embedding_dim,
#         config.hidden_dim,
#         config.num_layers,
#         config.num_heads,
#         config.dropout,
#         config.fix_embedding,
#         config.bidirectional,
#         config.use_attention,
#         config.use_layer_norm
#     )
    
#     # Train with fewer epochs for tuning
#     original_epochs = config.num_epochs
#     original_patience = config.early_stopping_patience
#     config.num_epochs = 20
#     config.early_stopping_patience = 5
    
#     best_acc = train_advanced_model(
#         config, train_loader, val_loader, model,
#         f'optuna_trial_{trial.number}.pt'
#     )
    
#     # Restore original values
#     config.num_epochs = original_epochs
#     config.early_stopping_patience = original_patience
    
#     # Clean up
#     if os.path.exists(f'optuna_trial_{trial.number}.pt'):
#         os.remove(f'optuna_trial_{trial.number}.pt')
    
#     return best_acc

# def run_optuna_tuning(args, config):
#     """Run Optuna hyperparameter optimization"""
#     try:
#         import optuna
#         from optuna.samplers import TPESampler
#         from optuna.pruners import MedianPruner
#     except ImportError:
#         print("Error: Optuna not installed. Install with: pip install optuna")
#         return None
    
#     print("="*70)
#     print("Starting Optuna Hyperparameter Tuning")
#     print(f"Target: {args.n_trials} trials")
#     print("="*70)
    
#     # Load data
#     print("\nLoading data...")
#     train_x, train_y = load_training_data_csv(os.path.join(config.data_path, 'train.csv'))
    
#     # Train Word2Vec
#     w2v_path = os.path.join(config.data_path, 'w2v_optimized.model')
#     if not os.path.exists(w2v_path):
#         print("\n[Word2Vec Training]")
#         all_sentences = train_x
#         w2v_model = train_word2vec_advanced(all_sentences, config)
#         w2v_model.save(w2v_path)
#         print(f"  Word2Vec model saved to {w2v_path}")
    
#     # Create study
#     sampler = TPESampler(seed=42, multivariate=True, n_startup_trials=10)
#     pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    
#     study = optuna.create_study(
#         direction='maximize',
#         study_name='advanced_sentiment_tuning',
#         sampler=sampler,
#         pruner=pruner
#     )
    
#     # Optimize
#     study.optimize(
#         lambda trial: objective_advanced(trial, config, train_x, train_y, w2v_path),
#         n_trials=args.n_trials,
#         show_progress_bar=True
#     )
    
#     print("\n" + "="*70)
#     print("Hyperparameter Tuning Results")
#     print("="*70)
#     print(f"Best trial: {study.best_trial.number}")
#     print(f"Best validation accuracy: {study.best_value*100:.2f}%")
#     print("\nBest hyperparameters:")
#     for key, value in study.best_params.items():
#         print(f"  {key}: {value}")
#     print("="*70)
    
#     # Save best parameters
#     with open('best_params.json', 'w') as f:
#         json.dump(study.best_params, f, indent=2)
#     print("\nBest parameters saved to best_params.json")
    
#     return study.best_params

# # ============================================================================
# # Main Execution
# # ============================================================================

# def main(args):
#     config = AdvancedConfig()
    
#     # Parse GPU IDs
#     if args.gpu_ids:
#         config.gpu_ids = [int(x) for x in args.gpu_ids.split(',')]
#         if torch.cuda.is_available():
#             config.device = torch.device(f"cuda:{config.gpu_ids[0]}")
    
#     # Load tuned parameters if available
#     if args.use_tuned_params and os.path.exists('best_params.json'):
#         print("Loading tuned hyperparameters from best_params.json...")
#         with open('best_params.json', 'r') as f:
#             best_params = json.load(f)
#             for key, value in best_params.items():
#                 if hasattr(config, key):
#                     setattr(config, key, value)
#                     print(f"  {key}: {value}")
    
#     # Override with command line args
#     if args.batch_size:
#         config.batch_size = args.batch_size
#     if args.lr:
#         config.lr = args.lr
#     if args.epochs:
#         config.num_epochs = args.epochs
#     if args.hidden_dim:
#         config.hidden_dim = args.hidden_dim
#     if args.sen_len:
#         config.sen_len = args.sen_len
    
#     print("\n" + "="*70)
#     print("Advanced LSTM Sentiment Classifier - Target: 90%+ Accuracy")
#     print("="*70)
#     print(f"Device: {config.device}")
#     print(f"GPUs: {config.gpu_ids}")
#     print(f"\nKey Hyperparameters:")
#     print(f"  • Sequence length: {config.sen_len}")
#     print(f"  • Embedding dimension: {config.embedding_dim}")
#     print(f"  • Hidden dimension: {config.hidden_dim}")
#     print(f"  • Number of layers: {config.num_layers}")
#     print(f"  • Number of attention heads: {config.num_heads}")
#     print(f"  • Dropout: {config.dropout}")
#     print(f"  • Batch size: {config.batch_size}")
#     print(f"  • Learning rate: {config.lr}")
#     print(f"  • Fix embedding: {config.fix_embedding}")
#     print(f"\nKey Features:")
#     print(f"  • Multi-head attention with residual connections")
#     print(f"  • Focal loss with label smoothing")
#     print(f"  • Gradient accumulation (effective batch: {config.batch_size * config.accumulation_steps})")
#     print(f"  • Warmup + Cosine annealing LR schedule")
#     print(f"  • Cross-validation: {config.n_folds} folds" if config.use_cross_validation else "  • Single train/val split")
#     print(f"  • Data augmentation: {'Enabled' if config.use_augmentation else 'Disabled'}")
#     print(f"  • Multi-GPU: {'Enabled' if len(config.gpu_ids) > 1 else 'Disabled'}")
#     print("="*70)
    
#     # Load data
#     print("\n[1/6] Loading data...")
#     train_x, train_y = load_training_data_csv(os.path.join(config.data_path, 'train.csv'))
#     test_x = load_testing_data_csv(os.path.join(config.data_path, 'test.csv'))
    
#     # Train Word2Vec
#     print("\n[2/6] Word2Vec Training...")
#     w2v_path = os.path.join(config.data_path, 'w2v_optimized.model')
#     if not os.path.exists(w2v_path):
#         all_sentences = train_x + test_x
#         w2v_model = train_word2vec_advanced(all_sentences, config)
#         w2v_model.save(w2v_path)
#         print(f"  Word2Vec model saved to {w2v_path}")
#     else:
#         print(f"  Loading existing Word2Vec model from {w2v_path}")
    
#     # Preprocessing
#     print("\n[3/6] Preprocessing data...")
#     augmenter = TextAugmenter(probability=config.aug_probability) if config.use_augmentation else None
#     preprocess = AdvancedPreprocess(train_x, config.sen_len, w2v_path, augmenter)
#     embedding = preprocess.make_embedding(load=True)
#     train_x_tensor = preprocess.sentence_word2idx(apply_augmentation=config.use_augmentation)
#     train_y_tensor = preprocess.labels_to_tensor(train_y)
    
#     # Save embedding and preprocessor
#     torch.save(embedding, os.path.join(config.data_path, 'embedding_optimized.pt'))
    
#     # Training
#     print("\n[4/6] Training models...")
    
#     if config.use_cross_validation:
#         fold_models, fold_scores = train_with_cross_validation(
#             config, train_x_tensor, train_y_tensor, preprocess
#         )
#     else:
#         # Single train/val split
#         X_train, X_val, y_train, y_val = train_test_split(
#             train_x_tensor, train_y_tensor, test_size=0.15, random_state=42, stratify=train_y_tensor
#         )
        
#         train_dataset = SentimentDataset(X_train, y_train)
#         val_dataset = SentimentDataset(X_val, y_val)
        
#         train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4, pin_memory=True)
#         val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
#         model = AdvancedLSTM(
#             embedding,
#             config.embedding_dim,
#             config.hidden_dim,
#             config.num_layers,
#             config.num_heads,
#             config.dropout,
#             config.fix_embedding,
#             config.bidirectional,
#             config.use_attention,
#             config.use_layer_norm
#         )
        
#         model_path = os.path.join(config.data_path, 'best_model_single.pt')
#         best_acc = train_advanced_model(config, train_loader, val_loader, model, model_path)
#         fold_models = [model_path]
#         fold_scores = [best_acc]
    
#     # Test predictions
#     print("\n[5/6] Generating predictions on test set...")
#     preprocess_test = AdvancedPreprocess(test_x, config.sen_len, w2v_path)
#     preprocess_test.word2idx = preprocess.word2idx
#     preprocess_test.idx2word = preprocess.idx2word
#     preprocess_test.embedding_matrix = preprocess.embedding_matrix
#     test_x_tensor = preprocess_test.sentence_word2idx()
    
#     test_dataset = SentimentDataset(test_x_tensor)
#     test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
#     if config.use_cross_validation and len(fold_models) > 1:
#         predictions, pred_probs = ensemble_predict(config, test_loader, fold_models, preprocess)
#     else:
#         # Single model prediction
#         print("Loading best model for prediction...")
#         checkpoint = torch.load(fold_models[0], map_location=config.device)
        
#         model = AdvancedLSTM(
#             embedding,
#             config.embedding_dim,
#             config.hidden_dim,
#             config.num_layers,
#             config.num_heads,
#             config.dropout,
#             config.fix_embedding,
#             config.bidirectional,
#             config.use_attention,
#             config.use_layer_norm
#         )
#         model.load_state_dict(checkpoint['model_state_dict'])
#         model = setup_multi_gpu(model, config)
#         model = model.to(config.device)
#         model.eval()
        
#         predictions = []
#         pred_probs = []
#         with torch.no_grad():
#             for inputs in tqdm(test_loader, desc="Generating predictions"):
#                 inputs = inputs.to(config.device, dtype=torch.long)
#                 outputs = model(inputs).squeeze()
#                 pred_probs.extend(outputs.cpu().numpy())
#                 preds = (outputs >= 0.5).cpu().numpy().astype(int)
#                 predictions.extend(preds)
        
#         predictions = np.array(predictions)
#         pred_probs = np.array(pred_probs)
    
#     # Save results
#     print("\n[6/6] Saving results...")
    
#     # Save predictions
#     submission = pd.DataFrame({
#         'id': range(len(predictions)),
#         'label': predictions
#     })
#     output_path = os.path.join(config.data_path, 'predictions_optimized.csv')
#     submission.to_csv(output_path, index=False, header=False)
#     print(f"  Predictions saved to: {output_path}")
    
#     # Save prediction probabilities
#     prob_df = pd.DataFrame({
#         'id': range(len(pred_probs)),
#         'probability': pred_probs,
#         'label': predictions
#     })
#     prob_path = os.path.join(config.data_path, 'predictions_with_probs.csv')
#     prob_df.to_csv(prob_path, index=False)
#     print(f"  Predictions with probabilities saved to: {prob_path}")
    
#     # Save final report
#     report = {
#         'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
#         'config': {
#             'sen_len': config.sen_len,
#             'embedding_dim': config.embedding_dim,
#             'hidden_dim': config.hidden_dim,
#             'num_layers': config.num_layers,
#             'num_heads': config.num_heads,
#             'dropout': config.dropout,
#             'batch_size': config.batch_size,
#             'lr': config.lr,
#             'fix_embedding': config.fix_embedding,
#             'use_cross_validation': config.use_cross_validation,
#             'n_folds': config.n_folds if config.use_cross_validation else 1,
#             'gpu_ids': config.gpu_ids
#         },
#         'results': {
#             'fold_scores': [float(s) for s in fold_scores],
#             'mean_accuracy': float(np.mean(fold_scores)),
#             'std_accuracy': float(np.std(fold_scores)),
#             'best_fold_accuracy': float(max(fold_scores)),
#             'prediction_distribution': {
#                 'positive': int(np.sum(predictions == 1)),
#                 'negative': int(np.sum(predictions == 0))
#             }
#         }
#     }
    
#     report_path = os.path.join(config.data_path, 'training_report.json')
#     with open(report_path, 'w') as f:
#         json.dump(report, f, indent=2)
#     print(f"  Training report saved to: {report_path}")
    
#     # Print final summary
#     print("\n" + "="*70)
#     print("TRAINING COMPLETED SUCCESSFULLY!")
#     print("="*70)
#     print(f"Mean Validation Accuracy: {np.mean(fold_scores)*100:.2f}% ± {np.std(fold_scores)*100:.2f}%")
#     print(f"Best Fold Accuracy: {max(fold_scores)*100:.2f}%")
#     print(f"\nPrediction Distribution:")
#     print(f"  Positive: {np.sum(predictions == 1)} ({np.sum(predictions == 1)/len(predictions)*100:.1f}%)")
#     print(f"  Negative: {np.sum(predictions == 0)} ({np.sum(predictions == 0)/len(predictions)*100:.1f}%)")
#     print(f"\nOutput Files:")
#     print(f"  • {output_path}")
#     print(f"  • {prob_path}")
#     print(f"  • {report_path}")
    
#     if max(fold_scores) >= 0.90:
#         print(f"\n🎉 TARGET ACHIEVED! Validation accuracy >= 90%!")
#     else:
#         print(f"\n⚠️  Target not yet reached. Best accuracy: {max(fold_scores)*100:.2f}%")
#         print(f"   Consider running hyperparameter tuning with --mode tune")
    
#     print("="*70)

# # ============================================================================
# # Entry Point
# # ============================================================================

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='Advanced LSTM Sentiment Classifier - Target: 90%+ Accuracy')
#     parser.add_argument('--mode', type=str, default='train', choices=['train', 'tune'],
#                         help='Mode: train model or tune hyperparameters')
#     parser.add_argument('--batch_size', type=int, default=None,
#                         help='Batch size (default: 64)')
#     parser.add_argument('--lr', type=float, default=None,
#                         help='Learning rate (default: 0.001)')
#     parser.add_argument('--epochs', type=int, default=None,
#                         help='Number of epochs (default: 50)')
#     parser.add_argument('--hidden_dim', type=int, default=None,
#                         help='Hidden dimension (default: 512)')
#     parser.add_argument('--sen_len', type=int, default=None,
#                         help='Sequence length (default: 60)')
#     parser.add_argument('--gpu_ids', type=str, default='0',
#                         help='GPU IDs to use, comma-separated (e.g., "0,1,2")')
#     parser.add_argument('--use_tuned_params', action='store_true',
#                         help='Use previously tuned hyperparameters from best_params.json')
#     parser.add_argument('--n_trials', type=int, default=50,
#                         help='Number of trials for Optuna tuning (default: 50)')
    
#     args = parser.parse_args()
    
#     if args.mode == 'tune':
#         config = AdvancedConfig()
#         # Parse GPU IDs for tuning
#         if args.gpu_ids:
#             config.gpu_ids = [int(x) for x in args.gpu_ids.split(',')]
#             if torch.cuda.is_available():
#                 config.device = torch.device(f"cuda:{config.gpu_ids[0]}")
        
#         best_params = run_optuna_tuning(args, config)
#         if best_params:
#             print("\nYou can now train with optimized hyperparameters using:")
#             print("python advanced_sentiment_classifier_v2.py --mode train --use_tuned_params")
#     else:
#         main(args)
