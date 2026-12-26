import warnings
warnings.filterwarnings('ignore')
import os
import sys

# Set paths
path_prefix = './'
data_prefix = './'

# Create directories if not exist
os.makedirs('./models', exist_ok=True)
os.makedirs('./results', exist_ok=True)

import torch
import numpy as np
import pandas as pd
import torch.optim as optim
import torch.nn.functional as F
import random
from copy import deepcopy

# Disable cudnn auto-tuning for stability
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Set seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

set_seed(42)

def load_training_data(path='train.csv'):
    """Load training data from CSV"""
    if path.endswith('.csv'):
        df = pd.read_csv(path, header=None)
        
        # Check if we have labels (2 columns) or just text (1 column)
        if df.shape[1] == 2:
            # Format: text, label (no header)
            df.columns = ['text', 'label']
            x = df['text'].apply(lambda s: str(s).split()).tolist()
            y = df['label'].astype(int).tolist()
            return x, y
        else:
            # Only text column (unlabeled data)
            df.columns = ['text']
            x = df['text'].apply(lambda s: str(s).split()).tolist()
            return x
    else:
        # Original txt format
        if 'label' in path or 'Label' in path:
            with open(path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                lines = [line.strip('\n').split(' ') for line in lines]
            x = [line[2:] for line in lines]
            y = [line[0] for line in lines]
            return x, y
        else:
            with open(path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                x = [line.strip('\n').split(' ') for line in lines]
            return x

def load_testing_data(path='test.csv'):
    """Load testing data from CSV"""
    df = pd.read_csv(path, header=None)
    # Test CSV has only text column (no header, no id)
    df.columns = ['text']
    X = df['text'].apply(lambda s: str(s).split()).tolist()
    return X

def evaluation(outputs, labels):
    """Evaluate accuracy"""
    outputs = outputs.clone()
    outputs[outputs >= 0.5] = 1
    outputs[outputs < 0.5] = 0
    correct = torch.sum(torch.eq(outputs, labels)).item()
    return correct

import re
import string
from gensim.models import Word2Vec, KeyedVectors
from tqdm import tqdm

class PKWord2Vec:
    """Prior Knowledge Word2Vec trainer"""
    
    def __init__(self, vector_size=300, window=5, min_count=3, sg=1, 
                 negative=15, workers=8, epochs=10, pk_alpha=0.6, 
                 pk_topk=15, pk_reg_lr=0.05):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.negative = negative
        self.workers = workers
        self.epochs = epochs
        self.pk_alpha = pk_alpha
        self.pk_topk = pk_topk
        self.pk_reg_lr = pk_reg_lr
        
    def train(self, sentences, pretrained_path=None):
        """Train Word2Vec with optional prior knowledge"""
        print("Training Word2Vec model...")
        
        # Initial Word2Vec training
        model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            negative=self.negative,
            workers=self.workers,
            epochs=self.epochs
        )
        
        # Apply prior knowledge if pretrained embeddings are provided
        if pretrained_path and os.path.exists(pretrained_path):
            print("Loading pretrained embeddings for PK regularization...")
            try:
                teacher_kv = KeyedVectors.load_word2vec_format(pretrained_path, binary=True)
                print(f"Loaded pretrained vectors: {teacher_kv.vector_size}D")
                
                # Build PK neighbors
                pk_map = self._build_pk_neighbors(teacher_kv, model.wv.key_to_index.keys())
                
                # Apply PK regularization
                if pk_map:
                    print("Applying PK regularization...")
                    for epoch in range(3):
                        self._pk_regularize_step(model, pk_map)
                        print(f"PK regularization epoch {epoch+1}/3 completed")
            except Exception as e:
                print(f"Could not load pretrained embeddings: {e}")
                print("Continuing with standard Word2Vec...")
        
        print(f"Word2Vec training completed. Vocab size: {len(model.wv)}")
        return model
    
    def _build_pk_neighbors(self, teacher_kv, target_vocab):
        """Build prior knowledge neighborhood map"""
        pk_map = {}
        common = [w for w in target_vocab if w in teacher_kv]
        print(f"Common vocab: {len(common)}/{len(list(target_vocab))}")
        
        for w in tqdm(common[:min(len(common), 50000)], desc="Building PK map"):
            try:
                sims = teacher_kv.most_similar(w, topn=self.pk_topk*2)
                kept = [(u, s) for u, s in sims if u in target_vocab][:self.pk_topk]
                if kept:
                    pk_map[w] = kept
            except:
                continue
        
        print(f"PK map size: {len(pk_map)}")
        return pk_map
    
    def _pk_regularize_step(self, model, pk_map):
        """Apply one step of PK regularization"""
        wv = model.wv
        vocab = wv.key_to_index
        V = wv.vectors
        
        # Normalize vectors
        norms = np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
        V_norm = V / norms
        
        for w, neighbors in pk_map.items():
            if w not in vocab:
                continue
            
            wi = vocab[w]
            v_w = V_norm[wi]
            
            # Target direction from teacher neighbors
            y = np.zeros_like(v_w)
            total_weight = 0.0
            
            for u, sim in neighbors:
                if u not in vocab:
                    continue
                ui = vocab[u]
                v_u = V_norm[ui]
                weight = max(0.0, float(sim))
                y += weight * v_u
                total_weight += weight
            
            if total_weight > 0:
                y = y / total_weight
                update = y - v_w
                V[wi] += self.pk_reg_lr * self.pk_alpha * update
        
        # Renormalize
        wv.fill_norms(force=True)

# Training function
def train_pk_word2vec(sentences, save_path='./models/pk_w2v.model', 
                      pretrained_path=None):
    """Train and save PK-Word2Vec model"""
    trainer = PKWord2Vec(
        vector_size=300,
        window=5,
        min_count=3,
        sg=1,
        negative=15,
        workers=8,
        epochs=15,
        pk_alpha=0.6,
        pk_topk=15,
        pk_reg_lr=0.05
    )
    
    model = trainer.train(sentences, pretrained_path)
    
    print(f"Saving model to {save_path}")
    model.save(save_path)
    
    return model

from torch import nn
from gensim.models import Word2Vec

class Preprocess:
    """Enhanced preprocessing with augmentation support"""
    
    def __init__(self, sentences, sen_len, w2v_path="./w2v.model"):
        self.w2v_path = w2v_path
        self.sentences = sentences
        self.sen_len = sen_len
        self.idx2word = []
        self.word2idx = {}
        self.embedding_matrix = []
        
    def get_w2v_model(self):
        """Load word to vector model"""
        self.embedding = Word2Vec.load(self.w2v_path)
        self.embedding_dim = self.embedding.vector_size
        
    def add_embedding(self, word):
        """Add word into embedding"""
        vector = torch.empty(1, self.embedding_dim)
        torch.nn.init.uniform_(vector)
        self.word2idx[word] = len(self.word2idx)
        self.idx2word.append(word)
        self.embedding_matrix = torch.cat([self.embedding_matrix, vector], 0)
        
    def make_embedding(self, load=True):
        """Create embedding matrix"""
        print("Get embedding ...")
        if load:
            print("Loading word to vec model ...")
            self.get_w2v_model()
        else:
            raise NotImplementedError
        
        for i, word in enumerate(self.embedding.wv.key_to_index):
            print(f'Get words #{i+1}', end='\r')
            self.word2idx[word] = len(self.word2idx)
            self.idx2word.append(word)
            self.embedding_matrix.append(self.embedding.wv[word])
        print('')
        
        self.embedding_matrix = torch.tensor(self.embedding_matrix)
        self.add_embedding("<PAD>")
        self.add_embedding("<UNK>")
        print(f"Total words: {len(self.embedding_matrix)}")
        return self.embedding_matrix
    
    def pad_sequence(self, sentence):
        """Pad or truncate sentence to fixed length"""
        if len(sentence) > self.sen_len:
            sentence = sentence[:self.sen_len]
        else:
            pad_len = self.sen_len - len(sentence)
            for _ in range(pad_len):
                sentence.append(self.word2idx["<PAD>"])
        assert len(sentence) == self.sen_len
        return sentence
    
    def sentence_word2idx(self):
        """Convert sentences to word indices"""
        sentence_list = []
        for i, sen in enumerate(self.sentences):
            print(f'Sentence count #{i+1}', end='\r')
            sentence_idx = []
            for word in sen:
                if word in self.word2idx.keys():
                    sentence_idx.append(self.word2idx[word])
                else:
                    sentence_idx.append(self.word2idx["<UNK>"])
            sentence_idx = self.pad_sequence(sentence_idx)
            sentence_list.append(sentence_idx)
        print('')
        return torch.LongTensor(sentence_list)
    
    def labels_to_tensor(self, y):
        """Convert labels to tensors"""
        y = [int(label) for label in y]
        return torch.LongTensor(y)

class TextAugmentation:
    """Text augmentation for increasing data diversity"""
    
    def __init__(self, w2v_model=None):
        self.w2v_model = w2v_model
    
    def random_deletion(self, words, p=0.1):
        """Randomly delete words with probability p"""
        if len(words) == 1:
            return words
        
        new_words = []
        for word in words:
            if random.random() > p:
                new_words.append(word)
        
        if len(new_words) == 0:
            return [random.choice(words)]
        
        return new_words
    
    def random_swap(self, words, n=1):
        """Randomly swap n pairs of words"""
        new_words = words.copy()
        for _ in range(n):
            if len(new_words) < 2:
                break
            idx1, idx2 = random.sample(range(len(new_words)), 2)
            new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
        return new_words
    
    def synonym_replacement(self, words, n=2):
        """Replace n words with their synonyms from w2v"""
        if self.w2v_model is None:
            return words
        
        new_words = words.copy()
        random_word_list = list(set([w for w in words if w in self.w2v_model.wv]))
        random.shuffle(random_word_list)
        
        num_replaced = 0
        for random_word in random_word_list:
            try:
                synonyms = self.w2v_model.wv.most_similar(random_word, topn=5)
                synonym = random.choice([s[0] for s in synonyms])
                new_words = [synonym if word == random_word else word for word in new_words]
                num_replaced += 1
            except:
                continue
            
            if num_replaced >= n:
                break
        
        return new_words
    
    def augment(self, words, aug_type='all', n_aug=1):
        """Apply augmentation(s) to words"""
        augmented = []
        
        for _ in range(n_aug):
            if aug_type == 'all' or aug_type == 'del':
                augmented.append(self.random_deletion(words, p=0.1))
            
            if aug_type == 'all' or aug_type == 'swap':
                augmented.append(self.random_swap(words, n=max(1, len(words)//10)))
            
            if aug_type == 'all' or aug_type == 'syn':
                augmented.append(self.synonym_replacement(words, n=max(1, len(words)//10)))
        
        return augmented if augmented else [words]

import torch
from torch.utils import data

class TwitterDataset(data.Dataset):
    """
    Enhanced dataset with support for pseudo-labels and unlabeled data
    """
    def __init__(self, X, y=None, is_unlabeled=False):
        self.data = X
        self.label = y
        self.is_unlabeled = is_unlabeled
        
    def __getitem__(self, idx):
        if self.label is None:
            return self.data[idx]
        return self.data[idx], self.label[idx]
    
    def __len__(self):
        return len(self.data)
    
    def update_labels(self, new_labels):
        """Update labels (for pseudo-labeling)"""
        self.label = new_labels

import torch
from torch import nn
import math

class SelfAttention(nn.Module):
    """Self-attention mechanism"""
    
    def __init__(self, hidden_dim, num_heads=4):
        super(SelfAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, mask=None):
        """
        x: (batch, seq_len, hidden_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections
        Q = self.query(x)  # (batch, seq_len, hidden_dim)
        K = self.key(x)
        V = self.value(x)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        out = torch.matmul(attention, V)  # (batch, heads, seq_len, head_dim)
        
        # Reshape back
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        out = self.fc_out(out)
        
        return out, attention


class AdvancedLSTM(nn.Module):
    """Advanced LSTM with Self-Attention, Dropout, and Bidirectional support"""
    
    def __init__(self, embedding, embedding_dim, hidden_dim, num_layers, 
                 dropout=0.5, fix_embedding=True, use_attention=True, 
                 bidirectional=True, num_classes=1):
        super(AdvancedLSTM, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(embedding.size(0), embedding.size(1))
        self.embedding.weight = nn.Parameter(embedding)
        self.embedding.weight.requires_grad = False if fix_embedding else True
        
        self.embedding_dim = embedding.size(1)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_attention = use_attention
        self.bidirectional = bidirectional
        
        # Simpler Bi-LSTM without cuDNN for stability
        # Forward LSTM
        self.lstm_fwd = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # Backward LSTM
        self.lstm_bwd = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        if use_attention:
            self.attention = SelfAttention(lstm_output_dim, num_heads=4)
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(lstm_output_dim)
        
        # Classifier with multiple layers
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim, lstm_output_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(lstm_output_dim // 2),
            nn.Dropout(dropout * 0.5),
            nn.Linear(lstm_output_dim // 2, num_classes),
            nn.Sigmoid()
        )
        
    def forward(self, inputs):
        """
        inputs: (batch, seq_len)
        """
        # Embedding
        embedded = self.embedding(inputs)  # (batch, seq_len, embedding_dim)
        
        if self.bidirectional:
            # Forward LSTM
            lstm_fwd_out, _ = self.lstm_fwd(embedded)  # (batch, seq_len, hidden_dim)
            
            # Backward LSTM (reverse input)
            embedded_bwd = torch.flip(embedded, [1])
            lstm_bwd_out, _ = self.lstm_bwd(embedded_bwd)
            lstm_bwd_out = torch.flip(lstm_bwd_out, [1])
            
            # Concatenate forward and backward
            lstm_out = torch.cat([lstm_fwd_out, lstm_bwd_out], dim=2)  # (batch, seq_len, hidden_dim*2)
        else:
            lstm_out, _ = self.lstm_fwd(embedded)  # (batch, seq_len, hidden_dim)
        
        # Self-attention
        if self.use_attention:
            attn_out, _ = self.attention(lstm_out)
            # Residual connection
            lstm_out = lstm_out + attn_out
        
        # Use mean pooling instead of just last output
        pooled = torch.mean(lstm_out, dim=1)  # (batch, hidden_dim*2)
        
        # Batch normalization
        pooled = self.batch_norm(pooled)
        
        # Classification
        output = self.classifier(pooled)
        
        return output.squeeze(-1)

import torch
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
from copy import deepcopy

class MeanTeacher:
    """Mean Teacher for semi-supervised learning"""
    
    def __init__(self, student_model, ema_decay=0.999):
        self.student = student_model
        self.teacher = deepcopy(student_model)
        self.ema_decay = ema_decay
        
        # Freeze teacher model
        for param in self.teacher.parameters():
            param.requires_grad = False
    
    def update_teacher(self):
        """Update teacher model with exponential moving average of student"""
        alpha = self.ema_decay
        for teacher_param, student_param in zip(self.teacher.parameters(), 
                                                  self.student.parameters()):
            teacher_param.data.mul_(alpha).add_(student_param.data, alpha=1 - alpha)
    
    def get_teacher_predictions(self, inputs):
        """Get predictions from teacher model"""
        self.teacher.eval()
        with torch.no_grad():
            return self.teacher(inputs)


def consistency_loss(student_out, teacher_out, consistency_weight=1.0):
    """Consistency regularization loss (MSE between student and teacher)"""
    return consistency_weight * F.mse_loss(student_out, teacher_out)


def pseudo_label_loss(outputs, confidence_threshold=0.9):
    """Generate pseudo-labels for high-confidence predictions"""
    max_probs = outputs.clone()
    
    # Create mask for high-confidence samples
    high_conf_mask = ((max_probs >= confidence_threshold) | 
                      (max_probs <= (1 - confidence_threshold)))
    
    # Generate pseudo-labels
    pseudo_labels = (max_probs >= 0.5).float()
    
    return pseudo_labels, high_conf_mask


def label_smoothing_loss(outputs, labels, smoothing=0.1):
    """Label smoothing for regularization"""
    confidence = 1.0 - smoothing
    smooth_labels = labels * confidence + (1 - labels) * smoothing
    return F.binary_cross_entropy(outputs, smooth_labels)


def train_with_semi_supervised(batch_size, n_epoch, lr, model_dir, train_loader, 
                                 val_loader, unlabeled_loader, model, device,
                                 use_mean_teacher=True, use_pseudo_label=False,
                                 consistency_weight=0.5, pseudo_label_threshold=0.9):
    """
    Advanced training with semi-supervised learning techniques:
    - Mean Teacher
    - Pseudo-labeling
    - Consistency Regularization
    - Label Smoothing
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nStart training, parameter total:{total}, trainable:{trainable}\n')
    
    model.train()
    
    # Initialize Mean Teacher
    mean_teacher = MeanTeacher(model, ema_decay=0.999) if use_mean_teacher else None
    
    # Loss functions
    criterion = nn.BCELoss()
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    # Gradient clipping value
    max_grad_norm = 1.0
    
    t_batch = len(train_loader)
    v_batch = len(val_loader)
    
    best_acc = 0
    
    for epoch in range(n_epoch):
        model.train()
        total_loss, total_acc = 0, 0
        
        # Training on labeled data
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device, dtype=torch.long)
            labels = labels.to(device, dtype=torch.float)
            
            optimizer.zero_grad()
            
            # Student prediction
            outputs = model(inputs)
            
            # Main supervised loss with label smoothing
            loss = label_smoothing_loss(outputs, labels, smoothing=0.1)
            
            # Mean Teacher consistency loss
            if use_mean_teacher and mean_teacher is not None:
                teacher_outputs = mean_teacher.get_teacher_predictions(inputs)
                cons_loss = consistency_loss(outputs, teacher_outputs, consistency_weight)
                loss = loss + cons_loss
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            
            # Update teacher
            if use_mean_teacher and mean_teacher is not None:
                mean_teacher.update_teacher()
            
            correct = evaluation(outputs, labels)
            total_acc += (correct / batch_size)
            total_loss += loss.item()
            
            print(f'[ Epoch{epoch+1}: {i+1}/{t_batch} ] loss:{loss.item():.3f} acc:{correct*100/batch_size:.3f}% ', end='\r')
        
        print(f'\nTrain | Loss:{total_loss/t_batch:.5f} Acc: {total_acc/t_batch*100:.3f}%')
        
        # Pseudo-labeling on unlabeled data
        if use_pseudo_label and unlabeled_loader is not None and epoch >= 3:
            model.eval()
            pseudo_data = []
            pseudo_labels = []
            
            with torch.no_grad():
                for inputs in unlabeled_loader:
                    inputs = inputs.to(device, dtype=torch.long)
                    outputs = model(inputs)
                    
                    # Get high-confidence predictions
                    p_labels, mask = pseudo_label_loss(outputs, pseudo_label_threshold)
                    
                    # Add to pseudo-labeled dataset (keep on device to avoid transfer issues)
                    for j, is_confident in enumerate(mask):
                        if is_confident:
                            pseudo_data.append(inputs[j].detach().clone())
                            pseudo_labels.append(p_labels[j].detach().clone())
            
            if len(pseudo_data) > 0:
                print(f'Generated {len(pseudo_data)} pseudo-labels')
                
                # Train on pseudo-labeled data
                model.train()
                try:
                    pseudo_data_stacked = torch.stack(pseudo_data)
                    pseudo_labels_stacked = torch.stack(pseudo_labels)
                    
                    pseudo_dataset = torch.utils.data.TensorDataset(
                        pseudo_data_stacked, 
                        pseudo_labels_stacked
                    )
                    pseudo_loader = torch.utils.data.DataLoader(
                        pseudo_dataset, batch_size=min(batch_size, len(pseudo_data)), shuffle=True, num_workers=0
                    )
                    
                    for inputs, labels in pseudo_loader:
                        inputs = inputs.to(device, dtype=torch.long)
                        labels = labels.to(device, dtype=torch.float)
                        
                        optimizer.zero_grad()
                        outputs = model(inputs)
                        
                        # Ensure output and labels have same shape/dtype
                        if outputs.shape != labels.shape:
                            outputs = outputs.view(labels.shape)
                        
                        loss = criterion(outputs, labels) * 0.5  # Lower weight for pseudo-labels
                        
                        # Safe backward pass
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        optimizer.step()
                        
                        if use_mean_teacher and mean_teacher is not None:
                            mean_teacher.update_teacher()
                except RuntimeError as e:
                    print(f'Warning: Pseudo-labeling failed with error: {str(e)[:100]}')
                    print(f'Skipping pseudo-labeling this epoch and continuing training')
                    model.train()
        
        # Validation
        model.eval()
        with torch.no_grad():
            total_loss, total_acc = 0, 0
            for i, (inputs, labels) in enumerate(val_loader):
                inputs = inputs.to(device, dtype=torch.long)
                labels = labels.to(device, dtype=torch.float)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                correct = evaluation(outputs, labels)
                total_acc += (correct / batch_size)
                total_loss += loss.item()
            
            val_acc = total_acc / v_batch
            print(f"Valid | Loss:{total_loss/v_batch:.5f} Acc: {val_acc*100:.3f}%")
            
            # Update learning rate
            scheduler.step(val_acc)
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model, f"{model_dir}/best_model.pt")
                print(f'Saving model with acc {val_acc*100:.3f}%')
        
        print('-----------------------------------------------')
        model.train()
    
    return model

import torch
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

def testing(batch_size, test_loader, model, device):
    """Test the model and return predictions"""
    model.eval()
    ret_output = []
    with torch.no_grad():
        for i, inputs in enumerate(test_loader):
            inputs = inputs.to(device, dtype=torch.long)
            outputs = model(inputs)
            outputs[outputs >= 0.5] = 1
            outputs[outputs < 0.5] = 0
            ret_output += outputs.int().tolist()
    
    return ret_output


def stratified_kfold_training(X, y, n_splits=5, batch_size=32, n_epoch=20, 
                                lr=0.001, hidden_dim=300, num_layers=2, 
                                dropout=0.4, embedding=None, device='cuda',
                                unlabeled_data=None):
    """
    Stratified K-Fold Cross-Validation with ensemble
    Returns trained models and validation scores
    """
    from sklearn.model_selection import StratifiedKFold
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_models = []
    fold_scores = []
    
    print(f"\n{'='*60}")
    print(f"Starting {n_splits}-Fold Stratified Cross-Validation")
    print(f"{'='*60}\n")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{n_splits}")
        print(f"{'='*60}\n")
        
        # Split data
        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]
        
        # Create datasets
        train_dataset = TwitterDataset(X=X_train_fold, y=y_train_fold)
        val_dataset = TwitterDataset(X=X_val_fold, y=y_val_fold)
        
        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = torch.utils.data.DataLoader(
            dataset=val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # Unlabeled data loader
        unlabeled_loader = None
        if unlabeled_data is not None:
            unlabeled_dataset = TwitterDataset(X=unlabeled_data, y=None)
            unlabeled_loader = torch.utils.data.DataLoader(
                dataset=unlabeled_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0
            )
        
        # Create model
        model = AdvancedLSTM(
            embedding=embedding,
            embedding_dim=embedding.size(1),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            fix_embedding=True,
            use_attention=True,
            bidirectional=True,
            num_classes=1
        )
        model = model.to(device)
        
        # Train model
        model_dir = './models'
        os.makedirs(model_dir, exist_ok=True)
        
        trained_model = train_with_semi_supervised(
            batch_size=batch_size,
            n_epoch=n_epoch,
            lr=lr,
            model_dir=model_dir,
            train_loader=train_loader,
            val_loader=val_loader,
            unlabeled_loader=unlabeled_loader,
            model=model,
            device=device,
            use_mean_teacher=True,
            use_pseudo_label=False,  # Disabled due to cuDNN stability issues
            consistency_weight=0.5,
            pseudo_label_threshold=0.9
        )
        
        # Load best model
        best_model = torch.load(f"{model_dir}/best_model.pt", weights_only=False)
        
        # Evaluate on validation set
        best_model.eval()
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, dtype=torch.long)
                labels = labels.to(device, dtype=torch.float)
                outputs = best_model(inputs)
                correct = evaluation(outputs, labels)
                total_correct += correct
                total_samples += len(labels)
        
        fold_acc = total_correct / total_samples
        fold_scores.append(fold_acc)
        fold_models.append(best_model)
        
        print(f"\nFold {fold + 1} Validation Accuracy: {fold_acc*100:.3f}%")
        
        # Save fold model
        torch.save(best_model, f"{model_dir}/best_model_fold{fold}.pt")
    
    print(f"\n{'='*60}")
    print(f"Cross-Validation Results:")
    print(f"Mean Accuracy: {np.mean(fold_scores)*100:.3f}%")
    print(f"Std Accuracy: {np.std(fold_scores)*100:.3f}%")
    print(f"{'='*60}\n")
    
    return fold_models, fold_scores


def ensemble_predict(models, test_loader, device):
    """
    Ensemble prediction from multiple models
    Uses soft voting (average probabilities)
    """
    all_predictions = []
    
    for model in models:
        model.eval()
        model_preds = []
        
        with torch.no_grad():
            for inputs in test_loader:
                inputs = inputs.to(device, dtype=torch.long)
                outputs = model(inputs)
                model_preds.extend(outputs.cpu().numpy())
        
        all_predictions.append(model_preds)
    
    # Average predictions
    ensemble_probs = np.mean(all_predictions, axis=0)
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)
    
    return ensemble_preds.tolist()

import os
import sys
import torch
import numpy as np
import argparse
from sklearn.model_selection import train_test_split

# Parse command-line arguments EARLY
def parse_args():
    parser = argparse.ArgumentParser(description='Advanced LSTM Sentiment Classifier with PK-W2V')
    parser.add_argument('--train_w2v', action='store_true', default=False,
                        help='Force retraining of PK-Word2Vec model (default: use existing if available)')
    parser.add_argument('--use_existing_w2v', action='store_true', default=False,
                        help='Use existing PK-Word2Vec model; skip training entirely')
    parser.add_argument('--w2v_path', type=str, default='./models/pk_w2v.model',
                        help='Path to save/load PK-Word2Vec model')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=25,
                        help='Number of epochs for training')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='Number of folds for cross-validation')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--gpu_ids', type=str, default=None,
                        help='GPU IDs to use (comma-separated)')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], default=None,
                        help='Force device selection')
    return parser.parse_args()

args = parse_args()

# Apply GPU settings
if args.gpu_ids is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_ids)

# Device configuration
if args.device:
    device = torch.device(args.device)
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*60}")
print(f"Device Configuration: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"{'='*60}\n")

# Hyperparameters (override with CLI args if provided)
sen_len = 300
fix_embedding = True
batch_size = args.batch_size
epoch = args.epochs
lr = args.lr
num_layer = 2
dropout = 0.4
hidden_dim = 300
embedding_dim = 300
model_dir = './models'
n_folds = args.n_folds

# Data paths
train_csv = 'train.csv'
unlabeled_csv = 'train_unlabel.csv'
test_csv = 'test.csv'
w2v_save_path = args.w2v_path

print("="*60)
print("Step 1: Loading Data")
print("="*60)

# Load training data
print("Loading labeled training data...")
train_x, y = load_training_data(train_csv)
print(f"Loaded {len(train_x)} labeled samples")

# Load unlabeled data
print("Loading unlabeled training data...")
train_x_no_label = load_training_data(unlabeled_csv)
print(f"Loaded {len(train_x_no_label)} unlabeled samples")

# Load testing data
print("Loading testing data...")
test_x = load_testing_data(test_csv)
print(f"Loaded {len(test_x)} test samples")

print("\n" + "="*60)
print("Step 2: Training or Loading PK-Word2Vec")
print("="*60)

# Combine all sentences for Word2Vec training
all_sentences = train_x + train_x_no_label + test_x
print(f"Total sentences available: {len(all_sentences)}")

w2v_train_needed = False
if args.use_existing_w2v:
    if os.path.exists(w2v_save_path):
        print(f"\n[INFO] Using existing PK-Word2Vec model from {w2v_save_path}")
        w2v_train_needed = False
    else:
        print(f"\n[WARN] Requested to use existing model, but not found at {w2v_save_path}")
        print(f"[WARN] Will train new model instead")
        w2v_train_needed = True
elif args.train_w2v:
    print(f"\n[INFO] Force retraining PK-Word2Vec model")
    w2v_train_needed = True
else:
    # Default: train only if doesn't exist
    if os.path.exists(w2v_save_path):
        print(f"\n[INFO] PK-Word2Vec model found at {w2v_save_path}")
        print(f"[INFO] Reusing existing model (use --train_w2v to force retraining)")
        w2v_train_needed = False
    else:
        print(f"\n[INFO] PK-Word2Vec model not found at {w2v_save_path}")
        print(f"[INFO] Will train new model")
        w2v_train_needed = True

if w2v_train_needed:
    print(f"\n[START] Training PK-Word2Vec with {len(all_sentences)} sentences...")
    pk_model = train_pk_word2vec(
        sentences=all_sentences,
        save_path=w2v_save_path,
        pretrained_path=None
    )
    print(f"[DONE] PK-Word2Vec training completed")
    print(f"       Model saved to: {w2v_save_path}")
    print(f"       Vocabulary size: {len(pk_model.wv)}")
    print(f"       Vector dimension: {pk_model.vector_size}")
else:
    print(f"\n[LOAD] Loading existing PK-Word2Vec model from {w2v_save_path}")
    try:
        pk_model = Word2Vec.load(w2v_save_path)
        print(f"[DONE] Model loaded successfully")
        print(f"       Vocabulary size: {len(pk_model.wv)}")
        print(f"       Vector dimension: {pk_model.vector_size}")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        print(f"[ERROR] Falling back to training new model")
        pk_model = train_pk_word2vec(
            sentences=all_sentences,
            save_path=w2v_save_path,
            pretrained_path=None
        )


print("="*60)
print("Step 3: Preprocessing Data")
print("="*60)

# Preprocess labeled data
print("Preprocessing labeled training data...")
preprocess = Preprocess(train_x, sen_len, w2v_path=w2v_save_path)
embedding = preprocess.make_embedding(load=True)
train_x_idx = preprocess.sentence_word2idx()
y_tensor = preprocess.labels_to_tensor(y)

print(f"Embedding matrix shape: {embedding.shape}")
print(f"Training data shape: {train_x_idx.shape}")
print(f"Labels shape: {y_tensor.shape}")

# Preprocess unlabeled data
print("\nPreprocessing unlabeled data...")
preprocess_unlabeled = Preprocess(train_x_no_label, sen_len, w2v_path=w2v_save_path)
preprocess_unlabeled.w2v_path = w2v_save_path
preprocess_unlabeled.get_w2v_model()
preprocess_unlabeled.word2idx = preprocess.word2idx
preprocess_unlabeled.idx2word = preprocess.idx2word
preprocess_unlabeled.embedding_dim = preprocess.embedding_dim
unlabeled_x_idx = preprocess_unlabeled.sentence_word2idx()

print(f"Unlabeled data shape: {unlabeled_x_idx.shape}")

# Preprocess test data
print("\nPreprocessing test data...")
preprocess_test = Preprocess(test_x, sen_len, w2v_path=w2v_save_path)
preprocess_test.w2v_path = w2v_save_path
preprocess_test.get_w2v_model()
preprocess_test.word2idx = preprocess.word2idx
preprocess_test.idx2word = preprocess.idx2word
preprocess_test.embedding_dim = preprocess.embedding_dim
test_x_idx = preprocess_test.sentence_word2idx()

print(f"Test data shape: {test_x_idx.shape}")

print("\n" + "="*60)
print("Step 4: Stratified K-Fold Cross-Validation Training")
print("="*60)

# Train with K-fold cross-validation
fold_models, fold_scores = stratified_kfold_training(
    X=train_x_idx,
    y=y_tensor,
    n_splits=n_folds,
    batch_size=batch_size,
    n_epoch=epoch,
    lr=lr,
    hidden_dim=hidden_dim,
    num_layers=num_layer,
    dropout=dropout,
    embedding=embedding,
    device=device,
    unlabeled_data=unlabeled_x_idx
)

print(f"\nTraining completed!")
print(f"Fold accuracies: {[f'{score*100:.2f}%' for score in fold_scores]}")
print(f"Mean CV Accuracy: {np.mean(fold_scores)*100:.3f}%")
print(f"Std CV Accuracy: {np.std(fold_scores)*100:.3f}%")

print("\n" + "="*60)
print("Step 5: Making Predictions on Test Set")
print("="*60)

# Create test data loader
test_dataset = TwitterDataset(X=test_x_idx, y=None)
test_loader = torch.utils.data.DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

# Ensemble prediction from all fold models
print("Running ensemble prediction...")
ensemble_predictions = ensemble_predict(fold_models, test_loader, device)

print(f"Generated {len(ensemble_predictions)} predictions")
print(f"Prediction distribution: {np.sum(ensemble_predictions)} positive, {len(ensemble_predictions) - np.sum(ensemble_predictions)} negative")

# Save predictions to CSV
output_df = pd.DataFrame({
    "id": [str(i) for i in range(len(ensemble_predictions))],
    "label": ensemble_predictions
})

output_path = './results/advanced_predictions.csv'
os.makedirs('./results', exist_ok=True)
output_df.to_csv(output_path, index=False)

# Save predictions to CSV
output_path = './results/advanced_predictions.csv'
os.makedirs('./results', exist_ok=True)
output_df = pd.DataFrame({
    "id": [str(i) for i in range(len(ensemble_predictions))],
    "label": ensemble_predictions
})

print(f"\n[SAVE] Writing predictions to CSV...")
output_df.to_csv(output_path, index=False)

# Validate the CSV was created
if os.path.exists(output_path):
    file_size = os.path.getsize(output_path)
    print(f"[SUCCESS] Predictions CSV created successfully!")
    print(f"          Path: {output_path}")
    print(f"          Size: {file_size:,} bytes")
    print(f"          Rows: {len(output_df)}")
    print(f"          Columns: {list(output_df.columns)}")
    
    # Verify content
    sample_df = output_df.head(5)
    print(f"\nSample predictions (first 5 rows):")
    print(sample_df.to_string(index=False))
    
    # Stats
    n_positive = np.sum(ensemble_predictions)
    n_negative = len(ensemble_predictions) - n_positive
    print(f"\nPrediction statistics:")
    print(f"  Total predictions: {len(ensemble_predictions)}")
    print(f"  Positive labels: {n_positive} ({100*n_positive/len(ensemble_predictions):.1f}%)")
    print(f"  Negative labels: {n_negative} ({100*n_negative/len(ensemble_predictions):.1f}%)")
else:
    print(f"[ERROR] Failed to create predictions CSV at {output_path}")
    sys.exit(1)

print("\n" + "="*60)
print("Pipeline Completed Successfully!")
print("="*60)
print(f"\n[FINAL] Training pipeline finished without errors")
print(f"[FINAL] Output CSV: {output_path}")
print(f"[FINAL] All {len(output_df)} predictions saved and validated")
print(f"\n" + "="*60 + "\n")