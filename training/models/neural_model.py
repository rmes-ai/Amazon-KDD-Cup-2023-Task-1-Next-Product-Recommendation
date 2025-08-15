"""
Neural sequence model for session-based recommendation.
Implements GRU4Rec-style architecture with enhancements for multilingual support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SessionDataset(Dataset):
    """PyTorch dataset for session data."""
    
    def __init__(self, data_dict: Dict):
        """
        Initialize dataset.
        
        Args:
            data_dict: Dictionary with sequences, lengths, targets, locales
        """
        self.sequences = torch.LongTensor(data_dict['sequences'])
        self.lengths = torch.LongTensor(data_dict['lengths'])
        self.locales = torch.LongTensor(data_dict['locales'])
        self.targets = None
        
        if 'targets' in data_dict:
            self.targets = torch.LongTensor(data_dict['targets'])
            
        self.is_training = self.targets is not None
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        item = {
            'sequence': self.sequences[idx],
            'length': self.lengths[idx],
            'locale': self.locales[idx]
        }
        
        if self.is_training:
            item['target'] = self.targets[idx]
            
        return item


class GRU4Rec(nn.Module):
    """
    GRU-based model for session-based recommendation.
    Enhanced with locale embeddings and attention mechanism.
    """
    
    def __init__(self, vocab_size: int, embed_dim: int = 128, 
                 hidden_dim: int = 256, n_layers: int = 2,
                 n_locales: int = 3, dropout: float = 0.2):
        """
        Initialize GRU4Rec model.
        
        Args:
            vocab_size: Number of unique items
            embed_dim: Dimension of item embeddings
            hidden_dim: Dimension of GRU hidden states
            n_layers: Number of GRU layers
            n_locales: Number of locales (UK, DE, JP)
            dropout: Dropout rate
        """
        super(GRU4Rec, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_locales = n_locales
        
        # Embeddings
        self.item_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.locale_embedding = nn.Embedding(n_locales + 1, 32)  # +1 for unknown
        
        # GRU layers
        self.gru = nn.GRU(
            embed_dim + 32,  # item + locale embeddings
            hidden_dim,
            n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim + 32, hidden_dim)  # +32 for locale
        self.fc2 = nn.Linear(hidden_dim, vocab_size)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights."""
        # Xavier initialization for linear layers
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.01)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])
            elif isinstance(module, nn.GRU):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor, 
                locales: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            sequences: Batch of sequences (batch_size, max_length)
            lengths: Actual lengths of sequences (batch_size,)
            locales: Locale IDs (batch_size,)
            
        Returns:
            Logits over vocabulary (batch_size, vocab_size)
        """
        batch_size = sequences.size(0)
        
        # Get embeddings
        item_embeds = self.item_embedding(sequences)  # (batch, seq_len, embed_dim)
        
        # Expand locale embedding to match sequence length
        locale_embeds = self.locale_embedding(locales)  # (batch, 32)
        locale_expanded = locale_embeds.unsqueeze(1).expand(
            batch_size, sequences.size(1), -1
        )  # (batch, seq_len, 32)
        
        # Concatenate embeddings
        combined_embeds = torch.cat([item_embeds, locale_expanded], dim=-1)
        
        # Pack sequences for efficient GRU processing
        packed = nn.utils.rnn.pack_padded_sequence(
            combined_embeds, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # GRU forward pass
        gru_out, hidden = self.gru(packed)
        
        # Unpack sequences
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True)
        
        # Apply attention to get weighted representation
        attention_weights = self.attention(unpacked)  # (batch, seq_len, 1)
        
        # Mask padding positions
        mask = self._create_mask(sequences, lengths)
        attention_weights = attention_weights.masked_fill(mask.unsqueeze(-1), float('-inf'))
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Weighted sum of hidden states
        attended = torch.sum(unpacked * attention_weights, dim=1)  # (batch, hidden_dim)
        
        # Also get last hidden state
        last_hidden = self._get_last_hidden(unpacked, lengths)
        
        # Combine attended and last hidden
        combined = (attended + last_hidden) / 2
        combined = self.layer_norm(combined)
        
        # Add locale information again for final prediction
        combined_with_locale = torch.cat([combined, locale_embeds], dim=-1)
        
        # Output layers
        x = self.dropout(combined_with_locale)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        
        return logits
    
    def _create_mask(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Create padding mask."""
        batch_size, max_len = sequences.size()
        mask = torch.arange(max_len, device=sequences.device).expand(
            batch_size, max_len
        ) >= lengths.unsqueeze(1)
        return mask
    
    def _get_last_hidden(self, unpacked: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Get last valid hidden state for each sequence."""
        batch_size = unpacked.size(0)
        device = unpacked.device
        
        # Get indices of last valid positions
        last_indices = (lengths - 1).unsqueeze(1).unsqueeze(2).expand(
            batch_size, 1, unpacked.size(2)
        ).to(device)
        
        # Gather last hidden states
        last_hidden = torch.gather(unpacked, 1, last_indices).squeeze(1)
        
        return last_hidden
    
    def predict(self, sequences: torch.Tensor, lengths: torch.Tensor,
                locales: torch.Tensor, top_k: int = 100) -> torch.Tensor:
        """
        Generate top-k predictions for sessions.
        
        Args:
            sequences: Batch of sequences
            lengths: Sequence lengths
            locales: Locale IDs
            top_k: Number of recommendations
            
        Returns:
            Top-k item indices (batch_size, top_k)
        """
        with torch.no_grad():
            logits = self.forward(sequences, lengths, locales)
            
            # Mask items that appear in input sequence
            for i, (seq, length) in enumerate(zip(sequences, lengths)):
                items_in_session = seq[:length].unique()
                logits[i, items_in_session] = float('-inf')
            
            # Get top-k predictions
            _, top_indices = torch.topk(logits, top_k, dim=-1)
            
        return top_indices


class NeuralRecommender:
    """
    Wrapper class for training and inference with the neural model.
    """
    
    def __init__(self, vocab_size: int, n_locales: int = 3,
                 embed_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 2, dropout: float = 0.2,
                 learning_rate: float = 0.001, device: str = None):
        """
        Initialize neural recommender.
        
        Args:
            vocab_size: Number of unique items
            n_locales: Number of locales
            embed_dim: Embedding dimension
            hidden_dim: Hidden dimension
            n_layers: Number of GRU layers
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
            device: Device to use (cuda/cpu)
        """
        # Determine device
        if device is not None:
            self.device = device
        else:
            # Check if CUDA is available and vocabulary is reasonable size
            if torch.cuda.is_available() and vocab_size <= 100000:
                try:
                    # Test if we can create a small tensor on GPU
                    test_tensor = torch.zeros(1).cuda()
                    self.device = 'cuda'
                    logger.info(f"Using device: cuda")
                except Exception as e:
                    logger.warning(f"CUDA available but failed to use: {e}. Falling back to CPU.")
                    self.device = 'cpu'
            else:
                self.device = 'cpu'
        
        logger.info(f"Using device: {self.device}")
        
        # Create model with error handling
        try:
            self.model = GRU4Rec(
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                n_locales=n_locales,
                dropout=dropout
            ).to(self.device)
        except RuntimeError as e:
            if "cuDNN" in str(e) or "CUDA" in str(e):
                logger.warning(f"GPU initialization failed: {e}. Falling back to CPU.")
                self.device = 'cpu'
                self.model = GRU4Rec(
                    vocab_size=vocab_size,
                    embed_dim=embed_dim,
                    hidden_dim=hidden_dim,
                    n_layers=n_layers,
                    n_locales=n_locales,
                    dropout=dropout
                ).to(self.device)
            else:
                raise
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=2, factor=0.5
        )
        
        self.vocab_size = vocab_size
        self.n_locales = n_locales
        self.best_loss = float('inf')
        
    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0
        n_batches = 0
        
        for batch in dataloader:
            sequences = batch['sequence'].to(self.device)
            lengths = batch['length'].to(self.device)
            locales = batch['locale'].to(self.device)
            targets = batch['target'].to(self.device)
            
            # Forward pass
            logits = self.model(sequences, lengths, locales)
            
            # Calculate loss
            loss = F.cross_entropy(logits, targets, ignore_index=0)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            
        return total_loss / n_batches
    
    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Evaluate model on validation data.
        
        Args:
            dataloader: Validation data loader
            
        Returns:
            Tuple of (loss, accuracy@20)
        """
        self.model.eval()
        total_loss = 0
        total_acc = 0
        n_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                sequences = batch['sequence'].to(self.device)
                lengths = batch['length'].to(self.device)
                locales = batch['locale'].to(self.device)
                targets = batch['target'].to(self.device)
                
                # Forward pass
                logits = self.model(sequences, lengths, locales)
                
                # Calculate loss
                loss = F.cross_entropy(logits, targets, ignore_index=0)
                
                # Calculate accuracy@20
                _, top20 = torch.topk(logits, 20, dim=-1)
                acc = (top20 == targets.unsqueeze(1)).any(dim=1).float().mean()
                
                total_loss += loss.item()
                total_acc += acc.item()
                n_batches += 1
                
        return total_loss / n_batches, total_acc / n_batches
    
    def fit(self, train_data: Dict, val_data: Optional[Dict] = None,
            n_epochs: int = 10, batch_size: int = 64,
            early_stopping_patience: int = 3):
        """
        Train the model.
        
        Args:
            train_data: Training data dictionary
            val_data: Validation data dictionary
            n_epochs: Number of epochs
            batch_size: Batch size
            early_stopping_patience: Patience for early stopping
        """
        logger.info("Starting training...")
        
        # Create datasets
        train_dataset = SessionDataset(train_data)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        
        val_loader = None
        if val_data:
            val_dataset = SessionDataset(val_data)
            val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False
            )
        
        # Training loop
        patience_counter = 0
        
        for epoch in range(n_epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Evaluate
            if val_loader:
                val_loss, val_acc = self.evaluate(val_loader)
                logger.info(f"Epoch {epoch+1}/{n_epochs} - "
                          f"Train Loss: {train_loss:.4f}, "
                          f"Val Loss: {val_loss:.4f}, "
                          f"Val Acc@20: {val_acc:.4f}")
                
                # Learning rate scheduling
                self.scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    patience_counter = 0
                    self.save_checkpoint("best_model.pth")
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        logger.info("Early stopping triggered")
                        break
            else:
                logger.info(f"Epoch {epoch+1}/{n_epochs} - Train Loss: {train_loss:.4f}")
        
        logger.info("Training completed")
    
    def predict(self, test_data: Dict, batch_size: int = 64) -> np.ndarray:
        """
        Generate predictions for test data.
        
        Args:
            test_data: Test data dictionary
            batch_size: Batch size for inference
            
        Returns:
            Array of predictions (n_sessions, 100)
        """
        self.model.eval()
        
        # Create dataset and loader
        test_dataset = SessionDataset(test_data)
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )
        
        all_predictions = []
        
        with torch.no_grad():
            for batch in test_loader:
                sequences = batch['sequence'].to(self.device)
                lengths = batch['length'].to(self.device)
                locales = batch['locale'].to(self.device)
                
                # Get predictions
                predictions = self.model.predict(sequences, lengths, locales, top_k=100)
                all_predictions.append(predictions.cpu().numpy())
        
        return np.vstack(all_predictions)
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'vocab_size': self.vocab_size,
            'n_locales': self.n_locales,
            'best_loss': self.best_loss,
            'model_config': {
                'embed_dim': self.model.embed_dim,
                'hidden_dim': self.model.hidden_dim,
                'n_layers': self.model.n_layers
            }
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_loss = checkpoint['best_loss']
        logger.info(f"Checkpoint loaded from {filepath}")
    
    def save_for_serving(self, filepath: str):
        """Save model for BentoML serving."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'vocab_size': self.vocab_size,
            'n_locales': self.n_locales,
            'model_config': {
                'embed_dim': self.model.embed_dim,
                'hidden_dim': self.model.hidden_dim,
                'n_layers': self.model.n_layers
            }
        }, filepath)
        logger.info(f"Model saved for serving at {filepath}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent.parent))
    
    from training.data_preprocessing import DataPreprocessor
    
    # Preprocess data
    preprocessor = DataPreprocessor("dev-dataset")
    train_data, test_data, metadata = preprocessor.process_pipeline()
    
    # Split train into train/val
    n_train = int(len(train_data['sequences']) * 0.9)
    val_data = {
        k: v[n_train:] for k, v in train_data.items()
    }
    train_data = {
        k: v[:n_train] for k, v in train_data.items()
    }
    
    # Initialize and train model
    recommender = NeuralRecommender(
        vocab_size=metadata['vocab_size'],
        n_locales=metadata['num_locales']
    )
    
    recommender.fit(train_data, val_data, n_epochs=5, batch_size=32)
    
    # Generate predictions
    predictions = recommender.predict(test_data)
    print(f"Generated predictions shape: {predictions.shape}")
    
    # Save for serving
    recommender.save_for_serving("models/neural_model.pth")