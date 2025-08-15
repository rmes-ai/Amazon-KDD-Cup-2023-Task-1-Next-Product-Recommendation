"""
Main training script for recommendation models.
Trains both baseline and neural models, evaluates performance, and saves artifacts.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple, Optional
import warnings

import numpy as np
import pandas as pd
import pickle
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from training.data_preprocessing import DataPreprocessor
from training.models.baseline_model import BaselineRecommender
from training.models.neural_model import NeuralRecommender

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """Orchestrates training of recommendation models."""
    
    def __init__(self, config: Dict):
        """
        Initialize trainer with configuration.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.models_dir = Path(config['models_dir'])
        self.models_dir.mkdir(exist_ok=True, parents=True)
        
        self.metrics_dir = Path(config['metrics_dir'])
        self.metrics_dir.mkdir(exist_ok=True, parents=True)
        
        self.preprocessor = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.metadata = None
        
    def prepare_data(self):
        """Load and preprocess data."""
        logger.info("=" * 50)
        logger.info("PREPARING DATA")
        logger.info("=" * 50)
        
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor(self.config['data_dir'])
        
        # Process data
        train_data, test_data, metadata = self.preprocessor.process_pipeline()
        
        # Split training data into train/validation
        n_samples = len(train_data['sequences'])
        n_train = int(n_samples * self.config['train_val_split'])
        
        # Shuffle indices for random split
        indices = np.random.permutation(n_samples)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        # Split data - only split array values, not scalars
        self.train_data = {}
        self.val_data = {}
        
        for key, value in train_data.items():
            if isinstance(value, np.ndarray):
                self.train_data[key] = value[train_indices]
                self.val_data[key] = value[val_indices]
            else:
                # For scalar values like 'max_length', keep them as is
                self.train_data[key] = value
                self.val_data[key] = value
        
        self.test_data = test_data
        self.metadata = metadata
        
        logger.info(f"Training samples: {len(self.train_data['sequences'])}")
        logger.info(f"Validation samples: {len(self.val_data['sequences'])}")
        logger.info(f"Test samples: {len(self.test_data['sequences'])}")
        logger.info(f"Vocabulary size: {metadata['vocab_size']}")
        logger.info(f"Number of locales: {metadata['num_locales']}")
        
    def train_baseline_model(self) -> BaselineRecommender:
        """Train baseline collaborative filtering model."""
        logger.info("=" * 50)
        logger.info("TRAINING BASELINE MODEL")
        logger.info("=" * 50)
        
        start_time = time.time()
        
        # Initialize model
        model = BaselineRecommender(n_recommendations=100)
        
        # Fit model
        model.fit(
            self.train_data,
            self.metadata,
            self.preprocessor.locale_map
        )
        
        # Evaluate on validation set
        val_predictions = model.predict(self.val_data)
        val_mrr = self._calculate_mrr(val_predictions, self.val_data.get('targets'))
        
        train_time = time.time() - start_time
        
        logger.info(f"Baseline training completed in {train_time:.2f} seconds")
        logger.info(f"Validation MRR@100: {val_mrr:.4f}")
        
        # Save model
        model_path = self.models_dir / 'baseline_model.pkl'
        model.save(str(model_path))
        
        # Save metrics
        metrics = {
            'model_type': 'baseline',
            'validation_mrr': val_mrr,
            'training_time': train_time,
            'model_info': model.get_model_info()
        }
        
        self._save_metrics(metrics, 'baseline_metrics.json')
        
        return model
    
    def train_neural_model(self) -> NeuralRecommender:
        """Train neural GRU-based model."""
        logger.info("=" * 50)
        logger.info("TRAINING NEURAL MODEL")
        logger.info("=" * 50)
        
        start_time = time.time()
        
        # Initialize model
        # Force CPU for large vocabulary to avoid memory issues
        device = 'cpu' if self.metadata['vocab_size'] > 100000 else None
        
        try:
            model = NeuralRecommender(
                vocab_size=self.metadata['vocab_size'],
                n_locales=self.metadata['num_locales'],
                embed_dim=self.config['neural']['embed_dim'],
                hidden_dim=self.config['neural']['hidden_dim'],
                n_layers=self.config['neural']['n_layers'],
                dropout=self.config['neural']['dropout'],
                learning_rate=self.config['neural']['learning_rate'],
                device=device
            )
        except Exception as e:
            logger.error(f"Failed to initialize neural model: {e}")
            logger.warning("Falling back to CPU")
            model = NeuralRecommender(
                vocab_size=self.metadata['vocab_size'],
                n_locales=self.metadata['num_locales'],
                embed_dim=self.config['neural']['embed_dim'],
                hidden_dim=self.config['neural']['hidden_dim'],
                n_layers=self.config['neural']['n_layers'],
                dropout=self.config['neural']['dropout'],
                learning_rate=self.config['neural']['learning_rate'],
                device='cpu'
            )
        
        # Train model
        model.fit(
            self.train_data,
            self.val_data,
            n_epochs=self.config['neural']['n_epochs'],
            batch_size=self.config['neural']['batch_size'],
            early_stopping_patience=self.config['neural']['early_stopping_patience']
        )
        
        # Evaluate on validation set
        val_predictions = model.predict(self.val_data)
        val_mrr = self._calculate_mrr(val_predictions, self.val_data.get('targets'))
        
        train_time = time.time() - start_time
        
        logger.info(f"Neural model training completed in {train_time:.2f} seconds")
        logger.info(f"Validation MRR@100: {val_mrr:.4f}")
        
        # Save model for serving
        model_path = self.models_dir / 'neural_model.pth'
        model.save_for_serving(str(model_path))
        
        # Save metrics
        metrics = {
            'model_type': 'neural',
            'validation_mrr': val_mrr,
            'training_time': train_time,
            'best_loss': model.best_loss,
            'model_config': {
                'vocab_size': self.metadata['vocab_size'],
                'n_locales': self.metadata['num_locales'],
                'embed_dim': self.config['neural']['embed_dim'],
                'hidden_dim': self.config['neural']['hidden_dim'],
                'n_layers': self.config['neural']['n_layers']
            }
        }
        
        self._save_metrics(metrics, 'neural_metrics.json')
        
        return model
    
    def train_ensemble(self, baseline_model: BaselineRecommender,
                       neural_model: NeuralRecommender) -> Dict:
        """
        Create ensemble predictions from both models.
        
        Args:
            baseline_model: Trained baseline model
            neural_model: Trained neural model
            
        Returns:
            Ensemble configuration and metrics
        """
        logger.info("=" * 50)
        logger.info("CREATING ENSEMBLE MODEL")
        logger.info("=" * 50)
        
        # Get predictions from both models
        baseline_val_preds = baseline_model.predict(self.val_data)
        neural_val_preds = neural_model.predict(self.val_data)
        
        # Find optimal ensemble weights using validation set
        best_weight = 0.5
        best_mrr = 0
        
        for neural_weight in np.arange(0, 1.1, 0.1):
            baseline_weight = 1 - neural_weight
            
            # Combine predictions
            ensemble_preds = self._combine_predictions(
                baseline_val_preds,
                neural_val_preds,
                baseline_weight,
                neural_weight
            )
            
            # Calculate MRR
            mrr = self._calculate_mrr(ensemble_preds, self.val_data.get('targets'))
            
            if mrr > best_mrr:
                best_mrr = mrr
                best_weight = neural_weight
        
        logger.info(f"Best ensemble weights - Neural: {best_weight:.2f}, "
                   f"Baseline: {1-best_weight:.2f}")
        logger.info(f"Ensemble Validation MRR@100: {best_mrr:.4f}")
        
        # Save ensemble configuration
        ensemble_config = {
            'neural_weight': best_weight,
            'baseline_weight': 1 - best_weight,
            'validation_mrr': best_mrr,
            'models': {
                'baseline': str(self.models_dir / 'baseline_model.pkl'),
                'neural': str(self.models_dir / 'neural_model.pth')
            }
        }
        
        with open(self.models_dir / 'ensemble_config.json', 'w') as f:
            json.dump(ensemble_config, f, indent=2)
        
        self._save_metrics(ensemble_config, 'ensemble_metrics.json')
        
        return ensemble_config
    
    def generate_test_predictions(self, model_type: str = 'ensemble'):
        """
        Generate predictions for test set.
        
        Args:
            model_type: Type of model to use ('baseline', 'neural', 'ensemble')
        """
        logger.info("=" * 50)
        logger.info(f"GENERATING TEST PREDICTIONS ({model_type.upper()})")
        logger.info("=" * 50)
        
        if model_type == 'baseline':
            model = BaselineRecommender()
            model.load(str(self.models_dir / 'baseline_model.pkl'))
            predictions = model.predict(self.test_data)
            
        elif model_type == 'neural':
            import torch
            # Load saved model checkpoint
            checkpoint_path = self.models_dir / 'neural_model.pth'
            if not checkpoint_path.exists():
                checkpoint_path = self.models_dir / 'best_model.pth'
            
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                model = NeuralRecommender(
                    vocab_size=checkpoint['vocab_size'],
                    n_locales=checkpoint['n_locales'],
                    embed_dim=checkpoint['model_config']['embed_dim'],
                    hidden_dim=checkpoint['model_config']['hidden_dim'],
                    n_layers=checkpoint['model_config']['n_layers']
                )
                # Load the state dict
                model.model.load_state_dict(checkpoint['model_state_dict'])
                predictions = model.predict(self.test_data)
            else:
                logger.error(f"Neural model checkpoint not found at {checkpoint_path}")
                raise FileNotFoundError(f"Neural model not found")
            
        elif model_type == 'ensemble':
            # Load both models
            logger.info("Loading baseline model...")
            baseline = BaselineRecommender()
            baseline.load(str(self.models_dir / 'baseline_model.pkl'))
            baseline_preds = baseline.predict(self.test_data)
            
            # Load neural model if it exists
            neural_path = self.models_dir / 'neural_model.pth'
            if neural_path.exists():
                logger.info("Loading neural model...")
                import torch
                checkpoint = torch.load(neural_path, map_location='cpu')
                neural = NeuralRecommender(
                    vocab_size=checkpoint['vocab_size'],
                    n_locales=checkpoint['n_locales'],
                    embed_dim=checkpoint['model_config']['embed_dim'],
                    hidden_dim=checkpoint['model_config']['hidden_dim'],
                    n_layers=checkpoint['model_config']['n_layers']
                )
                neural.model.load_state_dict(checkpoint['model_state_dict'])
                neural_preds = neural.predict(self.test_data)
                
                # Load ensemble config
                with open(self.models_dir / 'ensemble_config.json', 'r') as f:
                    ensemble_config = json.load(f)
                
                # Combine predictions
                logger.info("Combining predictions...")
                predictions = self._combine_predictions(
                    baseline_preds, 
                    neural_preds,
                    ensemble_config['baseline_weight'],
                    ensemble_config['neural_weight']
                )
            else:
                logger.warning("Neural model not found, using baseline only")
                predictions = baseline_preds
            
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Convert predictions to required format
        self._save_predictions(predictions, model_type)
        
        logger.info(f"Saved {len(predictions)} test predictions")
        
    def _calculate_mrr(self, predictions: np.ndarray, 
                       targets: Optional[np.ndarray]) -> float:
        """
        Calculate Mean Reciprocal Rank.
        
        Args:
            predictions: Predicted items (n_sessions, 100)
            targets: Ground truth next items (n_sessions,)
            
        Returns:
            MRR score
        """
        if targets is None:
            return 0.0
        
        mrr = 0.0
        for i, (preds, target) in enumerate(zip(predictions, targets)):
            # Find position of target in predictions
            positions = np.where(preds == target)[0]
            if len(positions) > 0:
                # Reciprocal rank (1-indexed)
                mrr += 1.0 / (positions[0] + 1)
        
        return mrr / len(predictions)
    
    def _combine_predictions(self, preds1: np.ndarray, preds2: np.ndarray,
                           weight1: float, weight2: float) -> np.ndarray:
        """
        Combine predictions from two models.
        
        Args:
            preds1: Predictions from model 1
            preds2: Predictions from model 2
            weight1: Weight for model 1
            weight2: Weight for model 2
            
        Returns:
            Combined predictions
        """
        # For simplicity, take weighted selection
        # In production, we might want more sophisticated combination
        n_sessions = len(preds1)
        combined = np.zeros_like(preds1)
        
        for i in range(n_sessions):
            # Take items proportionally from each model
            n_from_model1 = int(100 * weight1)
            n_from_model2 = 100 - n_from_model1
            
            # Get unique items from each model
            items1 = preds1[i][:n_from_model1]
            items2 = preds2[i][:n_from_model2]
            
            # Combine and remove duplicates
            combined_items = np.concatenate([items1, items2])
            unique_items = []
            seen = set()
            
            for item in combined_items:
                if item not in seen:
                    unique_items.append(item)
                    seen.add(item)
                    if len(unique_items) >= 100:
                        break
            
            combined[i, :len(unique_items)] = unique_items
        
        return combined
    
    def _save_predictions(self, predictions: np.ndarray, model_type: str):
        """Save predictions in required format."""
        logger.info(f"Decoding and saving predictions...")
        
        # Get product encoder to decode predictions
        product_encoder = self.preprocessor.label_encoders['product']
        
        # Create reverse mapping for faster decoding
        id_to_product = {i: prod for i, prod in enumerate(product_encoder.classes_)}
        
        # Decode predictions with progress logging
        decoded_predictions = []
        n_sessions = len(predictions)
        
        for i in range(n_sessions):
            if i % 10000 == 0 and i > 0:
                logger.info(f"  Decoding predictions: {i}/{n_sessions}")
            
            session_preds = predictions[i]
            # Remove padding (0s) and decode using dictionary lookup
            valid_preds = session_preds[session_preds > 0]
            if len(valid_preds) > 0:
                decoded = [id_to_product[pred] for pred in valid_preds if pred in id_to_product]
                # Pad with empty strings if needed
                while len(decoded) < 100:
                    decoded.append('')
                decoded_predictions.append(decoded[:100])
            else:
                # Fallback to empty predictions
                decoded_predictions.append([''] * 100)
        
        # Create DataFrame
        results_df = pd.DataFrame({
            'next_item': decoded_predictions
        })
        
        # Save to parquet
        output_path = self.models_dir / f'predictions_{model_type}.parquet'
        results_df.to_parquet(output_path, index=False)
        
        logger.info(f"Saved predictions to {output_path}")
    
    def _save_metrics(self, metrics: Dict, filename: str):
        """Save metrics to JSON file."""
        metrics['timestamp'] = datetime.now().isoformat()
        
        filepath = self.metrics_dir / filename
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Saved metrics to {filepath}")
    
    def run_full_pipeline(self):
        """Run complete training pipeline."""
        logger.info("=" * 50)
        logger.info("STARTING FULL TRAINING PIPELINE")
        logger.info("=" * 50)
        
        start_time = time.time()
        
        # Prepare data
        self.prepare_data()
        
        # Train models
        baseline_model = self.train_baseline_model()
        
        # Check if vocabulary is too large for neural model
        vocab_too_large = self.metadata['vocab_size'] > 100000
        
        # Train neural model if not in quick mode and vocab size is reasonable
        if not self.config.get('quick_mode', False) and not vocab_too_large:
            neural_model = self.train_neural_model()
            
            # Create ensemble
            ensemble_config = self.train_ensemble(baseline_model, neural_model)
            
            # Generate test predictions using ensemble
            self.generate_test_predictions('ensemble')
        else:
            if vocab_too_large:
                logger.warning(f"Vocabulary size ({self.metadata['vocab_size']}) too large for neural model. Using baseline only.")
            # Generate test predictions using baseline only
            self.generate_test_predictions('baseline')
        
        total_time = time.time() - start_time
        
        logger.info("=" * 50)
        logger.info(f"PIPELINE COMPLETED in {total_time:.2f} seconds")
        logger.info("=" * 50)
        
        # Save pipeline summary
        summary = {
            'total_time': total_time,
            'models_trained': ['baseline'] if (self.config.get('quick_mode') or vocab_too_large) else ['baseline', 'neural'],
            'data_stats': {
                'train_samples': len(self.train_data['sequences']),
                'val_samples': len(self.val_data['sequences']),
                'test_samples': len(self.test_data['sequences']),
                'vocab_size': self.metadata['vocab_size']
            }
        }
        
        self._save_metrics(summary, 'pipeline_summary.json')


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load configuration from file or use defaults."""
    default_config = {
        'data_dir': 'dev-dataset',
        'models_dir': 'models',
        'metrics_dir': 'metrics',
        'train_val_split': 0.9,
        'quick_mode': False,  # Set to True for faster training
        'neural': {
            'embed_dim': 128,
            'hidden_dim': 256,
            'n_layers': 2,
            'dropout': 0.2,
            'learning_rate': 0.001,
            'n_epochs': 10,
            'batch_size': 64,
            'early_stopping_patience': 3
        }
    }
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            user_config = json.load(f)
        default_config.update(user_config)
    
    return default_config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train recommendation models')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick mode - baseline only')
    parser.add_argument('--data-dir', type=str, default='dev-dataset',
                       help='Path to data directory')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Path to save models')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.quick:
        config['quick_mode'] = True
    if args.data_dir:
        config['data_dir'] = args.data_dir
    if args.models_dir:
        config['models_dir'] = args.models_dir
    
    # Initialize trainer
    trainer = ModelTrainer(config)
    
    # Run pipeline
    trainer.run_full_pipeline()


if __name__ == "__main__":
    main()