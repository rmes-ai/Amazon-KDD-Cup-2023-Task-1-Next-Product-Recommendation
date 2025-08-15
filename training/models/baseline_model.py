"""
Baseline collaborative filtering model for product recommendation.
Uses item-item similarity and popularity-based approaches.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import pickle
from pathlib import Path
import logging
from collections import Counter, defaultdict
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineRecommender:
    """
    Baseline recommender using multiple strategies:
    1. Item-item collaborative filtering
    2. Popularity-based recommendations
    3. Session-based patterns
    """
    
    def __init__(self, n_recommendations: int = 100):
        """
        Initialize baseline recommender.
        
        Args:
            n_recommendations: Number of recommendations to generate
        """
        self.n_recommendations = n_recommendations
        self.item_similarity = None
        self.popular_items = {}  # Per locale
        self.item_transitions = None
        self.global_popular = []
        self.session_patterns = {}  # Initialize as empty dict
        self.is_fitted = False
        
    def fit(self, train_data: Dict, metadata: Dict, locale_map: Dict):
        """
        Fit the baseline model on training data.
        
        Args:
            train_data: Dictionary with sequences, targets, locales
            metadata: Dictionary with vocab_size, cooccurrence_matrix
            locale_map: Mapping of locale names to IDs
        """
        logger.info("Fitting baseline model...")
        
        sequences = train_data['sequences']
        lengths = train_data['lengths']
        locales = train_data['locales']
        targets = train_data.get('targets', None)
        
        # Use provided co-occurrence matrix
        self.item_similarity = metadata['cooccurrence_matrix']
        
        # Calculate popularity per locale
        self._calculate_popularity(sequences, lengths, locales, targets, locale_map)
        
        # Build transition probabilities
        self._build_transitions(sequences, lengths, targets)
        
        # Build session patterns
        self._build_session_patterns(sequences, lengths)
        
        self.vocab_size = metadata['vocab_size']
        self.is_fitted = True
        
        logger.info("Baseline model fitted successfully")
    
    def _calculate_popularity(self, sequences: np.ndarray, lengths: np.ndarray, 
                             locales: np.ndarray, targets: np.ndarray,
                             locale_map: Dict):
        """Calculate item popularity per locale and globally."""
        logger.info("Calculating item popularity...")
        
        # Count items per locale
        locale_counts = defaultdict(Counter)
        global_counts = Counter()
        
        for seq, length, locale in zip(sequences, lengths, locales):
            items = seq[:length]
            for item in items:
                if item > 0:  # Skip padding
                    locale_counts[locale][item] += 1
                    global_counts[item] += 1
        
        # Add targets if available
        if targets is not None:
            for target, locale in zip(targets, locales):
                locale_counts[locale][target] += 1
                global_counts[target] += 1
        
        # Get top items per locale
        for locale_id in locale_counts:
            top_items = [item for item, _ in 
                        locale_counts[locale_id].most_common(self.n_recommendations * 2)]
            self.popular_items[locale_id] = top_items
        
        # Global popular items
        self.global_popular = [item for item, _ in 
                              global_counts.most_common(self.n_recommendations * 2)]
        
        logger.info(f"Calculated popularity for {len(locale_counts)} locales")
    
    def _build_transitions(self, sequences: np.ndarray, lengths: np.ndarray, 
                          targets: Optional[np.ndarray]):
        """Build item transition probability matrix."""
        logger.info("Building transition probabilities...")
        
        # Use vocab_size if available
        vocab_size = self.vocab_size if hasattr(self, 'vocab_size') else (int(sequences.max()) + 1)
        
        # Check if matrix would be too large (>1GB)
        matrix_size_gb = (vocab_size * vocab_size * 4) / (1024**3)
        if matrix_size_gb > 1.0:
            logger.warning(f"Transition matrix would be {matrix_size_gb:.1f} GB - skipping to save memory")
            self.item_transitions = None
            return
            
        transitions = np.zeros((vocab_size, vocab_size), dtype=np.float32)
        
        for seq, length in zip(sequences, lengths):
            items = seq[:length]
            # Count transitions within sequence
            for i in range(len(items) - 1):
                if items[i] > 0 and items[i+1] > 0:
                    if items[i] < vocab_size and items[i+1] < vocab_size:
                        transitions[items[i], items[i+1]] += 1
        
        # Add transitions to targets
        if targets is not None:
            for seq, length, target in zip(sequences, lengths, targets):
                if length > 0 and seq[length-1] > 0:
                    if seq[length-1] < vocab_size and target < vocab_size:
                        transitions[seq[length-1], target] += 1
        
        # Normalize rows
        row_sums = transitions.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        self.item_transitions = transitions / row_sums
        
        logger.info(f"Built {vocab_size}x{vocab_size} transition matrix")
    
    def _build_session_patterns(self, sequences: np.ndarray, lengths: np.ndarray):
        """Build common session patterns for cold start."""
        logger.info("Building session patterns...")
        
        self.session_patterns = defaultdict(list)
        
        for seq, length in zip(sequences, lengths):
            if length >= 2:
                items = tuple(seq[:min(3, length)])  # First 3 items as pattern
                next_items = seq[min(3, length):length]
                if len(next_items) > 0:
                    self.session_patterns[items].extend(next_items.tolist())
        
        # Keep only frequent patterns
        self.session_patterns = {
            k: Counter(v).most_common(10) 
            for k, v in self.session_patterns.items() 
            if len(v) >= 5
        }
        
        logger.info(f"Found {len(self.session_patterns)} session patterns")
    
    def predict(self, session_data: Dict) -> np.ndarray:
        """
        Generate recommendations for sessions.
        
        Args:
            session_data: Dictionary with sequences, lengths, locales
            
        Returns:
            Array of shape (n_sessions, n_recommendations) with predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        sequences = session_data['sequences']
        lengths = session_data['lengths']
        locales = session_data.get('locales', np.zeros(len(sequences)))
        
        n_sessions = len(sequences)
        predictions = np.zeros((n_sessions, self.n_recommendations), dtype=np.int32)
        
        # Process in batches with progress logging
        batch_size = 1000
        for batch_start in range(0, n_sessions, batch_size):
            batch_end = min(batch_start + batch_size, n_sessions)
            
            if batch_start % 10000 == 0:
                logger.info(f"  Generating predictions: {batch_start}/{n_sessions}")
            
            for i in range(batch_start, batch_end):
                seq = sequences[i]
                length = lengths[i]
                locale = locales[i]
                
                items = seq[:length]
                preds = self._predict_single_fast(items, locale)
                predictions[i] = preds
        
        logger.info(f"  Generated {n_sessions} predictions")
        return predictions
    
    def _predict_single_fast(self, session_items: np.ndarray, locale: int) -> np.ndarray:
        """
        Fast version of predict_single with optimizations.
        
        Args:
            session_items: Array of item IDs in session
            locale: Locale ID
            
        Returns:
            Array of n_recommendations item IDs
        """
        # Since we don't have similarity/transition matrices for large vocab,
        # we use only popularity-based recommendations for speed
        
        recommendations = []
        seen_items = set(session_items)
        
        # 1. Locale-specific popular items (primary source)
        if locale in self.popular_items:
            locale_popular = self.popular_items[locale]
            for item in locale_popular:
                if item not in seen_items:
                    recommendations.append(item)
                    if len(recommendations) >= self.n_recommendations:
                        break
        
        # 2. Global popular items (fallback)
        if len(recommendations) < self.n_recommendations:
            for item in self.global_popular:
                if item not in seen_items and item not in recommendations:
                    recommendations.append(item)
                    if len(recommendations) >= self.n_recommendations:
                        break
        
        # 3. Pad with repeated popular items if needed
        while len(recommendations) < self.n_recommendations:
            for item in self.global_popular[:self.n_recommendations - len(recommendations)]:
                if item not in recommendations:
                    recommendations.append(item)
                else:
                    # Last resort: just add any popular item
                    recommendations.append(self.global_popular[len(recommendations) % len(self.global_popular)])
                if len(recommendations) >= self.n_recommendations:
                    break
        
        return np.array(recommendations[:self.n_recommendations])
    
    def _predict_single(self, session_items: np.ndarray, locale: int) -> np.ndarray:
        """
        Generate recommendations for a single session.
        
        Args:
            session_items: Array of item IDs in session
            locale: Locale ID
            
        Returns:
            Array of n_recommendations item IDs
        """
        candidates = {}
        
        # 1. Item similarity based recommendations (40% weight)
        if self.item_similarity is not None and len(session_items) > 0 and self.item_similarity.shape[0] > 1000:
            # Only use if we have a real similarity matrix (not dummy)
            # Get similar items for last few items in session
            recent_items = session_items[-3:] if len(session_items) >= 3 else session_items
            
            for item in recent_items:
                if item < self.item_similarity.shape[0]:
                    similar_scores = self.item_similarity[item]
                    top_similar = np.argsort(similar_scores)[-20:][::-1]
                    
                    for sim_item in top_similar:
                        if sim_item not in session_items:
                            candidates[sim_item] = candidates.get(sim_item, 0) + similar_scores[sim_item] * 0.4
        
        # 2. Transition probability (30% weight)
        if self.item_transitions is not None and len(session_items) > 0:
            last_item = session_items[-1]
            if last_item < self.item_transitions.shape[0]:
                transition_probs = self.item_transitions[last_item]
                top_transitions = np.argsort(transition_probs)[-20:][::-1]
                
                for trans_item in top_transitions:
                    if trans_item not in session_items:
                        candidates[trans_item] = candidates.get(trans_item, 0) + transition_probs[trans_item] * 0.3
        
        # 3. Locale-specific popularity (now with higher weight when other methods unavailable)
        weight = 0.5 if (self.item_similarity is None or self.item_similarity.shape[0] <= 1000) else 0.2
        if locale in self.popular_items:
            locale_popular = self.popular_items[locale]
            for rank, item in enumerate(locale_popular[:30]):
                if item not in session_items:
                    score = 1.0 / (rank + 1)  # Decay by rank
                    candidates[item] = candidates.get(item, 0) + score * weight
        
        # 4. Session pattern matching (10% weight)
        if len(session_items) >= 2 and hasattr(self, 'session_patterns'):
            pattern = tuple(session_items[:3] if len(session_items) >= 3 else session_items)
            if pattern in self.session_patterns:
                pattern_items = self.session_patterns[pattern]
                for item, count in pattern_items:
                    if item not in session_items:
                        candidates[item] = candidates.get(item, 0) + (count / sum(c for _, c in pattern_items)) * 0.1
        
        # If not enough candidates, add global popular items
        if len(candidates) < self.n_recommendations:
            for item in self.global_popular:
                if item not in session_items and item not in candidates:
                    candidates[item] = 0.01  # Small score
                    if len(candidates) >= self.n_recommendations * 2:
                        break
        
        # Sort by score and return top N
        sorted_items = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        recommendations = [item for item, _ in sorted_items[:self.n_recommendations]]
        
        # Pad with popular items if needed
        while len(recommendations) < self.n_recommendations:
            for item in self.global_popular:
                if item not in recommendations and item not in session_items:
                    recommendations.append(item)
                    if len(recommendations) >= self.n_recommendations:
                        break
            if len(recommendations) < self.n_recommendations:
                # Last resort: repeat popular items
                recommendations.extend(self.global_popular[:self.n_recommendations - len(recommendations)])
        
        return np.array(recommendations[:self.n_recommendations])
    
    def save(self, filepath: str):
        """
        Save model to file.
        
        Args:
            filepath: Path to save model
        """
        model_data = {
            'item_similarity': self.item_similarity,
            'popular_items': self.popular_items,
            'item_transitions': self.item_transitions,
            'global_popular': self.global_popular,
            'session_patterns': dict(self.session_patterns),
            'n_recommendations': self.n_recommendations,
            'vocab_size': self.vocab_size,
            'is_fitted': self.is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """
        Load model from file.
        
        Args:
            filepath: Path to load model from
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.item_similarity = model_data['item_similarity']
        self.popular_items = model_data['popular_items']
        self.item_transitions = model_data['item_transitions']
        self.global_popular = model_data['global_popular']
        self.session_patterns = defaultdict(list, model_data['session_patterns'])
        self.n_recommendations = model_data['n_recommendations']
        self.vocab_size = model_data['vocab_size']
        self.is_fitted = model_data['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_info(self) -> Dict:
        """
        Get model information and statistics.
        
        Returns:
            Dictionary with model information
        """
        info = {
            'model_type': 'BaselineRecommender',
            'is_fitted': self.is_fitted,
            'n_recommendations': self.n_recommendations,
            'strategies': [
                'Item-item collaborative filtering',
                'Transition probabilities',
                'Locale-specific popularity',
                'Session pattern matching'
            ]
        }
        
        if self.is_fitted:
            info.update({
                'vocab_size': self.vocab_size,
                'n_locales': len(self.popular_items),
                'n_session_patterns': len(self.session_patterns),
                'n_global_popular': len(self.global_popular)
            })
        
        return info


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    
    from training.data_preprocessing import DataPreprocessor
    
    # Preprocess data
    preprocessor = DataPreprocessor("dev-dataset")
    train_data, test_data, metadata = preprocessor.process_pipeline()
    
    # Train baseline model
    model = BaselineRecommender(n_recommendations=100)
    model.fit(train_data, metadata, preprocessor.locale_map)
    
    # Make predictions
    predictions = model.predict(test_data)
    print(f"Generated predictions shape: {predictions.shape}")
    
    # Save model
    model.save("models/baseline_model.pkl")
    
    # Get model info
    print("Model info:", model.get_model_info())