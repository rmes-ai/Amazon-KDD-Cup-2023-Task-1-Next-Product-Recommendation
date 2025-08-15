"""
Data preprocessing module for multilingual product recommendation.
Handles session data and product attributes for Task 1 (EN/DE/JP).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import ast
from pathlib import Path
import logging
from sklearn.preprocessing import LabelEncoder
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocessor for session-based recommendation data."""
    
    def __init__(self, data_dir: str = "dev-dataset"):
        """
        Initialize the data preprocessor.
        
        Args:
            data_dir: Path to the dataset directory
        """
        self.data_dir = Path(data_dir)
        self.label_encoders = {}
        self.product_map = {}
        self.locale_map = {'UK': 0, 'DE': 1, 'JP': 2}  # Task 1 locales
        self.max_session_length = 50  # Truncate very long sessions
        
    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load raw data files.
        
        Returns:
            Tuple of (sessions_train, products_train, sessions_test)
        """
        logger.info("Loading raw data files...")
        
        # Define a converter that handles both ast.literal_eval and json formats
        def parse_list_column(x):
            if pd.isna(x):
                return []
            if isinstance(x, list):
                return x
            try:
                # Try ast.literal_eval first (Python format)
                import ast
                return ast.literal_eval(x)
            except:
                try:
                    # Try JSON format
                    import json
                    return json.loads(x)
                except:
                    # If both fail, return empty list
                    logger.warning(f"Could not parse list: {x}")
                    return []
        
        # Load training sessions
        sessions_train = pd.read_csv(
            self.data_dir / "sessions_train.csv",
            converters={'prev_items': parse_list_column}
        )
        
        # Load product attributes
        products_train = pd.read_csv(self.data_dir / "products_train.csv")
        
        # Load test sessions for Task 1
        sessions_test = pd.read_csv(
            self.data_dir / "sessions_test_task1.csv",
            converters={'prev_items': parse_list_column}
        )
        
        logger.info(f"Loaded {len(sessions_train)} training sessions")
        logger.info(f"Loaded {len(products_train)} products")
        logger.info(f"Loaded {len(sessions_test)} test sessions")
        
        return sessions_train, products_train, sessions_test
    
    def filter_task1_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter data for Task 1 locales (UK, DE, JP).
        
        Args:
            df: DataFrame with locale column
            
        Returns:
            Filtered DataFrame
        """
        task1_locales = ['UK', 'DE', 'JP']
        filtered = df[df['locale'].isin(task1_locales)].copy()
        logger.info(f"Filtered to {len(filtered)} Task 1 sessions")
        return filtered
    
    def encode_products(self, sessions_df: pd.DataFrame, products_df: pd.DataFrame, 
                       test_sessions_df: pd.DataFrame = None) -> Dict:
        """
        Create product ID encodings and mappings.
        
        Args:
            sessions_df: Training sessions dataframe
            products_df: Products dataframe
            test_sessions_df: Test sessions dataframe (optional)
            
        Returns:
            Dictionary of encodings and mappings
        """
        logger.info("Encoding product IDs...")
        
        # Get all unique products from training sessions
        all_products = set()
        for items in sessions_df['prev_items']:
            all_products.update(items)
        
        # Add next items if training data
        if 'next_item' in sessions_df.columns:
            all_products.update(sessions_df['next_item'].dropna())
        
        # IMPORTANT: Also add products from test sessions
        if test_sessions_df is not None:
            logger.info("  Adding products from test sessions...")
            for items in test_sessions_df['prev_items']:
                all_products.update(items)
        
        # Create label encoder
        product_encoder = LabelEncoder()
        # Convert to numpy array with object dtype to handle strings efficiently
        product_list = np.array(sorted(list(all_products)), dtype=object)
        product_encoder.fit(product_list)
        
        # Create product feature map
        product_features = {}
        for _, row in products_df.iterrows():
            if row['id'] in all_products:
                product_features[row['id']] = {
                    'locale': row['locale'],
                    'price': row.get('price', 0),
                    'brand': row.get('brand', 'unknown'),
                    'title': row.get('title', ''),
                    'color': row.get('color', 'unknown'),
                    'size': row.get('size', 'unknown')
                }
        
        self.label_encoders['product'] = product_encoder
        self.product_map = product_features
        
        logger.info(f"Encoded {len(product_list)} unique products")
        return {
            'encoder': product_encoder,
            'features': product_features,
            'vocab_size': len(product_list)
        }
    
    def prepare_sequences(self, sessions_df: pd.DataFrame, 
                         is_training: bool = True) -> Dict[str, np.ndarray]:
        """
        Prepare session sequences for model input.
        
        Args:
            sessions_df: Sessions dataframe
            is_training: Whether this is training data (includes targets)
            
        Returns:
            Dictionary with prepared sequences and metadata
        """
        logger.info("Preparing sequences...")
        
        product_encoder = self.label_encoders['product']
        
        # Build a dictionary for fast lookups instead of using transform repeatedly
        product_to_id = {prod: idx for idx, prod in enumerate(product_encoder.classes_)}
        
        sequences = []
        locales = []
        targets = []
        session_ids = []
        skipped = 0
        
        # Convert locale column to list for faster access
        locale_list = sessions_df['locale'].tolist()
        session_id_list = sessions_df['session_id'].tolist() if 'session_id' in sessions_df else list(range(len(sessions_df)))
        
        # Process with progress logging
        total_rows = len(sessions_df)
        
        for idx in range(total_rows):
            if idx % 100000 == 0 and idx > 0:
                logger.info(f"  Processing sequences: {idx}/{total_rows} (skipped: {skipped})")
            
            # Direct access to values
            prev_items = sessions_df.iloc[idx]['prev_items']
            
            if len(prev_items) == 0:
                skipped += 1
                continue
                
            # Truncate if too long
            if len(prev_items) > self.max_session_length:
                prev_items = prev_items[-self.max_session_length:]
            
            # Fast encoding using dictionary lookup
            try:
                encoded_items = np.array([product_to_id[item] for item in prev_items], dtype=np.int32)
                sequences.append(encoded_items)
                locales.append(self.locale_map.get(locale_list[idx], -1))
                session_ids.append(session_id_list[idx])
                
                if is_training and 'next_item' in sessions_df.columns:
                    next_item = sessions_df.iloc[idx]['next_item']
                    if pd.notna(next_item):
                        targets.append(product_to_id[next_item])
                    
            except KeyError as e:
                # Skip sessions with unknown products
                skipped += 1
                continue
        
        logger.info(f"  Encoding complete. Padding {len(sequences)} sequences...")
        
        # Pad sequences
        max_len = max(len(seq) for seq in sequences)
        padded_sequences = np.zeros((len(sequences), max_len), dtype=np.int32)
        sequence_lengths = np.zeros(len(sequences), dtype=np.int32)
        
        # Vectorized padding where possible
        for i, seq in enumerate(sequences):
            seq_len = len(seq)
            padded_sequences[i, :seq_len] = seq
            sequence_lengths[i] = seq_len
        
        result = {
            'sequences': padded_sequences,
            'lengths': sequence_lengths,
            'locales': np.array(locales, dtype=np.int32),
            'session_ids': np.array(session_ids, dtype=np.int32),
            'max_length': max_len
        }
        
        if is_training and targets:
            result['targets'] = np.array(targets, dtype=np.int32)
            
        logger.info(f"Prepared {len(sequences)} sequences (skipped {skipped})")
        return result
    
    def create_item_cooccurrence_matrix(self, sessions_df: pd.DataFrame) -> np.ndarray:
        """
        Create item co-occurrence matrix for collaborative filtering baseline.
        
        Args:
            sessions_df: Sessions dataframe
            
        Returns:
            Co-occurrence matrix (sparse or None if too large)
        """
        logger.info("Creating item co-occurrence matrix...")
        
        product_encoder = self.label_encoders['product']
        vocab_size = len(product_encoder.classes_)
        
        # Check if matrix would be too large (>1GB)
        matrix_size_gb = (vocab_size * vocab_size * 4) / (1024**3)
        if matrix_size_gb > 1.0:
            logger.warning(f"Co-occurrence matrix would be {matrix_size_gb:.1f} GB - skipping to save memory")
            # Return a small dummy matrix for compatibility
            return np.eye(min(vocab_size, 1000), dtype=np.float32)
        
        cooccurrence = np.zeros((vocab_size, vocab_size), dtype=np.float32)
        
        # Build dictionary for fast lookup
        product_to_id = {prod: idx for idx, prod in enumerate(product_encoder.classes_)}
        
        for _, row in sessions_df.iterrows():
            items = row['prev_items']
            if 'next_item' in row and pd.notna(row['next_item']):
                items = items + [row['next_item']]
            
            try:
                # Use dictionary lookup instead of transform
                encoded = [product_to_id[item] for item in items if item in product_to_id]
                # Count co-occurrences within session
                for i in range(len(encoded)):
                    for j in range(i+1, min(i+5, len(encoded))):  # Window of 5
                        cooccurrence[encoded[i], encoded[j]] += 1
                        cooccurrence[encoded[j], encoded[i]] += 1
            except:
                continue
        
        # Normalize
        row_sums = cooccurrence.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cooccurrence = cooccurrence / row_sums
        
        logger.info(f"Created {vocab_size}x{vocab_size} co-occurrence matrix")
        return cooccurrence
    
    def save_preprocessed_data(self, output_dir: str = "preprocessed_data"):
        """
        Save preprocessors and mappings for later use.
        
        Args:
            output_dir: Directory to save preprocessed data
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save encoders
        with open(output_path / "label_encoders.pkl", "wb") as f:
            pickle.dump(self.label_encoders, f)
        
        # Save product map
        with open(output_path / "product_map.pkl", "wb") as f:
            pickle.dump(self.product_map, f)
        
        # Save locale map
        with open(output_path / "locale_map.pkl", "wb") as f:
            pickle.dump(self.locale_map, f)
            
        logger.info(f"Saved preprocessed data to {output_path}")
    
    def load_preprocessed_data(self, input_dir: str = "preprocessed_data"):
        """
        Load saved preprocessors and mappings.
        
        Args:
            input_dir: Directory with saved preprocessed data
        """
        input_path = Path(input_dir)
        
        with open(input_path / "label_encoders.pkl", "rb") as f:
            self.label_encoders = pickle.load(f)
        
        with open(input_path / "product_map.pkl", "rb") as f:
            self.product_map = pickle.load(f)
        
        with open(input_path / "locale_map.pkl", "rb") as f:
            self.locale_map = pickle.load(f)
            
        logger.info(f"Loaded preprocessed data from {input_path}")
    
    def process_pipeline(self) -> Tuple[Dict, Dict, Dict]:
        """
        Full preprocessing pipeline.
        
        Returns:
            Tuple of (train_data, test_data, metadata)
        """
        # Load raw data
        sessions_train, products_train, sessions_test = self.load_raw_data()
        
        # Filter for Task 1 locales
        sessions_train = self.filter_task1_data(sessions_train)
        sessions_test = self.filter_task1_data(sessions_test)
        
        # Encode products (include test sessions to ensure all products are encoded)
        encoding_info = self.encode_products(sessions_train, products_train, sessions_test)
        
        # Prepare sequences
        train_data = self.prepare_sequences(sessions_train, is_training=True)
        test_data = self.prepare_sequences(sessions_test, is_training=False)
        
        # Create co-occurrence matrix for baseline
        cooccurrence_matrix = self.create_item_cooccurrence_matrix(sessions_train)
        
        # Metadata
        metadata = {
            'vocab_size': encoding_info['vocab_size'],
            'num_locales': len(self.locale_map),
            'max_session_length': self.max_session_length,
            'cooccurrence_matrix': cooccurrence_matrix
        }
        
        # Save preprocessors
        self.save_preprocessed_data()
        
        return train_data, test_data, metadata


if __name__ == "__main__":
    preprocessor = DataPreprocessor("dev-dataset")
    train_data, test_data, metadata = preprocessor.process_pipeline()
    
    print(f"Training sequences shape: {train_data['sequences'].shape}")
    print(f"Test sequences shape: {test_data['sequences'].shape}")
    print(f"Vocabulary size: {metadata['vocab_size']}")
    print(f"Number of locales: {metadata['num_locales']}")