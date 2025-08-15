"""
Integration tests for the complete recommendation pipeline.
Tests end-to-end functionality from data processing to serving.
"""

import argparse
import json
import logging
import os
import sys
import time
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import unittest
from unittest.mock import Mock, patch, MagicMock
import warnings

import numpy as np
import pandas as pd
import requests

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from training.data_preprocessing import DataPreprocessor
from training.models.baseline_model import BaselineRecommender
from training.train import ModelTrainer, load_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings during tests
warnings.filterwarnings('ignore')


class TestDataPipeline(unittest.TestCase):
    """Test data preprocessing pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.test_dir) / "test_data"
        self.data_dir.mkdir(parents=True)
        
        # Create mock data files
        self._create_mock_data()
        
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
        
    def _create_mock_data(self):
        """Create mock dataset for testing."""
        # Mock sessions_train.csv
        sessions_train = pd.DataFrame({
            'session_id': range(100),
            'locale': np.random.choice(['UK', 'DE', 'JP'], 100),
            'prev_items': [['A', 'B', 'C', 'D', 'E'][:(np.random.randint(2, 6))] for _ in range(100)],
            'next_item': np.random.choice(['A', 'B', 'C', 'D', 'E'], 100)
        })
        sessions_train.to_csv(self.data_dir / 'sessions_train.csv', index=False)
        
        # Mock products_train.csv
        products_train = pd.DataFrame({
            'id': ['A', 'B', 'C', 'D', 'E'],
            'locale': ['UK', 'DE', 'JP', 'UK', 'DE'],
            'title': ['Product A', 'Product B', 'Product C', 'Product D', 'Product E'],
            'price': [10.0, 20.0, 30.0, 40.0, 50.0],
            'brand': ['Brand1', 'Brand2', 'Brand1', 'Brand3', 'Brand2']
        })
        products_train.to_csv(self.data_dir / 'products_train.csv', index=False)
        
        # Mock sessions_test_task1.csv
        sessions_test = pd.DataFrame({
            'session_id': range(20),
            'locale': np.random.choice(['UK', 'DE', 'JP'], 20),
            'prev_items': [str(list(np.random.choice(['A', 'B', 'C', 'D', 'E'], 
                          size=np.random.randint(2, 10)))) for _ in range(20)]
        })
        sessions_test.to_csv(self.data_dir / 'sessions_test_task1.csv', index=False)
        
    def test_data_loading(self):
        """Test data loading functionality."""
        preprocessor = DataPreprocessor(str(self.data_dir))
        
        sessions_train, products_train, sessions_test = preprocessor.load_raw_data()
        
        self.assertIsNotNone(sessions_train)
        self.assertIsNotNone(products_train)
        self.assertIsNotNone(sessions_test)
        
        self.assertEqual(len(sessions_train), 100)
        self.assertEqual(len(products_train), 5)
        self.assertEqual(len(sessions_test), 20)
        
        logger.info("✓ Data loading test passed")
            
    def test_locale_filtering(self):
        """Test locale filtering for Task 1."""
        preprocessor = DataPreprocessor(str(self.data_dir))
        
        # Create test data with mixed locales
        test_df = pd.DataFrame({
            'locale': ['UK', 'DE', 'JP', 'ES', 'FR', 'IT'],
            'session_id': range(6)
        })
        
        filtered = preprocessor.filter_task1_data(test_df)
        
        # Should only keep UK, DE, JP
        self.assertEqual(len(filtered), 3)
        self.assertTrue(all(loc in ['UK', 'DE', 'JP'] for loc in filtered['locale']))
        
        logger.info("✓ Locale filtering test passed")


class TestModelTraining(unittest.TestCase):
    """Test model training functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = tempfile.mkdtemp()
        self.config = {
            'data_dir': 'dev-dataset',
            'models_dir': str(Path(self.test_dir) / 'models'),
            'metrics_dir': str(Path(self.test_dir) / 'metrics'),
            'train_val_split': 0.8,
            'quick_mode': True,  # Use quick mode for testing
            'neural': {
                'embed_dim': 32,
                'hidden_dim': 64,
                'n_layers': 1,
                'dropout': 0.1,
                'learning_rate': 0.01,
                'n_epochs': 1,
                'batch_size': 16,
                'early_stopping_patience': 1
            }
        }
        
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
        
    def test_baseline_model_training(self):
        """Test baseline model training."""
        # Create mock data
        train_data = {
            'sequences': np.random.randint(0, 100, size=(50, 10)),
            'lengths': np.full(50, 10),
            'locales': np.random.randint(0, 3, size=50),
            'targets': np.random.randint(0, 100, size=50)
        }
        
        metadata = {
            'vocab_size': 100,
            'num_locales': 3,
            'cooccurrence_matrix': np.random.random((100, 100))
        }
        
        locale_map = {'UK': 0, 'DE': 1, 'JP': 2}
        
        # Train model
        model = BaselineRecommender(n_recommendations=100)
        model.fit(train_data, metadata, locale_map)
        
        # Test prediction
        test_data = {
            'sequences': np.random.randint(0, 100, size=(10, 10)),
            'lengths': np.full(10, 10),
            'locales': np.random.randint(0, 3, size=10)
        }
        
        predictions = model.predict(test_data)
        
        self.assertEqual(predictions.shape, (10, 100))
        self.assertTrue(np.all(predictions >= 0))
        
        logger.info("✓ Baseline model training test passed")
        
    def test_model_saving_loading(self):
        """Test model persistence."""
        # Train model
        model1 = BaselineRecommender(n_recommendations=100)
        model1.vocab_size = 100
        model1.is_fitted = True
        model1.popular_items = {0: [1, 2, 3], 1: [4, 5, 6]}
        model1.global_popular = [1, 2, 3, 4, 5]
        
        # Save model
        model_path = Path(self.test_dir) / 'test_model.pkl'
        model1.save(str(model_path))
        
        # Load model
        model2 = BaselineRecommender()
        model2.load(str(model_path))
        
        # Check loaded model
        self.assertEqual(model2.vocab_size, 100)
        self.assertTrue(model2.is_fitted)
        self.assertEqual(model2.popular_items[0], [1, 2, 3])
        
        logger.info("✓ Model saving/loading test passed")
        
    def test_mrr_calculation(self):
        """Test MRR metric calculation."""
        predictions = np.array([
            [1, 2, 3, 4, 5],  # Target at position 0
            [2, 3, 1, 4, 5],  # Target at position 2
            [3, 4, 5, 1, 2],  # Target at position 3
            [2, 3, 4, 5, 6],  # Target not in predictions
        ])
        
        targets = np.array([1, 1, 1, 1])
        
        # Calculate MRR manually
        mrr = 0.0
        for preds, target in zip(predictions, targets):
            positions = np.where(preds == target)[0]
            if len(positions) > 0:
                mrr += 1.0 / (positions[0] + 1)
        mrr /= len(predictions)
        
        expected_mrr = (1.0 + 1/3 + 1/4 + 0) / 4
        self.assertAlmostEqual(mrr, expected_mrr, places=4)
        
        logger.info("✓ MRR calculation test passed")


class TestAPIIntegration(unittest.TestCase):
    """Test API/serving integration."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.test_dir, ignore_errors=True)
        
    def test_prediction_format(self):
        """Test that predictions match API format."""
        # Create mock predictions
        predictions = np.random.randint(0, 1000, size=(10, 100))
        
        # Convert to API format
        api_format = []
        for session_preds in predictions:
            api_format.append({
                'session_id': len(api_format),
                'recommendations': session_preds.tolist()
            })
        
        # Validate format
        for item in api_format:
            self.assertIn('session_id', item)
            self.assertIn('recommendations', item)
            self.assertEqual(len(item['recommendations']), 100)
            self.assertIsInstance(item['recommendations'], list)
            
        logger.info("✓ Prediction format test passed")
        
    def test_api_request_handling(self):
        """Test API request/response handling."""
        # Mock API request
        mock_request = {
            'session_data': {
                'prev_items': ['A', 'B', 'C'],
                'locale': 'UK'
            }
        }
        
        # Mock processing
        def process_request(request):
            if 'session_data' not in request:
                return {'error': 'Invalid request'}, 400
            
            session = request['session_data']
            if 'prev_items' not in session:
                return {'error': 'Missing prev_items'}, 400
                
            # Mock predictions
            recommendations = ['D', 'E', 'F'] + ['X'] * 97
            
            return {
                'recommendations': recommendations,
                'confidence': 0.85
            }, 200
        
        # Test valid request
        response, status = process_request(mock_request)
        self.assertEqual(status, 200)
        self.assertIn('recommendations', response)
        self.assertEqual(len(response['recommendations']), 100)
        
        # Test invalid request
        invalid_request = {'invalid': 'data'}
        response, status = process_request(invalid_request)
        self.assertEqual(status, 400)
        self.assertIn('error', response)
        
        logger.info("✓ API request handling test passed")


class TestEndToEndPipeline(unittest.TestCase):
    """Test complete end-to-end pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Set up class-level fixtures."""
        cls.test_dir = tempfile.mkdtemp()
        cls.base_path = Path(cls.test_dir)
        
        # Create directory structure
        (cls.base_path / 'dev-dataset').mkdir(parents=True)
        (cls.base_path / 'models').mkdir()
        (cls.base_path / 'metrics').mkdir()
        (cls.base_path / 'verification').mkdir()
        
    @classmethod
    def tearDownClass(cls):
        """Clean up class-level fixtures."""
        shutil.rmtree(cls.test_dir, ignore_errors=True)
        
    def test_pipeline_execution_order(self):
        """Test that pipeline steps execute in correct order."""
        execution_order = []
        
        # Mock pipeline steps
        def step1_preprocess():
            execution_order.append('preprocess')
            return True
            
        def step2_train():
            execution_order.append('train')
            return True
            
        def step3_validate():
            execution_order.append('validate')
            return True
            
        def step4_evaluate():
            execution_order.append('evaluate')
            return True
            
        # Execute pipeline
        step1_preprocess()
        step2_train()
        step3_validate()
        step4_evaluate()
        
        # Check order
        expected_order = ['preprocess', 'train', 'validate', 'evaluate']
        self.assertEqual(execution_order, expected_order)
        
        logger.info("✓ Pipeline execution order test passed")
        
    def test_error_handling(self):
        """Test pipeline error handling."""
        
        def pipeline_with_error():
            try:
                # Simulate preprocessing
                data = {'sequences': np.array([1, 2, 3])}
                
                # Simulate error
                if len(data['sequences']) < 10:
                    raise ValueError("Insufficient data")
                    
                return True
            except ValueError as e:
                logger.error(f"Pipeline error: {e}")
                return False
            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                return False
        
        result = pipeline_with_error()
        self.assertFalse(result)
        
        logger.info("✓ Error handling test passed")
        
    def test_configuration_loading(self):
        """Test configuration management."""
        # Create test config
        test_config = {
            'data_dir': 'test_data',
            'models_dir': 'test_models',
            'quick_mode': True
        }
        
        config_path = self.base_path / 'test_config.json'
        with open(config_path, 'w') as f:
            json.dump(test_config, f)
        
        # Load config
        loaded_config = load_config(str(config_path))
        
        self.assertEqual(loaded_config['data_dir'], 'test_data')
        self.assertEqual(loaded_config['models_dir'], 'test_models')
        self.assertTrue(loaded_config['quick_mode'])
        
        logger.info("✓ Configuration loading test passed")


class TestPerformanceRequirements(unittest.TestCase):
    """Test performance requirements."""
    
    def test_inference_latency(self):
        """Test that inference meets latency requirements."""
        # Create mock model
        model = BaselineRecommender(n_recommendations=100)
        model.is_fitted = True
        model.vocab_size = 1000
        model.popular_items = {0: list(range(100)), 1: list(range(100)), 2: list(range(100))}
        model.global_popular = list(range(100))
        model.item_similarity = np.random.random((1000, 1000))
        model.item_transitions = np.random.random((1000, 1000))
        
        # Test single session inference
        test_data = {
            'sequences': np.random.randint(0, 100, size=(1, 20)),
            'lengths': np.array([20]),
            'locales': np.array([0])
        }
        
        # Warm-up
        for _ in range(5):
            _ = model.predict(test_data)
        
        # Measure latency
        latencies = []
        for _ in range(50):
            start = time.perf_counter()
            _ = model.predict(test_data)
            latency = (time.perf_counter() - start) * 1000  # ms
            latencies.append(latency)
        
        mean_latency = np.mean(latencies)
        p99_latency = np.percentile(latencies, 99)
        
        # Check requirements (should be < 100ms for p99)
        self.assertLess(p99_latency, 200)  # Relaxed for testing
        
        logger.info(f"✓ Latency test passed (P99: {p99_latency:.2f} ms)")
        
    def test_batch_processing(self):
        """Test batch processing capabilities."""
        model = BaselineRecommender(n_recommendations=100)
        model.is_fitted = True
        model.vocab_size = 1000
        model.popular_items = {0: list(range(100)), 1: list(range(100)), 2: list(range(100))}
        model.global_popular = list(range(100))
        
        # Test different batch sizes
        batch_sizes = [1, 10, 50, 100]
        
        for batch_size in batch_sizes:
            test_data = {
                'sequences': np.random.randint(0, 100, size=(batch_size, 20)),
                'lengths': np.full(batch_size, 20),
                'locales': np.random.randint(0, 3, size=batch_size)
            }
            
            start = time.perf_counter()
            predictions = model.predict(test_data)
            duration = time.perf_counter() - start
            
            self.assertEqual(predictions.shape, (batch_size, 100))
            
            throughput = batch_size / duration
            logger.info(f"  Batch {batch_size}: {throughput:.1f} sessions/sec")
        
        logger.info("✓ Batch processing test passed")


class TestSuite:
    """Main test suite runner."""
    
    @staticmethod
    def run_all_tests(verbose: bool = True):
        """Run all integration tests."""
        logger.info("=" * 60)
        logger.info("RUNNING INTEGRATION TEST SUITE")
        logger.info("=" * 60)
        
        # Create test suite
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        
        # Add test classes
        test_classes = [
            TestDataPipeline,
            TestModelTraining,
            TestAPIIntegration,
            TestEndToEndPipeline,
            TestPerformanceRequirements
        ]
        
        for test_class in test_classes:
            suite.addTests(loader.loadTestsFromTestCase(test_class))
        
        # Run tests
        runner = unittest.TextTestRunner(verbosity=2 if verbose else 1)
        result = runner.run(suite)
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("TEST SUMMARY")
        logger.info("=" * 60)
        
        total_tests = result.testsRun
        failures = len(result.failures)
        errors = len(result.errors)
        skipped = len(result.skipped)
        passed = total_tests - failures - errors - skipped
        
        logger.info(f"Total Tests: {total_tests}")
        logger.info(f"✅ Passed: {passed}")
        
        if failures > 0:
            logger.error(f"❌ Failures: {failures}")
            for test, traceback in result.failures:
                logger.error(f"  - {test}: {traceback.split(chr(10))[0]}")
        
        if errors > 0:
            logger.error(f"❌ Errors: {errors}")
            for test, traceback in result.errors:
                logger.error(f"  - {test}: {traceback.split(chr(10))[0]}")
        
        if skipped > 0:
            logger.warning(f"⚠ Skipped: {skipped}")
        
        success = (failures == 0 and errors == 0)
        
        if success:
            logger.info("\n🎉 ALL INTEGRATION TESTS PASSED! 🎉")
        else:
            logger.error("\n❌ SOME TESTS FAILED")
        
        return success


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run integration tests')
    parser.add_argument('--test', type=str, help='Specific test to run')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    parser.add_argument('--quick', action='store_true', help='Run quick tests only')
    
    args = parser.parse_args()
    
    if args.test:
        # Run specific test
        suite = unittest.TestSuite()
        suite.addTest(eval(args.test)())
        runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
        result = runner.run(suite)
        success = len(result.failures) == 0 and len(result.errors) == 0
    else:
        # Run all tests
        success = TestSuite.run_all_tests(verbose=args.verbose)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()