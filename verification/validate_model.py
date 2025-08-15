"""
Model validation pipeline for production readiness.
Ensures models meet all requirements before deployment.
"""

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import hashlib
import pickle

import numpy as np
import pandas as pd
import psutil
import torch

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from training.data_preprocessing import DataPreprocessor
from training.models.baseline_model import BaselineRecommender
from training.models.neural_model import NeuralRecommender, GRU4Rec

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelValidator:
    """Comprehensive model validation for production deployment."""
    
    def __init__(self, models_dir: str = "models", 
                 data_dir: str = "dev-dataset",
                 output_dir: str = "verification"):
        """
        Initialize validator.
        
        Args:
            models_dir: Directory containing trained models
            data_dir: Directory containing test data
            output_dir: Directory for validation results
        """
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        self.validation_results = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'checks': {},
            'passed': True,
            'errors': [],
            'warnings': []
        }
    
    def validate_model_files(self, model_type: str = 'baseline') -> bool:
        """
        Validate that all required model files exist.
        
        Args:
            model_type: Type of model to validate
            
        Returns:
            True if all files exist
        """
        logger.info(f"Validating {model_type} model files...")
        
        required_files = {
            'baseline': [
                '../models/baseline_model.pkl',
                '../preprocessed_data/label_encoders.pkl',
                '../preprocessed_data/product_map.pkl',
                '../preprocessed_data/locale_map.pkl'
            ],
            'neural': [
                '../models/neural_model.pth',
                '../preprocessed_data/label_encoders.pkl',
                '../preprocessed_data/product_map.pkl',
                '../preprocessed_data/locale_map.pkl'
            ],
            'ensemble': [
                '../models/baseline_model.pkl',
                '../models/neural_model.pth',
                'ensemble_config.json',
                '../preprocessed_data/label_encoders.pkl'
            ]
        }
        
        files_valid = True
        missing_files = []
        
        for file_path in required_files.get(model_type, []):
            full_path = self.models_dir / file_path
            if not full_path.exists():
                files_valid = False
                missing_files.append(str(file_path))
                self.validation_results['errors'].append(f"Missing file: {file_path}")
        
        # Check file sizes
        if files_valid:
            for file_path in required_files.get(model_type, []):
                full_path = self.models_dir / file_path
                file_size = full_path.stat().st_size
                if file_size == 0:
                    files_valid = False
                    self.validation_results['errors'].append(f"Empty file: {file_path}")
                else:
                    logger.info(f"  ✓ {file_path} ({file_size / 1024:.1f} KB)")
        
        self.validation_results['checks']['model_files'] = {
            'passed': files_valid,
            'missing_files': missing_files
        }
        
        return files_valid
    
    def validate_model_loading(self, model_type: str = 'baseline') -> bool:
        """
        Validate that models can be loaded correctly.
        
        Args:
            model_type: Type of model to validate
            
        Returns:
            True if model loads successfully
        """
        logger.info(f"Validating {model_type} model loading...")
        
        load_success = False
        
        try:
            if model_type == 'baseline':
                model = BaselineRecommender()
                model.load(str(self.models_dir / 'baseline_model.pkl'))
                
                # Check model state
                if not model.is_fitted:
                    self.validation_results['errors'].append("Baseline model not fitted")
                    return False
                
                load_success = True
                logger.info(f"  ✓ Model loaded successfully")
                logger.info(f"  ✓ Vocab size: {model.vocab_size}")
                logger.info(f"  ✓ Locales: {len(model.popular_items)}")
                
            elif model_type == 'neural':
                # Load model checkpoint
                checkpoint_path = self.models_dir / 'neural_model.pth'
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                # Validate checkpoint structure
                required_keys = ['model_state_dict', 'vocab_size', 'n_locales', 'model_config']
                for key in required_keys:
                    if key not in checkpoint:
                        self.validation_results['errors'].append(f"Missing checkpoint key: {key}")
                        return False
                
                # Try to instantiate model
                config = checkpoint['model_config']
                model = GRU4Rec(
                    vocab_size=checkpoint['vocab_size'],
                    embed_dim=config['embed_dim'],
                    hidden_dim=config['hidden_dim'],
                    n_layers=config['n_layers'],
                    n_locales=checkpoint['n_locales']
                )
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                
                load_success = True
                logger.info(f"  ✓ Neural model loaded successfully")
                logger.info(f"  ✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")
                
            elif model_type == 'ensemble':
                # Load ensemble config
                config_path = self.models_dir / 'ensemble_config.json'
                with open(config_path, 'r') as f:
                    ensemble_config = json.load(f)
                
                # Validate config
                required_keys = ['neural_weight', 'baseline_weight', 'models']
                for key in required_keys:
                    if key not in ensemble_config:
                        self.validation_results['errors'].append(f"Missing ensemble config: {key}")
                        return False
                
                # Check weights sum to 1
                weight_sum = ensemble_config['neural_weight'] + ensemble_config['baseline_weight']
                if abs(weight_sum - 1.0) > 0.001:
                    self.validation_results['warnings'].append(f"Ensemble weights sum to {weight_sum}, not 1.0")
                
                load_success = True
                logger.info(f"  ✓ Ensemble config loaded successfully")
                
        except Exception as e:
            self.validation_results['errors'].append(f"Model loading failed: {str(e)}")
            logger.error(f"  ✗ Failed to load model: {e}")
            traceback.print_exc()
            
        self.validation_results['checks']['model_loading'] = {
            'passed': load_success
        }
        
        return load_success
    
    def validate_inference(self, model_type: str = 'baseline', 
                          n_samples: int = 10) -> bool:
        """
        Validate model inference with sample data.
        
        Args:
            model_type: Type of model to validate
            n_samples: Number of samples to test
            
        Returns:
            True if inference works correctly
        """
        logger.info(f"Validating {model_type} model inference...")
        
        inference_valid = False
        
        try:
            # Create synthetic test data
            test_data = {
                'sequences': np.random.randint(1, 100, size=(n_samples, 20)),
                'lengths': np.random.randint(5, 20, size=n_samples),
                'locales': np.random.randint(0, 3, size=n_samples)
            }
            
            if model_type == 'baseline':
                model = BaselineRecommender()
                model.load(str(self.models_dir / 'baseline_model.pkl'))
                
                # Run inference
                predictions = model.predict(test_data)
                
                # Validate predictions
                if predictions.shape != (n_samples, 100):
                    self.validation_results['errors'].append(
                        f"Invalid prediction shape: {predictions.shape}"
                    )
                    return False
                
                # Check for valid item IDs (non-negative)
                if np.any(predictions < 0):
                    self.validation_results['errors'].append("Negative item IDs in predictions")
                    return False
                
                # Check for duplicates in each session
                for i, preds in enumerate(predictions):
                    if len(np.unique(preds)) != 100:
                        self.validation_results['warnings'].append(
                            f"Session {i} has duplicate predictions"
                        )
                
                inference_valid = True
                logger.info(f"  ✓ Generated {predictions.shape} predictions")
                
            elif model_type == 'neural':
                # Load preprocessor for vocab size
                preprocessor = DataPreprocessor(str(self.data_dir))
                preprocessor.load_preprocessed_data("preprocessed_data")
                
                # Load model
                checkpoint = torch.load(
                    self.models_dir / 'neural_model.pth',
                    map_location='cpu'
                )
                
                model = NeuralRecommender(
                    vocab_size=checkpoint['vocab_size'],
                    n_locales=checkpoint['n_locales']
                )
                model.model.load_state_dict(checkpoint['model_state_dict'])
                
                # Run inference
                predictions = model.predict(test_data)
                
                # Validate predictions
                if predictions.shape != (n_samples, 100):
                    self.validation_results['errors'].append(
                        f"Invalid prediction shape: {predictions.shape}"
                    )
                    return False
                
                inference_valid = True
                logger.info(f"  ✓ Neural inference successful")
                
        except Exception as e:
            self.validation_results['errors'].append(f"Inference failed: {str(e)}")
            logger.error(f"  ✗ Inference failed: {e}")
            traceback.print_exc()
            
        self.validation_results['checks']['inference'] = {
            'passed': inference_valid
        }
        
        return inference_valid
    
    def validate_performance(self, model_type: str = 'baseline',
                           latency_threshold_ms: float = 100) -> bool:
        """
        Validate model performance metrics.
        
        Args:
            model_type: Type of model to validate
            latency_threshold_ms: Maximum acceptable latency in milliseconds
            
        Returns:
            True if performance meets requirements
        """
        logger.info(f"Validating {model_type} model performance...")
        
        performance_valid = True
        performance_metrics = {}
        
        try:
            # Load model
            if model_type == 'baseline':
                model = BaselineRecommender()
                model.load(str(self.models_dir / 'baseline_model.pkl'))
            else:
                # Simplified for baseline only
                logger.warning("Performance validation only implemented for baseline")
                return True
            
            # Test single session latency
            single_session = {
                'sequences': np.array([[1, 2, 3, 4, 5, 0, 0, 0, 0, 0]]),
                'lengths': np.array([5]),
                'locales': np.array([0])
            }
            
            # Warm-up
            for _ in range(10):
                _ = model.predict(single_session)
            
            # Measure latency
            latencies = []
            for _ in range(100):
                start_time = time.perf_counter()
                _ = model.predict(single_session)
                latency_ms = (time.perf_counter() - start_time) * 1000
                latencies.append(latency_ms)
            
            mean_latency = np.mean(latencies)
            p95_latency = np.percentile(latencies, 95)
            p99_latency = np.percentile(latencies, 99)
            
            performance_metrics = {
                'mean_latency_ms': mean_latency,
                'p95_latency_ms': p95_latency,
                'p99_latency_ms': p99_latency
            }
            
            logger.info(f"  ✓ Mean latency: {mean_latency:.2f} ms")
            logger.info(f"  ✓ P95 latency: {p95_latency:.2f} ms")
            logger.info(f"  ✓ P99 latency: {p99_latency:.2f} ms")
            
            # Check against threshold
            if p99_latency > latency_threshold_ms:
                performance_valid = False
                self.validation_results['warnings'].append(
                    f"P99 latency ({p99_latency:.2f} ms) exceeds threshold ({latency_threshold_ms} ms)"
                )
            
            # Test batch performance
            batch_sizes = [1, 10, 50, 100]
            for batch_size in batch_sizes:
                batch_data = {
                    'sequences': np.random.randint(1, 100, size=(batch_size, 20)),
                    'lengths': np.full(batch_size, 20),
                    'locales': np.random.randint(0, 3, size=batch_size)
                }
                
                start_time = time.perf_counter()
                _ = model.predict(batch_data)
                batch_time = (time.perf_counter() - start_time) * 1000
                
                performance_metrics[f'batch_{batch_size}_ms'] = batch_time
                logger.info(f"  ✓ Batch size {batch_size}: {batch_time:.2f} ms")
            
        except Exception as e:
            performance_valid = False
            self.validation_results['errors'].append(f"Performance test failed: {str(e)}")
            logger.error(f"  ✗ Performance test failed: {e}")
            
        self.validation_results['checks']['performance'] = {
            'passed': performance_valid,
            'metrics': performance_metrics
        }
        
        return performance_valid
    
    def validate_memory_usage(self, model_type: str = 'baseline',
                            memory_limit_mb: float = 1000) -> bool:
        """
        Validate model memory usage.
        
        Args:
            model_type: Type of model to validate
            memory_limit_mb: Maximum memory usage in MB
            
        Returns:
            True if memory usage is acceptable
        """
        logger.info(f"Validating {model_type} model memory usage...")
        
        memory_valid = True
        memory_metrics = {}
        
        try:
            # Get baseline memory
            process = psutil.Process()
            baseline_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            # Load model
            if model_type == 'baseline':
                model = BaselineRecommender()
                model.load(str(self.models_dir / 'baseline_model.pkl'))
            elif model_type == 'neural':
                checkpoint = torch.load(
                    self.models_dir / 'neural_model.pth',
                    map_location='cpu'
                )
                model = GRU4Rec(
                    vocab_size=checkpoint['vocab_size'],
                    embed_dim=checkpoint['model_config']['embed_dim'],
                    hidden_dim=checkpoint['model_config']['hidden_dim'],
                    n_layers=checkpoint['model_config']['n_layers'],
                    n_locales=checkpoint['n_locales']
                )
                model.load_state_dict(checkpoint['model_state_dict'])
            
            # Get memory after loading
            loaded_memory = process.memory_info().rss / 1024 / 1024
            model_memory = loaded_memory - baseline_memory
            
            memory_metrics = {
                'baseline_memory_mb': baseline_memory,
                'loaded_memory_mb': loaded_memory,
                'model_memory_mb': model_memory
            }
            
            logger.info(f"  ✓ Model memory usage: {model_memory:.2f} MB")
            
            # Check against limit
            if model_memory > memory_limit_mb:
                memory_valid = False
                self.validation_results['warnings'].append(
                    f"Model memory ({model_memory:.2f} MB) exceeds limit ({memory_limit_mb} MB)"
                )
            
            # Test memory during inference
            test_data = {
                'sequences': np.random.randint(1, 100, size=(100, 20)),
                'lengths': np.full(100, 20),
                'locales': np.random.randint(0, 3, size=100)
            }
            
            if model_type == 'baseline':
                _ = model.predict(test_data)
            
            inference_memory = process.memory_info().rss / 1024 / 1024
            inference_increase = inference_memory - loaded_memory
            
            memory_metrics['inference_memory_mb'] = inference_memory
            memory_metrics['inference_increase_mb'] = inference_increase
            
            logger.info(f"  ✓ Inference memory increase: {inference_increase:.2f} MB")
            
        except Exception as e:
            memory_valid = False
            self.validation_results['errors'].append(f"Memory test failed: {str(e)}")
            logger.error(f"  ✗ Memory test failed: {e}")
            
        self.validation_results['checks']['memory'] = {
            'passed': memory_valid,
            'metrics': memory_metrics
        }
        
        return memory_valid
    
    def validate_reproducibility(self, model_type: str = 'baseline') -> bool:
        """
        Validate that model produces consistent results.
        
        Args:
            model_type: Type of model to validate
            
        Returns:
            True if results are reproducible
        """
        logger.info(f"Validating {model_type} model reproducibility...")
        
        reproducible = True
        
        try:
            # Load model
            if model_type == 'baseline':
                model = BaselineRecommender()
                model.load(str(self.models_dir / 'baseline_model.pkl'))
            else:
                logger.warning("Reproducibility check only implemented for baseline")
                return True
            
            # Create test data
            test_data = {
                'sequences': np.array([[1, 2, 3, 4, 5, 0, 0, 0, 0, 0]]),
                'lengths': np.array([5]),
                'locales': np.array([0])
            }
            
            # Get predictions multiple times
            predictions_list = []
            for i in range(3):
                preds = model.predict(test_data)
                predictions_list.append(preds)
            
            # Check if all predictions are identical
            for i in range(1, len(predictions_list)):
                if not np.array_equal(predictions_list[0], predictions_list[i]):
                    reproducible = False
                    self.validation_results['errors'].append(
                        f"Non-deterministic predictions detected"
                    )
                    break
            
            if reproducible:
                logger.info(f"  ✓ Model produces consistent results")
            
        except Exception as e:
            reproducible = False
            self.validation_results['errors'].append(f"Reproducibility test failed: {str(e)}")
            logger.error(f"  ✗ Reproducibility test failed: {e}")
            
        self.validation_results['checks']['reproducibility'] = {
            'passed': reproducible
        }
        
        return reproducible
    
    def validate_output_format(self, model_type: str = 'baseline') -> bool:
        """
        Validate that model output meets challenge requirements.
        
        Args:
            model_type: Type of model to validate
            
        Returns:
            True if output format is correct
        """
        logger.info(f"Validating {model_type} output format...")
        
        format_valid = True
        
        try:
            # Check if predictions file exists
            predictions_file = self.models_dir / f'predictions_{model_type}.parquet'
            
            if not predictions_file.exists():
                self.validation_results['warnings'].append(
                    f"Predictions file not found: {predictions_file}"
                )
                # Try to generate predictions
                logger.info("  ! Predictions file not found, skipping format check")
                return True
            
            # Load predictions
            predictions_df = pd.read_parquet(predictions_file)
            
            # Validate structure
            if 'next_item' not in predictions_df.columns:
                format_valid = False
                self.validation_results['errors'].append("Missing 'next_item' column")
            
            # Check each row
            for idx, row in predictions_df.iterrows():
                items = row['next_item']
                
                # Parse if string
                if isinstance(items, str):
                    import ast
                    items = ast.literal_eval(items)
                
                # Check length
                if len(items) != 100:
                    format_valid = False
                    self.validation_results['errors'].append(
                        f"Row {idx}: Expected 100 items, got {len(items)}"
                    )
                    break
                
                # Check for duplicates
                if len(set(items)) != len(items):
                    self.validation_results['warnings'].append(
                        f"Row {idx}: Contains duplicate items"
                    )
            
            if format_valid:
                logger.info(f"  ✓ Output format is valid")
                logger.info(f"  ✓ {len(predictions_df)} sessions with predictions")
            
        except Exception as e:
            format_valid = False
            self.validation_results['errors'].append(f"Format validation failed: {str(e)}")
            logger.error(f"  ✗ Format validation failed: {e}")
            
        self.validation_results['checks']['output_format'] = {
            'passed': format_valid
        }
        
        return format_valid
    
    def validate_model_versioning(self, model_type: str = 'baseline') -> bool:
        """
        Validate model versioning and metadata.
        
        Args:
            model_type: Type of model to validate
            
        Returns:
            True if versioning is properly set up
        """
        logger.info(f"Validating {model_type} model versioning...")
        
        versioning_valid = True
        version_info = {}
        
        try:
            # Check for metrics files
            metrics_file = self.models_dir.parent / 'metrics' / f'{model_type}_metrics.json'
            
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                
                # Extract version info
                version_info['training_time'] = metrics.get('training_time', 'unknown')
                version_info['validation_mrr'] = metrics.get('validation_mrr', 'unknown')
                
                logger.info(f"  ✓ Model metrics found")
                logger.info(f"  ✓ Validation MRR: {version_info['validation_mrr']}")
            else:
                self.validation_results['warnings'].append(
                    f"Metrics file not found: {metrics_file}"
                )
            
            # Calculate model checksum
            model_file = self.models_dir / f'{model_type}_model.pkl'
            if model_type == 'neural':
                model_file = self.models_dir / 'neural_model.pth'
            
            if model_file.exists():
                with open(model_file, 'rb') as f:
                    model_hash = hashlib.md5(f.read()).hexdigest()
                version_info['model_hash'] = model_hash
                logger.info(f"  ✓ Model hash: {model_hash[:8]}...")
            
        except Exception as e:
            versioning_valid = False
            self.validation_results['errors'].append(f"Versioning check failed: {str(e)}")
            logger.error(f"  ✗ Versioning check failed: {e}")
            
        self.validation_results['checks']['versioning'] = {
            'passed': versioning_valid,
            'version_info': version_info
        }
        
        return versioning_valid
    
    def run_all_validations(self, model_type: str = 'baseline') -> bool:
        """
        Run all validation checks.
        
        Args:
            model_type: Type of model to validate
            
        Returns:
            True if all validations pass
        """
        logger.info("=" * 60)
        logger.info(f"RUNNING FULL VALIDATION SUITE FOR {model_type.upper()} MODEL")
        logger.info("=" * 60)
        
        all_passed = True
        
        # Run all validation checks
        checks = [
            ('Model Files', self.validate_model_files, model_type),
            ('Model Loading', self.validate_model_loading, model_type),
            ('Inference', self.validate_inference, model_type),
            ('Performance', self.validate_performance, model_type),
            ('Memory Usage', self.validate_memory_usage, model_type),
            ('Reproducibility', self.validate_reproducibility, model_type),
            ('Output Format', self.validate_output_format, model_type),
            ('Versioning', self.validate_model_versioning, model_type)
        ]
        
        for check_name, check_func, arg in checks:
            logger.info(f"\n{check_name} Check:")
            logger.info("-" * 40)
            
            try:
                passed = check_func(arg)
                if not passed:
                    all_passed = False
                    logger.warning(f"  ⚠ {check_name} check failed")
            except Exception as e:
                all_passed = False
                logger.error(f"  ✗ {check_name} check crashed: {e}")
                self.validation_results['errors'].append(f"{check_name} crashed: {str(e)}")
        
        # Update overall status
        self.validation_results['passed'] = all_passed
        self.validation_results['model_type'] = model_type
        
        # Generate report
        self.generate_validation_report()
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 60)
        
        if all_passed:
            logger.info("✅ ALL VALIDATION CHECKS PASSED")
        else:
            logger.error("❌ SOME VALIDATION CHECKS FAILED")
            
        if self.validation_results['errors']:
            logger.error(f"\nErrors ({len(self.validation_results['errors'])}):")
            for error in self.validation_results['errors'][:5]:
                logger.error(f"  - {error}")
                
        if self.validation_results['warnings']:
            logger.warning(f"\nWarnings ({len(self.validation_results['warnings'])}):")
            for warning in self.validation_results['warnings'][:5]:
                logger.warning(f"  - {warning}")
        
        return all_passed
    
    def generate_validation_report(self):
        """Generate validation report."""
        report_path = self.output_dir / 'validation_report.json'
        
        with open(report_path, 'w') as f:
            json.dump(self.validation_results, f, indent=2)
        
        logger.info(f"\nValidation report saved to: {report_path}")
        
        # Also generate markdown report
        md_path = self.output_dir / 'validation_report.md'
        
        with open(md_path, 'w') as f:
            f.write("# Model Validation Report\n\n")
            f.write(f"**Model Type**: {self.validation_results.get('model_type', 'unknown')}\n")
            f.write(f"**Timestamp**: {self.validation_results['timestamp']}\n")
            f.write(f"**Overall Status**: {'✅ PASSED' if self.validation_results['passed'] else '❌ FAILED'}\n\n")
            
            f.write("## Validation Checks\n\n")
            f.write("| Check | Status | Details |\n")
            f.write("|-------|--------|----------|\n")
            
            for check_name, check_result in self.validation_results['checks'].items():
                status = '✅' if check_result.get('passed', False) else '❌'
                details = ''
                
                if 'metrics' in check_result:
                    metrics = check_result['metrics']
                    if 'mean_latency_ms' in metrics:
                        details = f"{metrics['mean_latency_ms']:.2f} ms"
                    elif 'model_memory_mb' in metrics:
                        details = f"{metrics['model_memory_mb']:.2f} MB"
                
                f.write(f"| {check_name.replace('_', ' ').title()} | {status} | {details} |\n")
            
            if self.validation_results['errors']:
                f.write(f"\n## Errors ({len(self.validation_results['errors'])})\n\n")
                for error in self.validation_results['errors']:
                    f.write(f"- {error}\n")
            
            if self.validation_results['warnings']:
                f.write(f"\n## Warnings ({len(self.validation_results['warnings'])})\n\n")
                for warning in self.validation_results['warnings']:
                    f.write(f"- {warning}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Validate recommendation model')
    parser.add_argument('--model-type', type=str, default='baseline',
                       choices=['baseline', 'neural', 'ensemble'],
                       help='Type of model to validate')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Directory containing models')
    parser.add_argument('--data-dir', type=str, default='dev-dataset',
                       help='Directory containing test data')
    parser.add_argument('--output-dir', type=str, default='verification',
                       help='Directory for validation results')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick validation (skip performance tests)')
    
    args = parser.parse_args()
    
    # Initialize validator
    validator = ModelValidator(
        models_dir=args.models_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir
    )
    
    # Run validations
    if args.quick:
        logger.info("Running quick validation (skipping performance tests)...")
        # Run only essential checks
        passed = True
        passed &= validator.validate_model_files(args.model_type)
        passed &= validator.validate_model_loading(args.model_type)
        passed &= validator.validate_inference(args.model_type)
        passed &= validator.validate_output_format(args.model_type)
        
        validator.validation_results['passed'] = passed
        validator.validation_results['model_type'] = args.model_type
        validator.generate_validation_report()
        
        if passed:
            logger.info("✅ Quick validation PASSED")
            sys.exit(0)
        else:
            logger.error("❌ Quick validation FAILED")
            sys.exit(1)
    else:
        # Run full validation
        passed = validator.run_all_validations(args.model_type)
        
        # Exit with appropriate code
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()