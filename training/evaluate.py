"""
Evaluation script for recommendation models.
Calculates MRR and other metrics, validates predictions format.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict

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

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


class ModelEvaluator:
    """Comprehensive evaluation of recommendation models."""
    
    def __init__(self, data_dir: str = "dev-dataset", 
                 models_dir: str = "models",
                 output_dir: str = "evaluation"):
        """
        Initialize evaluator.
        
        Args:
            data_dir: Path to dataset directory
            models_dir: Path to models directory
            output_dir: Path to save evaluation results
        """
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        self.preprocessor = None
        self.ground_truth = None
        self.predictions = None
        
    def load_ground_truth(self, phase: str = "phase1") -> pd.DataFrame:
        """
        Load ground truth data for evaluation.
        
        Args:
            phase: Phase to evaluate ('phase1' or 'phase2')
            
        Returns:
            DataFrame with ground truth
        """
        gt_path = self.data_dir / "ground_truth" / phase / "gt_task1.csv"
        
        if not gt_path.exists():
            logger.warning(f"Ground truth file not found: {gt_path}")
            return None
        
        logger.info(f"Loading ground truth from {gt_path}")
        ground_truth = pd.read_csv(gt_path)
        
        return ground_truth
    
    def load_predictions(self, prediction_file: str) -> pd.DataFrame:
        """
        Load and validate predictions.
        
        Args:
            prediction_file: Path to predictions file (parquet or csv)
            
        Returns:
            DataFrame with predictions
        """
        pred_path = Path(prediction_file)
        
        if not pred_path.exists():
            pred_path = self.models_dir / prediction_file
        
        if not pred_path.exists():
            raise FileNotFoundError(f"Predictions file not found: {prediction_file}")
        
        logger.info(f"Loading predictions from {pred_path}")
        
        if pred_path.suffix == '.parquet':
            predictions = pd.read_parquet(pred_path)
        else:
            predictions = pd.read_csv(pred_path)
        
        return predictions
    
    def validate_predictions_format(self, predictions: pd.DataFrame) -> Dict:
        """
        Validate that predictions meet challenge requirements.
        
        Args:
            predictions: DataFrame with predictions
            
        Returns:
            Validation results dictionary
        """
        logger.info("Validating predictions format...")
        
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Check required column
        if 'next_item' not in predictions.columns:
            validation_results['valid'] = False
            validation_results['errors'].append("Missing 'next_item' column")
            return validation_results
        
        # Check number of predictions per session
        for idx, row in predictions.iterrows():
            items = row['next_item']
            
            # Handle different formats (list or string representation)
            if isinstance(items, str):
                try:
                    import ast
                    items = ast.literal_eval(items)
                except:
                    validation_results['errors'].append(f"Row {idx}: Invalid list format")
                    validation_results['valid'] = False
                    continue
            
            # Check length
            if len(items) != 100:
                validation_results['errors'].append(
                    f"Row {idx}: Expected 100 predictions, got {len(items)}"
                )
                validation_results['valid'] = False
            
            # Check for duplicates
            if len(items) != len(set(items)):
                validation_results['warnings'].append(
                    f"Row {idx}: Contains duplicate predictions"
                )
            
            # Check for empty predictions
            if any(item == '' or item is None for item in items):
                validation_results['warnings'].append(
                    f"Row {idx}: Contains empty predictions"
                )
        
        # Summary
        if validation_results['valid']:
            logger.info("✓ Predictions format is valid")
        else:
            logger.error("✗ Predictions format is invalid")
            for error in validation_results['errors']:
                logger.error(f"  - {error}")
        
        if validation_results['warnings']:
            for warning in validation_results['warnings']:
                logger.warning(f"  - {warning}")
        
        return validation_results
    
    def calculate_mrr(self, predictions: pd.DataFrame, 
                     ground_truth: pd.DataFrame) -> Tuple[float, Dict]:
        """
        Calculate Mean Reciprocal Rank and detailed metrics.
        
        Args:
            predictions: DataFrame with predictions
            ground_truth: DataFrame with ground truth
            
        Returns:
            Tuple of (MRR score, detailed metrics)
        """
        logger.info("Calculating MRR...")
        
        if ground_truth is None or len(ground_truth) == 0:
            logger.warning("No ground truth available for MRR calculation")
            return 0.0, {}
        
        # Check what columns are available
        logger.info(f"Ground truth columns: {ground_truth.columns.tolist()}")
        logger.info(f"Ground truth shape: {ground_truth.shape}")
        logger.info(f"Predictions shape: {predictions.shape}")
        
        # Ensure both dataframes are aligned by index
        ground_truth = ground_truth.reset_index(drop=True)
        predictions = predictions.reset_index(drop=True)
        
        # Check if we have the same number of rows
        min_len = min(len(predictions), len(ground_truth))
        if len(predictions) != len(ground_truth):
            logger.warning(f"Length mismatch: predictions={len(predictions)}, ground_truth={len(ground_truth)}")
            logger.warning(f"Using first {min_len} rows for evaluation")
            predictions = predictions.iloc[:min_len]
            ground_truth = ground_truth.iloc[:min_len]
        
        # Calculate reciprocal ranks
        reciprocal_ranks = []
        hits_at_k = defaultdict(int)
        position_distribution = []
        
        for idx in range(min_len):
            pred_items = predictions.iloc[idx]['next_item']
            true_item = ground_truth.iloc[idx]['next_item']
            
            # Handle string representation of list
            if isinstance(pred_items, str):
                import ast
                try:
                    pred_items = ast.literal_eval(pred_items)
                except:
                    logger.warning(f"Row {idx}: Could not parse predictions")
                    reciprocal_ranks.append(0.0)
                    position_distribution.append(-1)
                    continue
            
            # Ensure pred_items is a list
            if not isinstance(pred_items, list):
                pred_items = list(pred_items) if hasattr(pred_items, '__iter__') else [pred_items]
            
            # Find position of true item in predictions
            try:
                position = pred_items.index(true_item)
                reciprocal_rank = 1.0 / (position + 1)
                reciprocal_ranks.append(reciprocal_rank)
                position_distribution.append(position)
                
                # Track hits@k
                for k in [1, 5, 10, 20, 50, 100]:
                    if position < k:
                        hits_at_k[k] += 1
            except (ValueError, AttributeError):
                # True item not in predictions
                reciprocal_ranks.append(0.0)
                position_distribution.append(-1)
        
        # Calculate metrics
        mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
        n_evaluated = len(reciprocal_ranks)
        
        detailed_metrics = {
            'mrr': mrr,
            'n_evaluated': n_evaluated,
            'n_hits': sum(1 for r in reciprocal_ranks if r > 0),
            'hit_rate': sum(1 for r in reciprocal_ranks if r > 0) / n_evaluated if n_evaluated > 0 else 0,
            'reciprocal_ranks': reciprocal_ranks,
            'position_distribution': position_distribution
        }
        
        # Add hits@k metrics
        for k in [1, 5, 10, 20, 50, 100]:
            detailed_metrics[f'hits@{k}'] = hits_at_k[k]
            detailed_metrics[f'recall@{k}'] = hits_at_k[k] / n_evaluated if n_evaluated > 0 else 0
        
        logger.info(f"MRR@100: {mrr:.4f}")
        logger.info(f"Hit Rate: {detailed_metrics['hit_rate']:.4f}")
        logger.info(f"Recall@1: {detailed_metrics['recall@1']:.4f}")
        logger.info(f"Recall@5: {detailed_metrics['recall@5']:.4f}")
        logger.info(f"Recall@10: {detailed_metrics['recall@10']:.4f}")
        
        return mrr, detailed_metrics
    
    def analyze_predictions(self, predictions: pd.DataFrame, 
                           preprocessor: DataPreprocessor) -> Dict:
        """
        Analyze prediction patterns and diversity.
        
        Args:
            predictions: DataFrame with predictions
            preprocessor: Data preprocessor with encoders
            
        Returns:
            Analysis results
        """
        logger.info("Analyzing prediction patterns...")
        
        # Collect all predicted items
        all_predictions = []
        for _, row in predictions.iterrows():
            items = row['next_item']
            if isinstance(items, str):
                import ast
                items = ast.literal_eval(items)
            all_predictions.extend(items)
        
        # Calculate diversity metrics
        item_counts = Counter(all_predictions)
        unique_items = len(item_counts)
        total_predictions = len(all_predictions)
        
        # Coverage: what percentage of catalog is recommended
        if preprocessor and 'product' in preprocessor.label_encoders:
            catalog_size = len(preprocessor.label_encoders['product'].classes_)
            coverage = unique_items / catalog_size
        else:
            coverage = 0
        
        # Gini coefficient for recommendation distribution
        sorted_counts = sorted(item_counts.values())
        n = len(sorted_counts)
        if n > 0:
            cumsum = np.cumsum(sorted_counts)
            gini = (2 * np.sum((np.arange(1, n+1)) * sorted_counts)) / (n * cumsum[-1]) - (n + 1) / n
        else:
            gini = 0
        
        # Top items concentration
        top_10_items = [item for item, _ in item_counts.most_common(10)]
        top_10_count = sum(count for item, count in item_counts.most_common(10))
        top_10_concentration = top_10_count / total_predictions
        
        analysis = {
            'unique_items_recommended': unique_items,
            'total_predictions': total_predictions,
            'catalog_coverage': coverage,
            'gini_coefficient': gini,
            'top_10_concentration': top_10_concentration,
            'most_common_items': item_counts.most_common(20),
            'prediction_diversity': unique_items / (len(predictions) * 100)  # per session
        }
        
        logger.info(f"Unique items recommended: {unique_items}")
        logger.info(f"Catalog coverage: {coverage:.2%}")
        logger.info(f"Gini coefficient: {gini:.4f}")
        logger.info(f"Top-10 concentration: {top_10_concentration:.2%}")
        
        return analysis
    
    def evaluate_latency(self, model_type: str = 'baseline', 
                        n_samples: int = 100) -> Dict:
        """
        Evaluate model inference latency.
        
        Args:
            model_type: Type of model to evaluate
            n_samples: Number of samples for latency testing
            
        Returns:
            Latency metrics
        """
        logger.info(f"Evaluating {model_type} model latency...")
        
        # Load preprocessor and test data
        preprocessor = DataPreprocessor(str(self.data_dir))
        preprocessor.load_preprocessed_data("preprocessed_data")
        
        # Create synthetic test data
        test_sessions = {
            'sequences': np.random.randint(1, 100, size=(n_samples, 20)),
            'lengths': np.full(n_samples, 20),
            'locales': np.random.randint(0, 3, size=n_samples)
        }
        
        latencies = []
        
        if model_type == 'baseline':
            model = BaselineRecommender()
            model_path = self.models_dir / 'baseline_model.pkl'
            
            if model_path.exists():
                model.load(str(model_path))
                
                # Warm-up
                _ = model.predict(test_sessions)
                
                # Measure latency
                for i in range(n_samples):
                    single_session = {
                        k: v[i:i+1] for k, v in test_sessions.items()
                    }
                    
                    start_time = time.perf_counter()
                    _ = model.predict(single_session)
                    latency = (time.perf_counter() - start_time) * 1000  # ms
                    latencies.append(latency)
        
        if latencies:
            latency_metrics = {
                'mean_latency_ms': np.mean(latencies),
                'median_latency_ms': np.median(latencies),
                'p95_latency_ms': np.percentile(latencies, 95),
                'p99_latency_ms': np.percentile(latencies, 99),
                'min_latency_ms': np.min(latencies),
                'max_latency_ms': np.max(latencies)
            }
            
            logger.info(f"Mean latency: {latency_metrics['mean_latency_ms']:.2f} ms")
            logger.info(f"P95 latency: {latency_metrics['p95_latency_ms']:.2f} ms")
            logger.info(f"P99 latency: {latency_metrics['p99_latency_ms']:.2f} ms")
        else:
            latency_metrics = {}
            logger.warning("Could not measure latency")
        
        return latency_metrics
    
    def generate_plots(self, metrics: Dict):
        """
        Generate visualization plots for evaluation metrics.
        
        Args:
            metrics: Dictionary with evaluation metrics
        """
        logger.info("Generating evaluation plots...")
        
        # Create plots directory
        plots_dir = self.output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # 1. Position distribution plot
        if 'position_distribution' in metrics:
            positions = [p for p in metrics['position_distribution'] if p >= 0]
            if positions:
                plt.figure(figsize=(10, 6))
                plt.hist(positions, bins=50, edgecolor='black', alpha=0.7)
                plt.xlabel('Rank Position')
                plt.ylabel('Frequency')
                plt.title('Distribution of Correct Item Positions in Predictions')
                plt.axvline(x=np.median(positions), color='red', 
                           linestyle='--', label=f'Median: {np.median(positions):.0f}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(plots_dir / 'position_distribution.png', dpi=100)
                plt.close()
        
        # 2. Recall@K curve
        recall_at_k = []
        k_values = []
        for k in [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
            if f'recall@{k}' in metrics:
                recall_at_k.append(metrics[f'recall@{k}'])
                k_values.append(k)
        
        if recall_at_k:
            plt.figure(figsize=(10, 6))
            plt.plot(k_values, recall_at_k, marker='o', linewidth=2, markersize=8)
            plt.xlabel('K')
            plt.ylabel('Recall@K')
            plt.title('Recall at Different K Values')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / 'recall_curve.png', dpi=100)
            plt.close()
        
        # 3. Top recommended items
        if 'most_common_items' in metrics.get('analysis', {}):
            items = metrics['analysis']['most_common_items'][:15]
            items_list = [str(item)[:20] for item, _ in items]
            counts = [count for _, count in items]
            
            plt.figure(figsize=(12, 6))
            plt.barh(range(len(items_list)), counts)
            plt.yticks(range(len(items_list)), items_list)
            plt.xlabel('Frequency')
            plt.ylabel('Item ID')
            plt.title('Top 15 Most Frequently Recommended Items')
            plt.tight_layout()
            plt.savefig(plots_dir / 'top_items.png', dpi=100)
            plt.close()
        
        logger.info(f"Plots saved to {plots_dir}")
    
    def generate_report(self, all_metrics: Dict):
        """
        Generate comprehensive evaluation report.
        
        Args:
            all_metrics: Dictionary with all evaluation metrics
        """
        logger.info("Generating evaluation report...")
        
        report_path = self.output_dir / "evaluation_report.md"
        
        with open(report_path, 'w') as f:
            f.write("# Model Evaluation Report\n\n")
            f.write(f"Generated at: {pd.Timestamp.now()}\n\n")
            
            # Executive Summary
            f.write("## Executive Summary\n\n")
            if 'mrr' in all_metrics:
                f.write(f"- **MRR@100**: {all_metrics['mrr']:.4f}\n")
                f.write(f"- **Hit Rate**: {all_metrics.get('hit_rate', 0):.2%}\n")
                f.write(f"- **Recall@10**: {all_metrics.get('recall@10', 0):.2%}\n")
            
            # Format Validation
            f.write("\n## Format Validation\n\n")
            if 'validation' in all_metrics:
                val = all_metrics['validation']
                f.write(f"- **Valid Format**: {'✓' if val['valid'] else '✗'}\n")
                if val['errors']:
                    f.write(f"- **Errors**: {len(val['errors'])}\n")
                if val['warnings']:
                    f.write(f"- **Warnings**: {len(val['warnings'])}\n")
            
            # Performance Metrics
            f.write("\n## Performance Metrics\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            
            metrics_to_show = [
                ('MRR@100', 'mrr'),
                ('Hit Rate', 'hit_rate'),
                ('Recall@1', 'recall@1'),
                ('Recall@5', 'recall@5'),
                ('Recall@10', 'recall@10'),
                ('Recall@20', 'recall@20'),
                ('Recall@50', 'recall@50'),
                ('Recall@100', 'recall@100')
            ]
            
            for name, key in metrics_to_show:
                if key in all_metrics:
                    value = all_metrics[key]
                    f.write(f"| {name} | {value:.4f} |\n")
            
            # Diversity Analysis
            if 'analysis' in all_metrics:
                f.write("\n## Diversity Analysis\n\n")
                analysis = all_metrics['analysis']
                f.write(f"- **Unique Items**: {analysis.get('unique_items_recommended', 0):,}\n")
                f.write(f"- **Catalog Coverage**: {analysis.get('catalog_coverage', 0):.2%}\n")
                f.write(f"- **Gini Coefficient**: {analysis.get('gini_coefficient', 0):.4f}\n")
                f.write(f"- **Top-10 Concentration**: {analysis.get('top_10_concentration', 0):.2%}\n")
            
            # Latency Metrics
            if 'latency' in all_metrics:
                f.write("\n## Latency Performance\n\n")
                latency = all_metrics['latency']
                f.write(f"- **Mean Latency**: {latency.get('mean_latency_ms', 0):.2f} ms\n")
                f.write(f"- **P95 Latency**: {latency.get('p95_latency_ms', 0):.2f} ms\n")
                f.write(f"- **P99 Latency**: {latency.get('p99_latency_ms', 0):.2f} ms\n")
            
            f.write("\n## Plots\n\n")
            f.write("See the `plots/` directory for visualizations.\n")
        
        logger.info(f"Report saved to {report_path}")
    
    def run_full_evaluation(self, prediction_file: str, 
                           model_type: str = 'baseline'):
        """
        Run complete evaluation pipeline.
        
        Args:
            prediction_file: Path to predictions file
            model_type: Type of model being evaluated
        """
        logger.info("=" * 50)
        logger.info("STARTING FULL EVALUATION")
        logger.info("=" * 50)
        
        all_metrics = {}
        
        # Load predictions
        predictions = self.load_predictions(prediction_file)
        
        # Validate format
        validation_results = self.validate_predictions_format(predictions)
        all_metrics['validation'] = validation_results
        
        # Load ground truth if available
        ground_truth = self.load_ground_truth()
        
        # Calculate MRR if ground truth exists
        if ground_truth is not None:
            mrr, detailed_metrics = self.calculate_mrr(predictions, ground_truth)
            all_metrics.update(detailed_metrics)
        
        # Load preprocessor for analysis
        try:
            preprocessor = DataPreprocessor(str(self.data_dir))
            preprocessor.load_preprocessed_data("preprocessed_data")
            
            # Analyze predictions
            analysis = self.analyze_predictions(predictions, preprocessor)
            all_metrics['analysis'] = analysis
        except Exception as e:
            logger.warning(f"Could not load preprocessor for analysis: {e}")
        
        # Evaluate latency
        latency_metrics = self.evaluate_latency(model_type)
        all_metrics['latency'] = latency_metrics
        
        # Generate plots
        self.generate_plots(all_metrics)
        
        # Generate report
        self.generate_report(all_metrics)
        
        # Save all metrics to JSON
        metrics_path = self.output_dir / f"metrics_{model_type}.json"
        with open(metrics_path, 'w') as f:
            # Convert numpy types for JSON serialization
            json_metrics = {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in all_metrics.items()
                if k not in ['reciprocal_ranks', 'position_distribution']
            }
            json.dump(json_metrics, f, indent=2)
        
        logger.info("=" * 50)
        logger.info("EVALUATION COMPLETED")
        logger.info("=" * 50)
        
        return all_metrics


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Evaluate recommendation model')
    parser.add_argument('--predictions', type=str, 
                       default='predictions_baseline.parquet',
                       help='Path to predictions file')
    parser.add_argument('--model-type', type=str, default='baseline',
                       choices=['baseline', 'neural', 'ensemble'],
                       help='Type of model being evaluated')
    parser.add_argument('--data-dir', type=str, default='dev-dataset',
                       help='Path to data directory')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Path to models directory')
    parser.add_argument('--output-dir', type=str, default='evaluation',
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        output_dir=args.output_dir
    )
    
    # Run evaluation
    metrics = evaluator.run_full_evaluation(
        prediction_file=args.predictions,
        model_type=args.model_type
    )
    
    # Print summary
    if 'mrr' in metrics:
        print(f"\nFinal MRR@100: {metrics['mrr']:.4f}")
    if 'validation' in metrics:
        print(f"Format Valid: {metrics['validation']['valid']}")


if __name__ == "__main__":
    main()